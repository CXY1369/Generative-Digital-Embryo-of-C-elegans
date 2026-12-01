#!/usr/bin/env python3
"""M2 3b-1 probe helpers and the C2 R1 decision."""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from embryo4d.baselines.base import build_b2_test_inputs
from embryo4d.eval.constants import M_DEFAULT, STAGES_MIN, make_sample_seeds
from embryo4d.eval.harness_m2 import (
    GeneratorSpec,
    build_inner_split,
    build_unit_train_tables,
    evaluate,
    load_harness_data,
    m1_baseline_specs,
)
from embryo4d.eval.runner import compute_p1_delta
from embryo4d.manifest import get_git_info, sha256_file, write_manifest
from embryo4d.models.anchor import CausalAnchor, build_deviation_set, centered_anchor, loo_causal_anchors
from embryo4d.models.division import DivisionOperator
from embryo4d.models.features import DT_MIN, DivisionRecord, FrameFeatures, FrameState, GROUPS, build_training_set, encode_frame
from embryo4d.models.generator import M2Generator
from embryo4d.models.migration import MigrationNet, MigrationOperator, make_migration_batch
from embryo4d.models.networks import TorchFeatures, collate_frames
from embryo4d.models.synthetic_ou import D2_BETA, D2_NOISE_STD


EXPECTED_THR_SHA256 = "73d9809a6e307dba1c5d8156b5024b6da306c5eac4ea79874ce644d93b6040c2"
EXPECTED_THR_COMMIT = "03e5307"


VARIANTS = {
    "c50": {"c": 50, "multistep": False, "migration_target": "clean", "migration_input": "position"},
    "c51": {"c": 51, "multistep": True, "migration_target": "clean", "migration_input": "position"},
    "c53": {"c": 53, "multistep": False, "migration_target": "clean", "migration_input": "anchor_deviation"},
}


def variant_config(variant: str) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    return {
        **VARIANTS[variant],
        "base_c": 50,
        "sigma_aug_mig_um": 0.5,
    }


def _window_decision(block: dict[str, Any], window: str) -> dict[str, Any]:
    values = [
        {
            "embryo": str(item["embryo"]),
            "D": float(item["W_group"]) - float(item["W_control"]),
        }
        for item in block["D"][window]
    ]
    distances = [item["D"] for item in values]
    if not np.all(np.isfinite(distances)):
        raise ValueError(f"non-finite D values in {window}")
    return {
        "D": values,
        "mean": float(np.mean(distances)),
        "exceed": bool(np.mean(distances) > 0.10 and sum(d > 0.10 for d in distances) >= 2),
    }


def r1_decide(block1: dict[str, Any], block2: dict[str, Any], thr_cov90: float) -> dict[str, Any]:
    if not np.isfinite(float(thr_cov90)):
        raise ValueError("non-finite coverage threshold")
    windows = {window: {"block1": _window_decision(block1, window), "block2": _window_decision(block2, window)} for window in ("full", "early", "late")}
    any_exceed = any(item["block1"]["exceed"] and item["block2"]["exceed"] for item in windows.values())
    rows = list(block1["rows"]) + list(block2["rows"])
    p3_g = float(np.mean([float(row["p3_local_group"]) for row in rows]))
    p3_c = float(np.mean([float(row["p3_local_control"]) for row in rows]))
    cov_g = float(np.mean([float(row["cov90_group"]) for row in rows]))
    if not np.all(np.isfinite([p3_g, p3_c, cov_g])):
        raise ValueError("non-finite R1 metric")
    if any_exceed:
        if p3_g >= p3_c:
            decision, reason = "hard_stop", "P3 local is not better than control"
        elif cov_g < float(thr_cov90):
            decision, reason = "hard_stop", "coverage is below the strict gate"
        else:
            decision, reason = "report", "P3 is better and coverage reaches the gate"
    elif cov_g < float(thr_cov90):
        decision, reason = "report", "no window exceeds the D threshold but coverage is below the gate"
    else:
        decision, reason = "pass", "no window exceeds the D threshold and coverage reaches the gate"
    return {
        "windows": windows,
        "any_exceed": any_exceed,
        "p3_g": p3_g,
        "p3_c": p3_c,
        "cov_g": cov_g,
        "thr_cov90": float(thr_cov90),
        "decision": decision,
        "reason": reason,
    }


def r1_summarize(decisions: dict[str, dict[str, Any]]) -> str:
    labels = [str(value["decision"]) for value in decisions.values()]
    if "pass" in labels:
        return "continue"
    if "report" in labels:
        return "report"
    return "back_to_division"


def _rows_to_block(rows: pd.DataFrame, group: str, control: str, seed_block: int) -> dict[str, Any]:
    selected_group = rows[rows["generator"] == group].set_index("embryo")
    selected_control = rows[rows["generator"] == control].set_index("embryo")
    result: dict[str, Any] = {"D": {window: [] for window in ("full", "early", "late")}, "rows": []}
    stages = tuple(range(10, 210, 10))
    for embryo in sorted(selected_group.index):
        rg = selected_group.loc[embryo]
        rc = selected_control.loc[embryo]
        by_stage_g = {int(k): float(v) for k, v in rg["p1_delta_vs_R_by_stage"].items()}
        by_stage_c = {int(k): float(v) for k, v in rc["p1_delta_vs_R_by_stage"].items()}
        for window, use in (("full", stages), ("early", tuple(s for s in stages if 10 <= s <= 40)), ("late", tuple(s for s in stages if 150 <= s <= 200))):
            result["D"][window].append({"embryo": embryo, "W_group": float(np.mean([by_stage_g[s] for s in use])), "W_control": float(np.mean([by_stage_c[s] for s in use]))})
        result["rows"].append({"embryo": embryo, "p3_local_group": float(rg["p3_local_macro"]), "p3_local_control": float(rc["p3_local_macro"]), "cov90_group": float(rg["coverage_90_macro"])})
    result["seed_block"] = seed_block
    return result


def c50_regression_diff(
    current_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    ignore_keys: frozenset[str] = frozenset({"elapsed_seconds", "train_seconds"}),
) -> dict[str, Any]:
    """Compare c50 rows after the same JSON round trip as the registered run."""
    current = json.loads(json.dumps(current_rows, sort_keys=True))
    baseline = json.loads(json.dumps(baseline_rows, sort_keys=True))
    diffs: list[tuple[str, Any, Any]] = []
    new_fields: list[str] = []

    def walk(left: Any, right: Any, path: str) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                if str(key) in ignore_keys:
                    continue
                child = f"{path}.{key}" if path else str(key)
                if key not in right:
                    new_fields.append(child)
                elif key not in left:
                    diffs.append((child, None, right[key]))
                else:
                    walk(left[key], right[key], child)
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                diffs.append((f"{path}.length", len(left), len(right)))
            for index, (left_item, right_item) in enumerate(zip(left, right, strict=False)):
                walk(left_item, right_item, f"{path}[{index}]")
            return
        if left != right:
            diffs.append((path, left, right))

    walk(current, baseline, "rows")
    return {"diffs": diffs, "new_fields": new_fields}


def _r1_block_data(evaluated: dict[str, Any], group: str, variant: str, block: int) -> dict[str, Any]:
    rows = pd.DataFrame(evaluated["inner"]["rows"])
    return _rows_to_block(
        rows,
        f"M2_{group}_{variant}_b{block}",
        f"CTL_{group}mig_{variant}_b{block}",
        block,
    )


def _registration(data, train_embryos: list[str]) -> dict[str, Any]:
    return {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in sorted(train_embryos)},
    }


def _weight_paths(
    weights_dir: Path,
    group: str,
    variant: str,
    division_dir: Path | None = None,
) -> tuple[Path, Path]:
    if variant == "c53":
        div_root = division_dir or weights_dir
        return div_root / f"div_{group}_c50.pt", weights_dir / f"mig_{group}_c53.pt"
    if variant == "c50" and division_dir is not None:
        return division_dir / f"div_{group}_c50.pt", division_dir / f"mig_{group}_c50.pt"
    return weights_dir / f"div_{group}_{variant}.pt", weights_dir / f"mig_{group}_{variant}.pt"


def _inner_train_v0_embryos(data) -> tuple[list[str], list[str]]:
    """Return I_0 and V_0, with an explicit guard against split inversion."""
    _, train_embryos, v0_embryos = build_inner_split(0, data.embryos)
    train_embryos = list(train_embryos)
    v0_embryos = list(v0_embryos)
    expected_v0 = ["Sample08", "Sample18", "Sample20"]
    if sorted(v0_embryos) != expected_v0:
        raise AssertionError(f"fold 0 V_0 mismatch: {v0_embryos!r}")
    if set(train_embryos) & set(v0_embryos):
        raise AssertionError("fold 0 I_0 and V_0 overlap")
    return train_embryos, v0_embryos


def _write_weight(path: Path, state_dict: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _migration_v0_loss(
    net,
    v0,
    group: str,
    *,
    train=None,
    deviation=None,
) -> float:
    """Evaluate one fixed V0 draw; the same tau/z draw is reused by every epoch."""
    rng = np.random.default_rng(0)
    evaluation = v0
    if train is not None:
        evaluation = dataclasses.replace(
            v0,
            envelope_axes=train.envelope_axes.copy(),
            sigma_z=(train.sigma_z if deviation is None else deviation.sigma_z).copy(),
        )
    batch = (
        np.unique(evaluation.migration.frame_idx)
        if group == "C2"
        else np.arange(len(evaluation.migration.frame_idx), dtype=np.int64)
    )
    tf, extra, moving_rows, delta, _, z = make_migration_batch(
        evaluation, batch, group, 0.0, rng, deviation=deviation,
    )
    with torch.no_grad():
        raw = net(tf, extra)[moving_rows]
        sigma = torch.as_tensor(evaluation.sigma_z, dtype=torch.float32)
        velocity = raw * sigma
        return float(((velocity - (delta - z)) ** 2).mean())


def _load_division_operator(group: str, hidden: int, path: Path) -> DivisionOperator:
    operator = DivisionOperator(group, hidden=hidden)
    from embryo4d.models.division import DivisionNet

    operator.net = DivisionNet(group, hidden=hidden)
    operator.net.load_state_dict(torch.load(path, map_location="cpu"))
    operator.net.eval()
    return operator


def _load_migration_operator(
    group: str,
    hidden: int,
    path: Path,
    sigma_z: np.ndarray,
    deviation_input: bool = False,
) -> MigrationOperator:
    operator = MigrationOperator(group, hidden=hidden, deviation_input=deviation_input)
    operator.net = MigrationNet(group, hidden=hidden, deviation_input=deviation_input)
    operator.net.load_state_dict(torch.load(path, map_location="cpu"))
    operator.net.eval()
    operator.sigma_z = np.asarray(sigma_z, dtype=np.float64).copy()
    return operator


def _train_operator_weights(data, weights_dir: Path, group: str, ediv: int, variant: str) -> dict[str, Any]:
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(
        train_b2,
        {e: data.envelopes_by_embryo[e] for e in train_embryos},
    )
    v0 = build_training_set(
        v0_b2,
        {e: data.envelopes_by_embryo[e] for e in v0_embryos},
    )
    div_path, mig_path = _weight_paths(weights_dir, group, variant)
    if div_path.is_file() and mig_path.is_file() and div_path.with_suffix(".json").is_file() and mig_path.with_suffix(".json").is_file():
        return {
            "division": str(div_path),
            "migration": str(mig_path),
            "ediv": ediv,
            "division_metadata": json.loads(div_path.with_suffix(".json").read_text(encoding="utf-8")),
            "migration_metadata": json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8")),
        }
    if variant == "c50":
        div = DivisionOperator(group, hidden=128)
        div_start = time.perf_counter()
        div_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 50
        div_curve = div.fit(train, 0.5, ediv, seed=div_seed)
        div_seconds = time.perf_counter() - div_start
        mig = MigrationOperator(group, hidden=128)
        v0_curve: list[dict[str, Any]] = []

        def on_epoch_end(epoch: int, net) -> None:
            v0_curve.append({"epoch": int(epoch), "V_0": _migration_v0_loss(net, v0, group)})

        mig_start = time.perf_counter()
        mig_curve = mig.fit(train, 0.5, 20, seed=div_seed, on_epoch_end=on_epoch_end)
        mig_seconds = time.perf_counter() - mig_start
        assert div.net is not None and mig.net is not None
        div_meta = {
            "group": group,
            "seed": div_seed,
            "epochs": int(ediv),
            "sigma_aug_um": 0.5,
            "train_embryos": sorted(train_embryos),
            "hidden": 128,
            "train_seconds": div_seconds,
            "loss_curve": div_curve,
            "commit": get_git_info(Path.cwd()).get("commit"),
        }
        mig_meta = {
            "group": group,
            "seed": div_seed,
            "epochs": 20,
            "sigma_aug_um": 0.5,
            "train_embryos": sorted(train_embryos),
            "hidden": 128,
            "sigma_z": [float(x) for x in mig.sigma_z],
            "multistep": False,
            "finetune": None,
            "train_seconds": mig_seconds,
            "loss_curve": mig_curve,
            "v0_curve": v0_curve,
            "finetune_result": None,
            "commit": get_git_info(Path.cwd()).get("commit"),
        }
        _write_weight(div_path, div.net.state_dict(), div_meta)
        _write_weight(mig_path, mig.net.state_dict(), mig_meta)
    elif variant == "c51":
        div50, mig50 = _weight_paths(weights_dir, group, "c50")
        div50_meta = json.loads(div50.with_suffix(".json").read_text(encoding="utf-8"))
        mig50_meta = json.loads(mig50.with_suffix(".json").read_text(encoding="utf-8"))
        div = _load_division_operator(group, 128, div50)
        mig = _load_migration_operator(group, 128, mig50, np.asarray(mig50_meta["sigma_z"], dtype=np.float64))
        assert div.net is not None and mig.net is not None
        finetune_start = time.perf_counter()
        finetune_result = mig.finetune(
            train_b2,
            train,
            div,
            steps=2000,
            n_start=4,
            horizon=4,
            seed=20261130 + 10000 * int(GROUPS[group].generator_idx) + 51,
            lr=1e-4,
            weight_decay=1e-4,
        )
        finetune_seconds = time.perf_counter() - finetune_start
        c51_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 51
        mig_meta = {
            "group": group,
            "seed": int(mig50_meta["seed"]),
            "epochs": 20,
            "sigma_aug_um": 0.5,
            "train_embryos": sorted(train_embryos),
            "hidden": 128,
            "sigma_z": [float(x) for x in mig.sigma_z],
            "multistep": True,
            "finetune": {
                "seed": c51_seed,
                "steps": 2000,
                "n_start": 4,
                "horizon": 4,
                "lr": 1e-4,
                "division_seed": int(div50_meta["seed"]),
                "division_epochs": int(div50_meta["epochs"]),
            },
            "train_seconds": float(mig50_meta.get("train_seconds", 0.0)),
            "loss_curve": list(mig50_meta.get("loss_curve", [])),
            "v0_curve": list(mig50_meta.get("v0_curve", [])),
            "finetune_seconds": finetune_seconds,
            "finetune_result": finetune_result,
            "commit": get_git_info(Path.cwd()).get("commit"),
        }
        _write_weight(div_path, div.net.state_dict(), div50_meta)
        _write_weight(mig_path, mig.net.state_dict(), mig_meta)
    return {
        "division": str(div_path),
        "migration": str(mig_path),
        "ediv": ediv,
        "division_metadata": json.loads(div_path.with_suffix(".json").read_text(encoding="utf-8")),
        "migration_metadata": json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8")),
    }


def _block_specs(
    data,
    variant: str,
    block: int,
    weights_dir: Path,
    ediv_ab: int,
    ediv_c: int,
    c50_weights_dir: Path | None = None,
) -> list[GeneratorSpec]:
    baselines = {spec.name: spec for spec in m1_baseline_specs()}
    specs = [baselines["L0"], baselines["L2"]]
    seed_indices = {"B2": (12, 15), "C2": (13, 16)}
    config = variant_config(variant)
    for group in ("B2", "C2"):
        ediv = ediv_ab if group == "B2" else ediv_c
        div_path, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
        seed_index = seed_indices[group][block - 1]
        common = {
            "group": group, "migration": "m2", "fold_id": 0, "c": config["c"], "base_c": config["base_c"],
            "all_embryos": data.embryos, "epochs_div": ediv, "epochs_mig": 20,
            "multistep": config["multistep"], "migration_target": config["migration_target"],
            "migration_input": config["migration_input"], "sigma_aug_mig_um": config["sigma_aug_mig_um"],
            "migration_weights": str(mig_path),
        }
        specs.append(GeneratorSpec(f"CTL_{group}mig_{variant}_b{block}", M2Generator, {**common, "division": "l2"}, "B2", "B2", seed_index, M_DEFAULT))
        specs.append(GeneratorSpec(f"M2_{group}_{variant}_b{block}", M2Generator, {**common, "division": "m2", "division_weights": str(div_path)}, "B2", "B2", seed_index, M_DEFAULT))
    return specs


def _diagnostic_specs(
    data,
    variant: str,
    group: str,
    weights_dir: Path,
    ediv_ab: int,
    ediv_c: int,
    sampling_mode: str,
    c50_weights_dir: Path | None = None,
    *,
    n_samples: int = M_DEFAULT,
) -> list[GeneratorSpec]:
    div_path, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
    config = variant_config(variant)
    ediv = ediv_ab if group == "B2" else ediv_c
    common = {
        "group": group,
        "migration": "m2",
        "fold_id": 0,
        "c": config["c"],
        "base_c": config["base_c"],
        "all_embryos": data.embryos,
        "epochs_div": ediv,
        "epochs_mig": 20,
        "multistep": config["multistep"],
        "migration_target": config["migration_target"],
        "migration_input": config["migration_input"],
        "sigma_aug_mig_um": config["sigma_aug_mig_um"],
        "migration_weights": str(mig_path),
    }
    return [
        GeneratorSpec(
            f"M2_{group}_{variant}_{sampling_mode}",
            M2Generator,
            {
                **common,
                "division": "m2",
                "division_weights": str(div_path),
                "sampling_mode": sampling_mode,
            },
            "B2",
            "B2",
            12 if group == "B2" else 13,
            n_samples,
        ),
    ]


def _evaluate_block_task(args: tuple[str | None, str, int, Path, int, int]) -> tuple[str, int, dict[str, Any]]:
    if len(args) == 6:
        config, variant, block, weights_dir, ediv_ab, ediv_c = args
        c50_weights_dir = None
    else:
        config, variant, block, weights_dir, c50_weights_dir, ediv_ab, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _block_specs(data, variant, block, weights_dir, ediv_ab, ediv_c, c50_weights_dir)
    return variant, block, evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)


def _ablation_task(args: tuple, *, progress: _DiagnosticProgress | None = None) -> tuple[str, dict[str, Any]]:
    if len(args) == 7:
        config, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode = args
        c50_weights_dir = None
        n_samples = M_DEFAULT
    else:
        config, variant, group, weights_dir, c50_weights_dir, ediv_ab, ediv_c, sampling_mode, n_samples = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _diagnostic_specs(
        data, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode, c50_weights_dir, n_samples=n_samples,
    )
    if progress is not None:
        class ProgressGenerator(M2Generator):
            def rollout_trajectory(self, test_inputs, seed):
                trajectory = super().rollout_trajectory(test_inputs, seed)
                progress.advance()
                return trajectory

        _, v0_embryos = _inner_train_v0_embryos(data)
        spec, = specs
        progress.start(len(v0_embryos) * int(spec.M))
        specs = [dataclasses.replace(spec, cls=ProgressGenerator)]
    evaluated = evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)
    target = f"M2_{group}_{variant}_{sampling_mode}"
    return f"{variant}_{group}_{sampling_mode}", {
        "stage_metrics": _stage_metrics(evaluated, data, target),
        "rows": [row for row in evaluated["inner"]["rows"] if row["generator"] == target],
    }


def _single_step_task(args: tuple, *, progress: _DiagnosticProgress | None = None) -> tuple[str, dict[str, Any]]:
    if len(args) == 4:
        # The probe_v2 driver retains its original sampling configuration.
        config, weights_dir, variant, group = args
        c50_weights_dir = None
        n_samples, n_z = 400, 64
    else:
        config, weights_dir, c50_weights_dir, variant, group, n_samples, n_z = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    return f"{variant}_{group}", _single_step_diagnostics(
        data, weights_dir, variant, group, n_samples=n_samples, n_z=n_z,
        c50_weights_dir=c50_weights_dir, progress=progress,
    )


def _persistence_task(args: tuple[str | None, Path, str, str, int, int]) -> tuple[str, dict[str, Any]]:
    if len(args) == 6:
        config, weights_dir, variant, group, ediv_ab, ediv_c = args
        c50_weights_dir = None
    else:
        config, weights_dir, c50_weights_dir, variant, group, ediv_ab, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    return f"{variant}_{group}", _persistence_diagnostics(data, weights_dir, variant, group, ediv_ab, ediv_c, n_samples=32, c50_weights_dir=c50_weights_dir)


def _persistence_generator(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    ediv_ab: int,
    ediv_c: int,
    c50_weights_dir: Path | None = None,
) -> M2Generator:
    config = variant_config(variant)
    div_path, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
    return M2Generator(
        group=group,
        division="m2",
        migration="m2",
        fold_id=0,
        c=config["c"],
        base_c=config["base_c"],
        all_embryos=data.embryos,
        epochs_div=ediv_ab if group == "B2" else ediv_c,
        epochs_mig=20,
        division_weights=str(div_path),
        migration_weights=str(mig_path),
        multistep=config["multistep"],
        migration_target=config["migration_target"],
        migration_input=config["migration_input"],
        sigma_aug_mig_um=config["sigma_aug_mig_um"],
    )


def _sampling_features(feats: FrameFeatures, group: str, moving_idx: np.ndarray) -> TorchFeatures:
    """Build the same TorchFeatures shape used by MigrationOperator.sample."""
    if GROUPS[group].graph:
        return collate_frames([feats])
    moving_idx = np.asarray(moving_idx, dtype=np.int64)
    return collate_frames(
        [
            FrameFeatures(
                feats.x_rel[moving_idx],
                feats.scalars[moving_idx],
                None if feats.b1_ancestor is None else feats.b1_ancestor[moving_idx],
                None if feats.b2_root is None else feats.b2_root[moving_idx],
                None if feats.b2_letters is None else feats.b2_letters[moving_idx],
                None if feats.b2_special is None else feats.b2_special[moving_idx],
                None,
            )
        ]
    )


def _repeat_torch_features(tf: TorchFeatures, repeats: int) -> TorchFeatures:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    n = int(tf.x_rel.shape[0])

    def repeat_rows(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value.repeat((repeats,) + (1,) * (value.ndim - 1))

    nbr = None
    if tf.nbr is not None:
        offsets = torch.arange(repeats, dtype=tf.nbr.dtype).view(-1, 1) * n
        nbr = tf.nbr.repeat((repeats, 1))
        valid = nbr >= 0
        nbr = torch.where(valid, nbr + offsets.repeat_interleave(n, dim=0), nbr)
    return TorchFeatures(
        x_rel=tf.x_rel.repeat((repeats, 1)),
        scalars=tf.scalars.repeat((repeats, 1)),
        b1_ancestor=repeat_rows(tf.b1_ancestor),
        b2_root=repeat_rows(tf.b2_root),
        b2_letters=repeat_rows(tf.b2_letters),
        b2_special=repeat_rows(tf.b2_special),
        nbr=nbr,
    )


def _sample_many_z(
    operator: MigrationOperator,
    feats: FrameFeatures,
    moving_idx: np.ndarray,
    seed: int,
    n_z: int,
    anchor_cen: np.ndarray | None = None,
) -> np.ndarray:
    """Sample n_z draws in one network batch, preserving sequential RNG order."""
    moving_idx = np.asarray(moving_idx, dtype=np.int64)
    if len(moving_idx) == 0:
        return np.empty((n_z, 0, 3), dtype=np.float64)
    tf = _sampling_features(feats, operator.group, moving_idx)
    if operator.deviation_input:
        if anchor_cen is None:
            raise ValueError("anchor_cen is required for deviation input")
        anchor_cen = np.asarray(anchor_cen, dtype=np.float64)
        if anchor_cen.shape != (len(feats.x_rel), 3):
            raise ValueError(f"anchor_cen must have shape ({len(feats.x_rel)}, 3)")
        sample_anchor = anchor_cen if GROUPS[operator.group].graph else anchor_cen[moving_idx]
    elif anchor_cen is not None:
        raise ValueError("anchor_cen is only valid for deviation input")
    else:
        sample_anchor = None
    repeated = _repeat_torch_features(tf, n_z)
    n_cells = int(tf.x_rel.shape[0])
    if GROUPS[operator.group].graph:
        offsets = np.arange(n_z, dtype=np.int64) * n_cells
        expanded_idx = np.concatenate([moving_idx + offset for offset in offsets])
    else:
        expanded_idx = np.arange(n_z * len(moving_idx), dtype=np.int64)
    generator = torch.Generator().manual_seed(int(seed))
    if operator.net is None:
        raise RuntimeError("fit must be called before diagnostic sampling")
    z_parts = [
        torch.randn((len(moving_idx), 3), generator=generator, dtype=torch.float64)
        * torch.as_tensor(operator.sigma_z, dtype=torch.float64)
        for _ in range(n_z)
    ]
    z = torch.cat(z_parts, dim=0)
    y = z.clone()
    operator.net.eval()
    with torch.no_grad():
        for step in range(8):
            repeated_anchor = None
            if sample_anchor is not None:
                repeated_anchor = torch.as_tensor(
                    np.concatenate([sample_anchor] * n_z, axis=0),
                    dtype=torch.float32,
                    device=repeated.x_rel.device,
                )
            extra = operator._extra_for_state(
                y,
                step / 8.0,
                expanded_idx,
                int(repeated.x_rel.shape[0]),
                repeated.x_rel.device,
                anchor_cen=repeated_anchor,
                x_rel=repeated.x_rel,
            )
            raw = operator.net(repeated, extra)
            velocity = raw[expanded_idx] * torch.as_tensor(operator.sigma_z, dtype=raw.dtype)
            y = y + velocity.to(torch.float64) / 8.0
    return y.detach().cpu().numpy().reshape(n_z, len(moving_idx), 3)


def _reference_mean_by_grid(states: list[FrameState], min_embryos: int = 3) -> dict[tuple[int, str], np.ndarray]:
    values: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for state in states:
        grid = int(round(float(state.t_min) / DT_MIN))
        for idx, key in enumerate(state.attrs.keys):
            values.setdefault((grid, str(key)), {})[str(state.embryo)] = state.pos[idx]
    return {
        key: np.mean(np.asarray(list(by_embryo.values())), axis=0)
        for key, by_embryo in values.items()
        if len(by_embryo) >= min_embryos
    }


def _tracks_by_grid(
    states: list[FrameState], reference_mean: dict[tuple[int, str], np.ndarray]
) -> dict[str, dict[int, np.ndarray]]:
    tracks, _ = _tracks_by_grid_with_dropped(states, reference_mean)
    return tracks


def _tracks_by_grid_with_dropped(
    states: list[FrameState], reference_mean: dict[tuple[int, str], np.ndarray]
) -> tuple[dict[str, dict[int, np.ndarray]], int]:
    result: dict[str, dict[int, np.ndarray]] = {}
    dropped = 0
    for state in states:
        grid = int(round(float(state.t_min) / DT_MIN))
        for idx, key in enumerate(state.attrs.keys):
            ref = reference_mean.get((grid, str(key)))
            if ref is None:
                dropped += 1
                continue
            result.setdefault(str(key), {})[grid] = state.pos[idx] - ref
    return result, dropped


def _contraction_label(
    decision: str,
    p1_c50: float,
    p1_c51: float,
    p3_c50: float,
    p3_c51: float,
    ratio: np.ndarray,
    residual: np.ndarray,
) -> bool:
    del decision
    if not p1_c51 < p1_c50:
        return False
    return bool(p3_c51 >= p3_c50 or np.any((ratio < 0.85) & (residual > 1.25)))


def _stage_metrics(evaluated: dict[str, Any], data, generator: str) -> list[dict[str, Any]]:
    """Keep per-stage P1/P3/coverage metrics for the R4 tables and plots."""
    rs_map = data.rs_tables["r_s_centered_um"]
    rows: list[dict[str, Any]] = []
    for unit in evaluated["units"]:
        for embryo in unit["eval_embryos"]:
            rec = unit["per_embryo"][embryo][generator]
            rec_r = unit["per_embryo"][embryo]["R"]
            delta = compute_p1_delta(
                rec["rmse_by_stage"],
                rec_r["rmse_by_stage"],
                rs_map,
                rec["n_cells_by_stage"],
                STAGES_MIN,
            )
            for stage in STAGES_MIN:
                rows.append(
                    {
                        "fold_id": int(unit["fold_id"]),
                        "embryo": str(embryo),
                        "generator": generator,
                        "stage": int(stage),
                        "p1_delta_vs_R": float(delta["by_stage"][int(stage)]),
                        "p3_local": float(rec["p3_local_by_stage"][int(stage)]),
                        "p3_full": float(rec["p3_full_by_stage"][int(stage)]),
                        "coverage_90": float(rec["secondary"]["coverage_90_macro"]),
                        "width_90_um": float(rec["secondary"]["width_90_um_macro"]),
                        "envelope_oob": float(rec["secondary"]["envelope_oob_by_stage"][int(stage)]),
                    }
                )
    return rows


def _finite_mean(values: list[float] | np.ndarray) -> float | str:
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array)) if array.size and np.all(np.isfinite(array)) else "nonfinite"


def dev_gate_preview(
    rows: list[dict[str, Any]],
    generator_names: list[str] | tuple[str, ...],
    l0_name: str,
    g2_thr: dict[str, float],
    thr_cov90: float,
) -> dict[str, Any]:
    """Summarize the five development-gate fields by embryo and seed block."""
    del l0_name
    field_map = {
        "G1": ("p3_local_macro", "p3_local"),
        "G2_oob": ("envelope_oob_macro", "envelope_oob"),
        "G2_overlap": ("overlap_lt_p01_real_macro", "overlap_lt_p01_real"),
        "G3": ("p3_full_macro", "p3_full"),
        "coverage": ("coverage_90_macro", "coverage_90"),
    }
    result: dict[str, Any] = {"thresholds": {**g2_thr, "coverage_90_macro": float(thr_cov90)}, "generators": {}}
    for generator in generator_names:
        selected = [row for row in rows if str(row.get("generator")) == str(generator)]
        by_field: dict[str, Any] = {}
        for label, candidates in field_map.items():
            values = [next((row[key] for key in candidates if key in row), np.nan) for row in selected]
            by_embryo: dict[str, list[float]] = {}
            by_block: dict[str, list[float]] = {}
            for row, value in zip(selected, values, strict=True):
                by_embryo.setdefault(str(row.get("embryo")), []).append(float(value))
                block = str(row.get("seed_block", row.get("block", row.get("fold_id", 0))))
                by_block.setdefault(block, []).append(float(value))
            by_field[label] = {
                "mean": _finite_mean(values),
                "std": float(np.std(values, ddof=0)) if values and np.all(np.isfinite(values)) else "nonfinite",
                "by_embryo": {key: _finite_mean(value) for key, value in sorted(by_embryo.items())},
                "by_block": {key: _finite_mean(value) for key, value in sorted(by_block.items())},
            }
        result["generators"][str(generator)] = by_field
    return result


def _preview_metric(preview: dict[str, Any], key: str) -> float | None:
    candidates = [
        preview.get(key),
        preview.get("metrics", {}).get(key) if isinstance(preview.get("metrics"), dict) else None,
        preview.get("G2_overlap", {}).get("mean") if key == "overlap_lt_p01_real_macro" and isinstance(preview.get("G2_overlap"), dict) else None,
        preview.get("G2_oob", {}).get("mean") if key == "envelope_oob_macro" and isinstance(preview.get("G2_oob"), dict) else None,
    ]
    for value in candidates:
        if value is None:
            continue
        array = np.asarray(value, dtype=np.float64)
        if array.size == 1:
            return float(array.reshape(-1)[0])
        if array.size:
            return float(np.mean(array))
    return None


def g2_stop(preview_c2_c53: dict[str, Any], g2_thr: dict[str, float]) -> dict[str, Any]:
    reasons: list[str] = []
    for key in ("overlap_lt_p01_real_macro", "envelope_oob_macro"):
        value = _preview_metric(preview_c2_c53, key)
        threshold = float(g2_thr[key])
        if value is None or not np.isfinite(value) or not np.isfinite(threshold):
            reasons.append(f"{key}:nonfinite")
        elif value > threshold:
            reasons.append(f"{key}:{value}>{threshold}")
    return {"stop": bool(reasons), "reasons": reasons}


def _pearson_slope(x: np.ndarray, y: np.ndarray) -> float:
    denominator = float(np.sum(x * x))
    return float(np.sum(x * y) / denominator) if denominator > 0.0 else float("nan")


def deviation_field_diagnostics(
    states: list[FrameState],
    anchors: dict[tuple[str, int], np.ndarray],
    *,
    events: list[dict[str, Any] | DivisionRecord] | None = None,
    max_t_min: float = 200.16,
) -> dict[str, Any]:
    """Compute nearest-neighbor, lineage, and persistence diagnostics for d=x-a."""
    by_key = {(str(state.embryo), int(state.frame)): state for state in states}
    deviations = {
        key: np.asarray(state.pos, dtype=np.float64) - np.asarray(anchors[key], dtype=np.float64)
        for key, state in by_key.items()
    }
    windows = {"10-40": (10.0, 40.0), "50-90": (50.0, 90.0), "100-140": (100.0, 140.0), "150-200": (150.0, 200.0)}
    nearest: dict[str, list[list[np.ndarray]]] = {name: [[], [], []] for name in windows}
    for key, state in by_key.items():
        if state.t_min > max_t_min:
            continue
        window = next((name for name, (lo, hi) in windows.items() if lo <= state.t_min <= hi), None)
        if window is None:
            continue
        distance = np.linalg.norm(state.pos[:, None, :] - state.pos[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        neighbors = np.argpartition(distance, min(5, len(state.pos) - 1), axis=1)[:, : min(6, len(state.pos) - 1)]
        d = deviations[key]
        for axis in range(3):
            nearest[window][axis].append((np.repeat(d[:, axis][:, None], neighbors.shape[1], axis=1).reshape(-1), d[neighbors, axis].reshape(-1)))
    nearest_out: dict[str, Any] = {}
    for window, axes in nearest.items():
        nearest_out[window] = {"value": [], "pairs": []}
        for pairs in axes:
            if not pairs:
                nearest_out[window]["value"].append(float("nan"))
                nearest_out[window]["pairs"].append(0)
                continue
            x = np.concatenate([pair[0] for pair in pairs])
            y = np.concatenate([pair[1] for pair in pairs])
            nearest_out[window]["value"].append(float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan"))
            nearest_out[window]["pairs"].append(int(len(x)))
    persistence: dict[str, Any] = {}
    for lag in (10, 30):
        pairs = [([], []), ([], []), ([], [])]
        for key, state in by_key.items():
            if state.t_min > max_t_min:
                continue
            other = by_key.get((key[0], key[1] + lag))
            if other is None:
                continue
            d0 = deviations[key]
            d1 = deviations[(key[0], key[1] + lag)]
            common = [other.attrs.keys.index(cell) for cell in state.attrs.keys if cell in other.attrs.keys]
            if not common:
                continue
            current = np.asarray([d0[state.attrs.keys.index(cell)] for cell in other.attrs.keys if cell in state.attrs.keys])
            following = d1[common]
            for axis in range(3):
                pairs[axis][0].append(current[:, axis])
                pairs[axis][1].append(following[:, axis])
        persistence[str(lag)] = {
            "value": [_pearson_slope(np.concatenate(x), np.concatenate(y)) if x else float("nan") for x, y in pairs],
            "rows": [int(sum(len(item) for item in x)) for x, _ in pairs],
        }
    lineage_pairs = [([], []), ([], []), ([], [])]
    for event in events or []:
        if isinstance(event, DivisionRecord):
            continue
        if bool(event.get("late_unconfirmed_2f", False)):
            continue
        t_div = float(event.get("t_div_min", event.get("t_min", np.nan)))
        if not np.isfinite(t_div) or t_div > max_t_min:
            continue
        embryo = str(event.get("embryo", ""))
        mother = str(event.get("mother", event.get("mother_key", "")))
        daughters = tuple(event.get("daughter_keys", (event.get("daughter_1"), event.get("daughter_2"))))
        before = [state for state in states if str(state.embryo) == embryo and state.t_min <= t_div and mother in state.attrs.keys]
        if not before:
            continue
        mother_state = max(before, key=lambda state: state.t_min)
        mother_idx = mother_state.attrs.keys.index(mother)
        mother_value = deviations[(embryo, mother_state.frame)][mother_idx]
        for daughter in daughters:
            if daughter is None:
                continue
            after = [state for state in states if str(state.embryo) == embryo and state.t_min >= t_div and daughter in state.attrs.keys]
            if not after:
                continue
            child_state = min(after, key=lambda state: state.t_min)
            child_idx = child_state.attrs.keys.index(str(daughter))
            child_value = deviations[(embryo, child_state.frame)][child_idx]
            for axis in range(3):
                lineage_pairs[axis][0].append(float(mother_value[axis]))
                lineage_pairs[axis][1].append(float(child_value[axis]))
    lineage = {
        "value": [
            _pearson_slope(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)) if x else float("nan")
            for x, y in lineage_pairs
        ],
        "pairs": int(len(lineage_pairs[0][0])),
    }
    return {"nearest_neighbor": nearest_out, "mother_to_child": lineage, "persistence": persistence}


def _single_step_diagnostics(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    n_samples: int = 400,
    n_z: int = 64,
    c50_weights_dir: Path | None = None,
    *,
    progress: _DiagnosticProgress | None = None,
) -> dict[str, Any]:
    """Estimate local response and one-step calibration on the held-out V0 frames."""
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    v0 = build_training_set(v0_b2, {e: data.envelopes_by_embryo[e] for e in v0_embryos})
    config = variant_config(variant)
    _, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
    metadata = json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8"))
    deviation_v0 = None
    inference_anchor = None
    if variant == "c53":
        inference_anchor = CausalAnchor.fit(train_b2)
        deviation_v0 = build_deviation_set(v0, {embryo: inference_anchor for embryo in v0_embryos})
    operator = _load_migration_operator(
        group, 128, mig_path, np.asarray(metadata["sigma_z"], dtype=np.float64),
        deviation_input=config["migration_input"] == "anchor_deviation",
    )
    eligible = np.asarray([
        row for row, frame_idx in enumerate(v0.migration.frame_idx)
        if float(v0.frames[int(frame_idx)].t_min) <= 200.16
        and (deviation_v0 is None or bool(deviation_v0.supervised[row]))
    ], dtype=np.int64)
    if len(eligible) == 0:
        raise ValueError("no eligible single-step rows in the scoring window")
    eligible_rows = set(int(row) for row in eligible)
    rows_by_frame: dict[int, list[tuple[int, int]]] = {}
    for row, (frame, cell) in enumerate(zip(v0.migration.frame_idx, v0.migration.cell_idx, strict=True)):
        if row in eligible_rows:
            rows_by_frame.setdefault(int(frame), []).append((row, int(cell)))
    all_rows = eligible
    rng = np.random.default_rng(20261127)
    chosen = rng.choice(all_rows, size=min(n_samples, len(all_rows)), replace=len(all_rows) < n_samples)
    if progress is not None:
        progress.start(len(chosen))
    beta = np.asarray([-0.0426, -0.0456, -0.0235], dtype=np.float64)
    derivatives: list[np.ndarray] = []
    model_means: list[np.ndarray] = []
    model_stds: list[np.ndarray] = []
    true_deltas: list[np.ndarray] = []
    coverages: list[np.ndarray] = []
    widths: list[np.ndarray] = []
    residual_z: list[np.ndarray] = []
    axis = np.eye(3, dtype=np.float64)

    def one_position(pos: np.ndarray, state: FrameState, cell: int, moving_cells: np.ndarray, seed: int) -> np.ndarray:
        features = encode_frame(state, group, train.envelope_axes, pos=pos)
        anchor_cen = None
        if inference_anchor is not None:
            anchor_cen, _ = centered_anchor(inference_anchor, state)
        selected_cells = moving_cells if group == "C2" else np.asarray([cell], dtype=np.int64)
        values = _sample_many_z(operator, features, selected_cells, seed, n_z, anchor_cen=anchor_cen)
        if group == "C2":
            return values[:, int(np.flatnonzero(moving_cells == cell)[0]), :]
        return values[:, 0, :]

    for sample_no, row in enumerate(chosen):
        frame_idx = int(v0.migration.frame_idx[int(row)])
        cell = int(v0.migration.cell_idx[int(row)])
        state = v0.frames[frame_idx]
        moving_cells = np.asarray([cell_idx for _, cell_idx in rows_by_frame[frame_idx]], dtype=np.int64)
        seed = 20261127 + sample_no * 10000
        base = one_position(state.pos, state, cell, moving_cells, seed)
        plus_values: list[np.ndarray] = []
        minus_values: list[np.ndarray] = []
        for direction in range(3):
            plus_pos = state.pos.copy()
            minus_pos = state.pos.copy()
            plus_pos[cell] += axis[direction]
            minus_pos[cell] -= axis[direction]
            plus_values.append(one_position(plus_pos, state, cell, moving_cells, seed))
            minus_values.append(one_position(minus_pos, state, cell, moving_cells, seed))
        plus = np.stack(plus_values, axis=1)
        minus = np.stack(minus_values, axis=1)
        model_means.append(base.mean(axis=0))
        model_stds.append(base.std(axis=0, ddof=0))
        true = np.asarray(
            (v0.migration.delta if deviation_v0 is None else deviation_v0.delta_d)[int(row)],
            dtype=np.float64,
        )
        true_deltas.append(true)
        lo, hi = np.percentile(base, [5.0, 95.0], axis=0, method="linear")
        coverages.append((true >= lo) & (true <= hi))
        widths.append(hi - lo)
        residual_z.append(np.divide(true - base.mean(axis=0), base.std(axis=0, ddof=0), out=np.full(3, np.nan), where=base.std(axis=0, ddof=0) > 0))
        derivatives.append(np.diagonal(np.mean((plus - minus) / 2.0, axis=0)))
        if progress is not None:
            progress.advance()
    model_mean = np.asarray(model_means)
    model_std = np.asarray(model_stds)
    true_delta = np.asarray(true_deltas)
    std_z = np.mean(model_std, axis=0)
    std_ratio = std_z
    return {
        "variant": variant,
        "group": group,
        "n_samples": int(len(chosen)),
        "n_z": int(n_z),
        "response_slope": {
            "mean": np.mean(derivatives, axis=0).tolist(),
            "median": np.median(derivatives, axis=0).tolist(),
            "true_beta": (D2_BETA if variant == "c53" else beta).tolist(),
            "ratio_to_true_beta": (np.mean(derivatives, axis=0) / (D2_BETA if variant == "c53" else beta)).tolist(),
        },
        "single_step": {
            "model_displacement_mean": np.mean(model_mean, axis=0).tolist(),
            "std_z": std_z.tolist(),
            "true_displacement_std": np.std(true_delta, axis=0, ddof=0).tolist(),
            "coverage_90": np.mean(coverages, axis=0).tolist(),
            "width_90_um": np.mean(widths, axis=0).tolist(),
            "residual_z_std": np.nanstd(np.asarray(residual_z), axis=0, ddof=0).tolist(),
            "std_ratio_to_same_variant": std_ratio.tolist(),
        },
    }


def _persistence_diagnostics(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    ediv_ab: int,
    ediv_c: int,
    n_samples: int = 32,
    c50_weights_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare lagged deviation slopes for generated and V0 trajectories."""
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    generator = _persistence_generator(data, weights_dir, variant, group, ediv_ab, ediv_c, c50_weights_dir)
    registration = {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in train_embryos},
    }
    generator.fit(train_b2, registration, "B2", "centered")
    reference_mean = _reference_mean_by_grid(list(train.frames), min_embryos=3)

    def slope(track_map: dict[str, dict[int, np.ndarray]], lag: int) -> list[float]:
        x_values: list[np.ndarray] = []
        y_values: list[np.ndarray] = []
        for points in track_map.values():
            for frame, value in points.items():
                if frame + lag in points:
                    x_values.append(value)
                    y_values.append(points[frame + lag])
        if not x_values:
            return [float("nan")] * 3
        x = np.asarray(x_values)
        y = np.asarray(y_values)
        denom = np.sum(x * x, axis=0)
        return np.divide(np.sum(x * y, axis=0), denom, out=np.full(3, np.nan), where=denom > 0).tolist()

    true_slopes = {10: [], 30: []}
    generated_slopes = {10: [], 30: []}
    true_dropped_total = 0
    generated_dropped_total = 0
    for embryo in v0_embryos:
        embryo_traj = data.traj_df[data.traj_df["embryo"].astype(str) == str(embryo)]
        embryo_cells = data.cells_df[data.cells_df["embryo"].astype(str) == str(embryo)]
        embryo_events = data.events_df[data.events_df["embryo"].astype(str) == str(embryo)]
        eval_frames = data.eval_frames_df[data.eval_frames_df["embryo"].astype(str) == str(embryo)]
        schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in eval_frames.itertuples(index=False)]
        test_inputs = build_b2_test_inputs(embryo, embryo_traj, embryo_cells, embryo_events, schedule, frame="centered")
        true_states = [state for state in build_training_set(
            build_unit_train_tables(
                data.traj_df, data.cells_df, data.events_df, [embryo], 0, "centered", data.seeds["b1_anonymization_base"]
            )[0],
            {embryo: data.envelopes_by_embryo[embryo]},
        ).frames]
        true_track, true_dropped = _tracks_by_grid_with_dropped(true_states, reference_mean)
        true_dropped_total += true_dropped
        for lag in (10, 30):
            true_slopes[lag].append(slope(true_track, lag))
        seeds = make_sample_seeds(data.seeds["sampling_base"], 0, 12 if group == "B2" else 13, n_samples)
        for seed in seeds:
            generated = generator.rollout_trajectory(test_inputs, int(seed))
            generated_track, generated_dropped = _tracks_by_grid_with_dropped(generated, reference_mean)
            generated_dropped_total += generated_dropped
            for lag in (10, 30):
                generated_slopes[lag].append(slope(generated_track, lag))
    return {
        "variant": variant,
        "group": group,
        "n_samples": n_samples,
        "reference_keys": int(len(reference_mean)),
        "true_track_points_dropped": int(true_dropped_total),
        "generated_track_points_dropped": int(generated_dropped_total),
        "true": {str(lag): np.nanmean(np.asarray(values), axis=0).tolist() for lag, values in true_slopes.items()},
        "generated": {str(lag): np.nanmean(np.asarray(values), axis=0).tolist() for lag, values in generated_slopes.items()},
    }


def _deviation_field_task(
    args: tuple[str | None, Path, Path, str, int, int, int], *, progress: _DiagnosticProgress | None = None,
) -> tuple[str, dict[str, Any]]:
    config, weights_dir, c50_weights_dir, group, ediv_ab, ediv_c, n_samples = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    train_embryos, v0_embryos, train_b2, _, train, _ = _build_fold0_training(data)
    if progress is not None:
        progress.start(len(v0_embryos) * n_samples)
    full_anchor = CausalAnchor.fit(train_b2)
    generator = _persistence_generator(data, weights_dir, "c53", group, ediv_ab, ediv_c, c50_weights_dir)
    registration = {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in train_embryos},
    }
    generator.fit(train_b2, registration, "B2", "centered")
    result: dict[str, Any] = {}
    seed_index = 12 if group == "B2" else 13
    for embryo in v0_embryos:
        embryo_tables, _ = build_unit_train_tables(
            data.traj_df, data.cells_df, data.events_df, [embryo], 0, "centered", data.seeds["b1_anonymization_base"]
        )
        true_train = build_training_set(embryo_tables, {embryo: data.envelopes_by_embryo[embryo]})
        true_anchors = {
            (str(state.embryo), int(state.frame)): centered_anchor(full_anchor, state)[0]
            for state in true_train.frames
        }
        embryo_events = [
            row for row in data.events_df.to_dict(orient="records") if str(row.get("embryo")) == str(embryo)
        ]
        true_field = deviation_field_diagnostics(list(true_train.frames), true_anchors, events=embryo_events)
        embryo_traj = data.traj_df[data.traj_df["embryo"].astype(str) == str(embryo)]
        embryo_cells = data.cells_df[data.cells_df["embryo"].astype(str) == str(embryo)]
        eval_frames = data.eval_frames_df[data.eval_frames_df["embryo"].astype(str) == str(embryo)]
        schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in eval_frames.itertuples(index=False)]
        test_inputs = build_b2_test_inputs(
            embryo, embryo_traj, embryo_cells,
            data.events_df[data.events_df["embryo"].astype(str) == str(embryo)],
            schedule, frame="centered",
        )
        generated_fields: list[dict[str, Any]] = []
        for sample_no, seed in enumerate(make_sample_seeds(data.seeds["sampling_base"], 0, seed_index, n_samples)):
            generated = [dataclasses.replace(state, embryo=f"{embryo}::sample{sample_no}") for state in generator.rollout_trajectory(test_inputs, int(seed))]
            generated_anchors = {
                (str(state.embryo), int(state.frame)): centered_anchor(full_anchor, state)[0]
                for state in generated
            }
            generated_fields.append(deviation_field_diagnostics(generated, generated_anchors))
            if progress is not None:
                progress.advance()
        edge_upgrade_suggested = False
        for window in ("100-140", "150-200"):
            true_values = np.asarray(true_field["nearest_neighbor"][window]["value"], dtype=np.float64)
            learned_values = np.asarray([
                item["nearest_neighbor"][window]["value"] for item in generated_fields
            ], dtype=np.float64)
            learned_mean = np.nanmean(learned_values, axis=0) if learned_values.size else np.full(3, np.nan)
            edge_upgrade_suggested = edge_upgrade_suggested or bool(
                np.any(np.isfinite(true_values) & np.isfinite(learned_mean) & (learned_mean < 0.5 * true_values))
            )
        result[str(embryo)] = {
            "true": true_field,
            "generated": generated_fields,
            "n_samples": n_samples,
            "edge_upgrade_suggested": edge_upgrade_suggested,
        }
    return f"c53_{group}", result


def _make_stage_plots(output_dir: Path, stage_rows: dict[str, list[dict[str, Any]]]) -> None:
    import matplotlib.pyplot as plt

    for metric, label in (("p1_delta_vs_R", "P1 Δ_R"), ("p3_local", "P3 local")):
        for variant in ("c50", "c51"):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for key, rows in sorted(stage_rows.items()):
                if not key.startswith(f"{variant}_"):
                    continue
                grouped: dict[int, list[float]] = {}
                for row in rows:
                    grouped.setdefault(int(row["stage"]), []).append(float(row[metric]))
                stages = sorted(grouped)
                ax.plot(stages, [np.mean(grouped[s]) for s in stages], marker=".", label=key.split("_", 2)[1])
            ax.set_xlabel("stage (min)")
            ax.set_ylabel(label)
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(output_dir / f"{metric}_{variant}.png", dpi=150)
            plt.close(fig)


def _git_is_ancestor(commit: str, repo_root: Path) -> bool:
    if not commit or not all(ch in "0123456789abcdef" for ch in str(commit).lower()):
        return False
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", str(commit), "HEAD"],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _validate_d_inputs(
    config: str | None,
    data,
    c50_weights_dir: Path,
    thr_file: Path,
    precheck_file: Path,
) -> dict[str, Any]:
    del config
    repo_root = Path.cwd()
    precheck = json.loads(precheck_file.read_text(encoding="utf-8"))
    constants = precheck.get("constants", {})
    if constants.get("model") != "deviation" or constants.get("noise") != "iid" or constants.get("beta_set") != "window":
        raise ValueError("precheck must be deviation/iid/window")
    if not np.array_equal(np.asarray(constants.get("beta"), dtype=np.float64), D2_BETA):
        raise ValueError("precheck beta mismatch")
    if not np.array_equal(np.asarray(constants.get("noise_std"), dtype=np.float64), D2_NOISE_STD):
        raise ValueError("precheck noise_std mismatch")
    if precheck.get("d_decision", {}).get("stop"):
        raise RuntimeError("precheck d_decision.stop is true")
    precheck_commit = precheck.get("commit")
    if not _git_is_ancestor(str(precheck_commit), repo_root):
        raise ValueError("precheck commit is not an ancestor of HEAD")
    if not thr_file.is_file():
        raise FileNotFoundError(thr_file)
    threshold = json.loads(thr_file.read_text(encoding="utf-8"))
    for key in ("thr_cov90", "g2_thr"):
        if key not in threshold:
            raise ValueError(f"threshold file missing {key}")
    if not np.isfinite(float(threshold["thr_cov90"])):
        raise ValueError("threshold thr_cov90 is non-finite")
    if not isinstance(threshold["g2_thr"], dict):
        raise ValueError("threshold g2_thr must be a mapping")
    for key in ("envelope_oob_macro", "overlap_lt_p01_real_macro"):
        if key not in threshold["g2_thr"] or not np.isfinite(float(threshold["g2_thr"][key])):
            raise ValueError(f"threshold g2_thr missing or non-finite {key}")
    threshold_sha256 = sha256_file(thr_file)
    if threshold_sha256 != EXPECTED_THR_SHA256:
        raise ValueError("threshold sha256 mismatch")
    threshold_commit = threshold.get("commit")
    if str(threshold_commit) != EXPECTED_THR_COMMIT and not str(threshold_commit).startswith(EXPECTED_THR_COMMIT):
        raise ValueError("threshold generated commit mismatch")
    if not _git_is_ancestor(str(threshold_commit), repo_root):
        raise ValueError("threshold commit is not an ancestor of HEAD")
    c50_records = {}
    for group in ("B2", "C2"):
        div_path, mig_path = _weight_paths(c50_weights_dir, group, "c50")
        if not all(path.is_file() and path.with_suffix(".json").is_file() for path in (div_path, mig_path)):
            raise FileNotFoundError(f"missing c50 weights for {group}")
        migration_metadata = json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8"))
        expected_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 50
        if int(migration_metadata.get("seed", -1)) != expected_seed:
            raise ValueError(f"c50 migration seed mismatch for {group}")
        c50_records[group] = {
            "division": str(div_path),
            "migration": str(mig_path),
            "division_sha256": sha256_file(div_path),
            "migration_sha256": sha256_file(mig_path),
            "division_metadata": json.loads(div_path.with_suffix(".json").read_text(encoding="utf-8")),
            "migration_metadata": migration_metadata,
        }
    return {
        "precheck": precheck,
        "precheck_sha256": sha256_file(precheck_file),
        "thr_file": str(thr_file.resolve()),
        "thr_sha256": threshold_sha256,
        "thr": threshold,
        "c50": c50_records,
        "commit": get_git_info(repo_root).get("commit"),
        "data_embryos": list(data.embryos),
    }


def _build_fold0_training(data):
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    v0 = build_training_set(v0_b2, {e: data.envelopes_by_embryo[e] for e in v0_embryos})
    return train_embryos, v0_embryos, train_b2, v0_b2, train, v0


def _window_has_unsupervised(train, deviation, max_t_min: float = 200.16) -> bool:
    return any(
        float(train.frames[int(frame_idx)].t_min) <= max_t_min and not bool(deviation.supervised[row])
        for row, frame_idx in enumerate(train.migration.frame_idx)
    )


class _DiagnosticProgress:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.n_samples: int | None = None
        self.completed = 0

    def _write(self) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({"completed_samples": self.completed, "n_samples": self.n_samples}) + "\n",
                        encoding="utf-8")
        os.replace(temp, self.path)

    def start(self, n_samples: int) -> None:
        self.n_samples = n_samples
        self._write()

    def advance(self) -> None:
        self.completed += 1
        if self.completed % 10 == 0:
            self._write()

    def finish(self) -> None:
        if self.n_samples is not None:
            self._write()


def _read_diagnostic_progress(path: Path) -> dict[str, Any]:
    try:
        progress = json.loads(path.read_text(encoding="utf-8"))
        completed, total = progress["completed_samples"], progress["n_samples"]
        if type(completed) is int and type(total) is int and 0 <= completed <= total:
            return {"completed_samples": completed, "actual_n_samples": total}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"completed_samples": None, "actual_n_samples": None}


def _diagnostic_child(target, args, result_path: Path, progress_path: Path | None) -> None:
    try:
        if progress_path is None:
            result = target(*args)
        else:
            progress = _DiagnosticProgress(progress_path)
            result = target(*args, progress=progress)
            progress.finish()
        message = {"ok": True, "result": result}
    except BaseException as exc:  # pragma: no cover - exercised through parent error handling
        message = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    result_path.write_text(json.dumps(message), encoding="utf-8")


def run_diagnostic_item(
    path: Path,
    target,
    args: tuple[Any, ...],
    *,
    commit: str,
    weights_sha256: dict[str, str],
    params: dict[str, Any],
    timeout_s: float = 10800.0,
    process_holder: list[Any] | None = None,
    track_progress: bool = False,
) -> dict[str, Any]:
    """Run one diagnostic in an isolated process and cache only matching results."""
    expected = {"commit": commit, "weights_sha256": weights_sha256, "params": params}
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in expected.items()):
            return cached
    path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = path.with_suffix(".progress.json")
    progress_path.unlink(missing_ok=True)
    progress_path.with_suffix(".tmp").unlink(missing_ok=True)
    context = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    started = time.monotonic()
    loadavg_start = os.getloadavg()
    # Write the result outside the IPC pipe so the child can exit before join,
    # even when a deviation-field result exceeds the pipe buffer.
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        result_path = Path(scratch) / "result.json"
        process = context.Process(target=_diagnostic_child, args=(
            target, args, result_path, progress_path if track_progress else None,
        ))
        process.start()
        if process_holder is not None:
            process_holder.append(process)
        process.join(timeout=float(timeout_s))
        timed_out = process.is_alive()
        if timed_out:
            process.terminate()
            process.join()
        timing = {
            "elapsed_seconds": time.monotonic() - started,
            "loadavg_start": list(loadavg_start),
            "loadavg_end": list(os.getloadavg()),
        }
        progress_path.with_suffix(".tmp").unlink(missing_ok=True)
        progress_record = _read_diagnostic_progress(progress_path)
        if not timed_out:
            if not result_path.is_file() or process.exitcode != 0:
                raise RuntimeError(f"diagnostic exited without a result: {path.name}")
            message = json.loads(result_path.read_text(encoding="utf-8"))
    if timed_out:
        timeout_payload = {
            **expected, **timing, **progress_record, "timed_out": True,
        }
        path.with_name(path.stem + ".timed_out.json").write_text(
            json.dumps(timeout_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        raise TimeoutError(f"diagnostic timed out: {path.name}")
    if not message.get("ok"):
        raise RuntimeError(str(message.get("error")))
    payload = {**expected, **timing, **progress_record, "timed_out": False, "result": message["result"]}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _train_c53_migration(
    train,
    v0,
    group: str,
    deviation_train,
    deviation_v0,
    seed: int,
    on_epoch_end=None,
) -> tuple[MigrationOperator, list[float], list[dict[str, Any]]]:
    operator = MigrationOperator(group, hidden=128, deviation_input=True)
    v0_curve: list[dict[str, Any]] = []

    def callback(epoch: int, net) -> None:
        score = _migration_v0_loss(
            net,
            v0,
            group,
            train=train,
            deviation=dataclasses.replace(deviation_v0, sigma_z=deviation_train.sigma_z.copy()),
        )
        v0_curve.append({"epoch": int(epoch), "V_0": float(score)})
        if on_epoch_end is not None:
            on_epoch_end(epoch, net)

    curve = operator.fit(
        train,
        0.5,
        20,
        seed=seed,
        target_mode="clean",
        deviation=deviation_train,
        on_epoch_end=callback,
    )
    return operator, curve, v0_curve


def run_d(
    config,
    output_dir: Path,
    weights_dir: Path,
    c50_weights_dir: Path,
    thr_file: Path,
    precheck_file: Path,
    ediv_ab: int,
    ediv_c: int,
    *,
    c50_b2_reference: Path | None = None,
) -> dict[str, Any]:
    """Train c53 and evaluate only fold 0, with resumable diagnostics."""
    started = time.monotonic()
    git_info = get_git_info(Path.cwd())
    expected_b2 = (
        None if c50_b2_reference is None
        else json.loads(c50_b2_reference.read_text(encoding="utf-8"))["result"]
    )
    torch.set_num_threads(1)
    data = load_harness_data(config)
    context = _validate_d_inputs(config, data, c50_weights_dir, thr_file, precheck_file)
    train_embryos, v0_embryos, train_b2, v0_b2, train, v0 = _build_fold0_training(data)
    full_anchor = CausalAnchor.fit(train_b2)
    deviation_train = build_deviation_set(train, loo_causal_anchors(train_b2))
    deviation_v0 = build_deviation_set(v0, {embryo: full_anchor for embryo in v0_embryos})
    if _window_has_unsupervised(train, deviation_train) or _window_has_unsupervised(v0, deviation_v0):
        raise RuntimeError("scoring window contains supervised=False deviation rows")
    output_dir.mkdir(parents=True, exist_ok=False)
    weights_dir.mkdir(parents=True, exist_ok=True)
    training_records: dict[str, Any] = {}
    for group, epochs_div in (("B2", ediv_ab), ("C2", ediv_c)):
        seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 53
        mig_path = weights_dir / f"mig_{group}_c53.pt"
        mig_meta_path = mig_path.with_suffix(".json")
        if mig_path.is_file() and mig_meta_path.is_file():
            metadata = json.loads(mig_meta_path.read_text(encoding="utf-8"))
            if int(metadata.get("seed", -1)) != seed:
                raise ValueError(f"c53 migration seed mismatch for {group}")
            training_records[group] = metadata
            continue
        train_group = train
        v0_group = v0
        div_path, _ = _weight_paths(c50_weights_dir, group, "c50")
        c50_meta = json.loads((c50_weights_dir / f"mig_{group}_c50.json").read_text(encoding="utf-8"))
        operator, curve, v0_curve = _train_c53_migration(
            train_group,
            v0_group,
            group,
            deviation_train,
            deviation_v0,
            seed,
        )
        assert operator.net is not None
        model = M2Generator(
            group, "m2", "m2", 0, 53, data.embryos, base_c=50,
            epochs_div=epochs_div, migration_input="anchor_deviation",
        )
        metadata = model._expected_migration_metadata(train_embryos, deviation_train.sigma_z)
        metadata.update({
            "train_seconds": float(sum(operator.epoch_seconds)),
            "loss_curve": [float(value) for value in curve],
            "v0_curve": v0_curve,
            "commit": get_git_info(Path.cwd()).get("commit"),
            "precheck_sha256": context["precheck_sha256"],
            "thr_sha256": context["thr_sha256"],
            "dropped_by_window": {"train": deviation_train.dropped_by_window, "V_0": deviation_v0.dropped_by_window},
            "sigma_z": deviation_train.sigma_z.tolist(),
            "division_weights": str(div_path),
            "division_metadata_seed": c50_meta.get("seed"),
        })
        mig_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(operator.net.state_dict(), mig_path)
        mig_meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        training_records[group] = metadata
    blocks_started = time.monotonic()
    stage_seconds = {"preparation_and_weights": blocks_started - started}
    weight_hashes = {}
    for variant in ("c50", "c53"):
        weight_hashes[variant] = {}
        for group in ("B2", "C2"):
            division, migration = _weight_paths(weights_dir, group, variant, c50_weights_dir)
            weight_hashes[variant][group] = {"division": sha256_file(division), "migration": sha256_file(migration)}
    inputs = {
        "thr_file": {"path": str(thr_file.resolve()), "sha256": context["thr_sha256"], "commit": context["thr"].get("commit")},
        "precheck": {"path": str(precheck_file.resolve()), "sha256": context["precheck_sha256"]},
    }

    def write_run_manifest(status: str) -> None:
        artifacts = {
            str(path.relative_to(output_dir)): sha256_file(path)
            for path in sorted(output_dir.rglob("*.json"))
            if path.name != "manifest.json"
        }
        write_manifest(
            output_dir, "run_m2_probe_v2", Path.cwd(),
            params={"driver": "d", "config": config, "folds": [0], "ediv_ab": ediv_ab, "ediv_c": ediv_c},
            input_hashes={
                **{record["path"]: record["sha256"] for record in inputs.values()},
                **{f"{variant}/{group}/{kind}": digest for variant, groups in weight_hashes.items()
                   for group, hashes in groups.items() for kind, digest in hashes.items()},
            },
            output_hashes=artifacts,
            extra={"status": status, "stage_seconds": stage_seconds, "elapsed_seconds": time.monotonic() - started},
            git_info={**git_info, "commit": context["commit"]},
        )

    block_tasks = [
        (config, variant, block, weights_dir, c50_weights_dir, ediv_ab, ediv_c)
        for variant in ("c50", "c53")
        for block in (1, 2)
    ]
    raw_blocks: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as executor:
        for variant, block, evaluated in executor.map(_evaluate_block_task, block_tasks):
            raw_blocks[f"{variant}_block{block}"] = evaluated
    raw_blocks_path = output_dir / "blocks_raw.json"
    raw_payload = {**raw_blocks, "_meta": {
        "commit": context["commit"], "folds": [0], "weights_sha256": weight_hashes, **inputs,
    }}
    raw_blocks_path.write_text(json.dumps(raw_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    regression_started = time.monotonic()
    stage_seconds["evaluation_blocks"] = regression_started - blocks_started
    baseline_path = Path("runs/run_m2_probe_v2/20261128_000000/probe_v2.json")
    c50_regression: dict[str, Any] = {}
    c50_failures: dict[str, Any] = {}
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        for block in (1, 2):
            current_rows = raw_blocks[f"c50_block{block}"]["inner"]["rows"]
            baseline_rows = baseline["blocks"][f"c50_block{block}"]["inner"]["rows"]
            result = c50_regression_diff(current_rows, baseline_rows)
            c50_regression[f"c50_block{block}"] = {
                "diff_count": len(result["diffs"]),
                "diffs": result["diffs"][:20],
                "new_fields": result["new_fields"],
            }
            if result["diffs"]:
                c50_failures[f"c50_block{block}"] = result["diffs"]
    gates_started = time.monotonic()
    stage_seconds["c50_regression"] = gates_started - regression_started
    if c50_failures:
        first_block = sorted(c50_failures)[0]
        first_diff = c50_failures[first_block][0]
        (output_dir / "c50_regression_failed.json").write_text(
            json.dumps({"commit": context["commit"], "blocks": c50_failures}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (output_dir / "d_summary.json").write_text(
            json.dumps(
                {
                    "commit": context["commit"],
                    "blocks_raw": str(raw_blocks_path.resolve()),
                    "c50_regression": c50_regression,
                    "stopped": f"c50 regression mismatch in {first_block} at {first_diff[0]}",
                    "folds": [0],
                },
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        write_run_manifest("c50_regression_mismatch")
        raise RuntimeError(f"c50 regression mismatch in {first_block} at {first_diff[0]}")
    r1: dict[str, Any] = {group: {} for group in ("B2", "C2")}
    for group in ("B2", "C2"):
        for variant in ("c50", "c53"):
            first = _r1_block_data(raw_blocks[f"{variant}_block1"], group, variant, 1)
            second = _r1_block_data(raw_blocks[f"{variant}_block2"], group, variant, 2)
            r1[group][variant] = r1_decide(first, second, float(context["thr"]["thr_cov90"]))
    r1["summary_C2"] = {variant: r1["C2"][variant]["decision"] for variant in ("c50", "c53")}
    all_rows = [row for evaluated in raw_blocks.values() for row in evaluated["inner"]["rows"]]
    previews: dict[str, Any] = {}
    for group in ("B2", "C2"):
        for variant in ("c50", "c53"):
            selected = [
                row for row in all_rows
                if str(row.get("generator", "")).startswith(f"M2_{group}_{variant}_")
            ]
            preview = dev_gate_preview(
                selected,
                sorted({str(row["generator"]) for row in selected}),
                "L0",
                context["thr"]["g2_thr"],
                float(context["thr"]["thr_cov90"]),
            )
            previews[f"{group}_{variant}"] = preview
    c53_c2_fields = {}
    c53_c2_preview = previews.get("C2_c53", {})
    generator_values = c53_c2_preview.get("generators", {})
    for field, metric in (("envelope_oob_macro", "G2_oob"), ("overlap_lt_p01_real_macro", "G2_overlap")):
        values = [
            details[metric]["mean"]
            for details in generator_values.values()
            if isinstance(details.get(metric, {}).get("mean"), (float, int))
        ]
        c53_c2_fields[field] = float(np.mean(values)) if values else float("nan")
    gate_stop = g2_stop(c53_c2_fields, context["thr"]["g2_thr"])
    absolute_comparison: dict[str, Any] = {group: {} for group in ("B2", "C2")}
    metric_names = (
        "p3_local_macro", "p3_full_macro", "width_90_um_macro", "coverage_90_macro",
        "envelope_oob_macro", "overlap_lt_p01_real_macro",
    )
    for group in ("B2", "C2"):
        for label in ("R", "L0", "L2", "c50", "c53"):
            selected: list[dict[str, Any]] = []
            for block in (1, 2):
                block_name = "c50" if label in {"R", "L0", "L2", "c50"} else "c53"
                rows = raw_blocks[f"{block_name}_block{block}"]["inner"]["rows"]
                if label in {"R", "L0", "L2"}:
                    selected.extend(row for row in rows if row.get("generator") == label)
                else:
                    selected.extend(
                        row for row in rows
                        if row.get("generator") == f"M2_{group}_{label}_b{block}"
                    )
            absolute_comparison[group][label] = {
                "n": len(selected),
                "mean": {
                    metric: _finite_mean([float(row[metric]) for row in selected])
                    for metric in metric_names
                },
                "by_embryo": {
                    embryo: {
                        metric: _finite_mean([float(row[metric]) for row in selected if str(row["embryo"]) == embryo])
                        for metric in metric_names
                    }
                    for embryo in sorted({str(row["embryo"]) for row in selected})
                },
            }
    v0_started = time.monotonic()
    stage_seconds["r1_gates_and_absolute_comparison"] = v0_started - gates_started
    c50_v0_baseline: dict[str, float] = {}
    for group in ("B2", "C2"):
        mig_path = Path(context["c50"][group]["migration"])
        operator = _load_migration_operator(
            group, 128, mig_path,
            np.asarray(context["c50"][group]["migration_metadata"]["sigma_z"], dtype=np.float64),
        )
        assert operator.net is not None
        c50_v0_baseline[group] = _migration_v0_loss(operator.net, v0, group, train=train)
    pre_diag = {
        "commit": context["commit"],
        "blocks_raw": str(raw_blocks_path.resolve()),
        "c50_regression": c50_regression,
        "r1": r1,
        "absolute_comparison": absolute_comparison,
        "training": training_records,
        "dev_gate_preview": previews,
        "g2_stop": gate_stop,
        "c50_v0_baseline": c50_v0_baseline,
        "C1": "unchanged; G1/G2 not judged",
        **inputs,
        "folds": [0],
    }
    (output_dir / "d_pre_diag.json").write_text(json.dumps(pre_diag, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    diagnostics_started = time.monotonic()
    stage_seconds["c50_v0_baseline_and_pre_diag"] = diagnostics_started - v0_started
    status = "diagnostic_failed"
    try:
        diagnostics = _run_d_diagnostics(
            config, output_dir / "diag", weights_dir, c50_weights_dir, ediv_ab, ediv_c,
            context["commit"], weight_hashes, expected_b2,
        )
        summary = {**pre_diag, "blocks": raw_blocks, "diagnostics": diagnostics}
        (output_dir / "d_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        status = "completed"
        return summary
    except TimeoutError:
        status = "diagnostic_timeout"
        raise
    finally:
        stage_seconds["diagnostics"] = time.monotonic() - diagnostics_started
        write_run_manifest(status)


def _run_d_diagnostics(
    config, diag_dir, weights_dir, c50_weights_dir, ediv_ab, ediv_c, commit, weight_hashes, expected_b2,
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for variant in ("c50", "c53"):
        for group in ("B2", "C2"):
            item = f"{variant}_{group}_single_step"
            params = {"variant": variant, "group": group, "n_samples": 400 if group == "B2" else 100,
                      "n_z": 64, "max_t_min": 200.16}
            diagnostics[item] = run_diagnostic_item(
                diag_dir / f"{item}.json",
                _single_step_task,
                ((config, weights_dir, c50_weights_dir, variant, group, params["n_samples"], params["n_z"]),),
                commit=commit, weights_sha256=weight_hashes[variant][group], params=params, track_progress=True,
            )
            if item == "c50_B2_single_step" and expected_b2 is not None:
                if json.dumps(diagnostics[item]["result"], sort_keys=True) != json.dumps(expected_b2, sort_keys=True):
                    raise RuntimeError("c50 B2 single-step result differs from the prior run")
    ablation_specs = [
        ("c50", "all_mean"),
        ("c53", "all_mean"),
        ("c53", "migration_mean"),
        ("c53", "no_delta_g2_5"),
    ]
    for variant, sampling_mode in ablation_specs:
        for group in ("B2", "C2"):
            item = f"{variant}_{group}_{sampling_mode}"
            params = {"variant": variant, "group": group, "sampling_mode": sampling_mode, "n_samples": M_DEFAULT}
            diagnostics[item] = run_diagnostic_item(
                diag_dir / f"{item}.json",
                _ablation_task,
                ((config, variant, group, weights_dir, c50_weights_dir, ediv_ab, ediv_c, sampling_mode, params["n_samples"]),),
                commit=commit, weights_sha256=weight_hashes[variant][group], params=params, track_progress=True,
            )
    for group in ("B2", "C2"):
        item = f"c53_{group}_deviation_field"
        params = {"variant": "c53", "group": group, "n_samples": 32, "max_t_min": 200.16}
        diagnostics[item] = run_diagnostic_item(
            diag_dir / f"{item}.json",
            _deviation_field_task,
            ((config, weights_dir, c50_weights_dir, group, ediv_ab, ediv_c, params["n_samples"]),),
            commit=commit, weights_sha256=weight_hashes["c53"][group], params=params, track_progress=True,
        )
    return diagnostics


def run_probe_v2(
    config: str | None,
    output_dir: Path,
    threshold: float,
    weights_dir: Path,
    ediv_ab: int,
    ediv_c: int,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    data = load_harness_data(config)
    weights_dir.mkdir(parents=True, exist_ok=True)
    weight_records = {}
    for group, ediv in (("B2", ediv_ab), ("C2", ediv_c)):
        for variant in ("c50", "c51"):
            weight_records[f"{group}_{variant}"] = _train_operator_weights(data, weights_dir, group, ediv, variant)
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_blocks: dict[str, Any] = {}
    decisions: dict[str, Any] = {}
    stage_rows: dict[str, list[dict[str, Any]]] = {}
    block_tasks = [
        (config, variant, block, weights_dir, ediv_ab, ediv_c)
        for variant in ("c50", "c51")
        for block in (1, 2)
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        block_results = list(executor.map(_evaluate_block_task, block_tasks))
    for variant, block, evaluated in sorted(block_results, key=lambda item: (item[0], item[1])):
        raw_blocks[f"{variant}_block{block}"] = evaluated
        for group in ("B2", "C2"):
            stage_rows[f"{variant}_{group}_block{block}"] = _stage_metrics(
                evaluated, data, f"M2_{group}_{variant}_b{block}"
            )
        rows = pd.DataFrame(evaluated["inner"]["rows"])
        for group in ("B2", "C2"):
            control = f"CTL_{group}mig_{variant}_b{block}"
            experiment = f"M2_{group}_{variant}_b{block}"
            control_rows = rows[rows["generator"] == control].copy()
            group_rows = rows[rows["generator"] == experiment].copy()
            merged = group_rows.merge(control_rows, on=["fold_id", "embryo"], suffixes=("_group", "_control"))
            block_data = {"D": {window: [] for window in ("full", "early", "late")}, "rows": []}
            stages = tuple(range(10, 210, 10))
            for row in merged.to_dict(orient="records"):
                bg = {int(k): float(v) for k, v in row["p1_delta_vs_R_by_stage_group"].items()}
                bc = {int(k): float(v) for k, v in row["p1_delta_vs_R_by_stage_control"].items()}
                for window, use in (("full", stages), ("early", tuple(s for s in stages if 10 <= s <= 40)), ("late", tuple(s for s in stages if 150 <= s <= 200))):
                    block_data["D"][window].append({"embryo": row["embryo"], "W_group": float(np.mean([bg[s] for s in use])), "W_control": float(np.mean([bc[s] for s in use]))})
                block_data["rows"].append({"embryo": row["embryo"], "p3_local_group": row["p3_local_macro_group"], "p3_local_control": row["p3_local_macro_control"], "cov90_group": row["coverage_90_macro_group"]})
            decisions.setdefault(group, {}).setdefault(variant, {})[block] = block_data
    r1 = {group: {variant: r1_decide(decisions[group][variant][1], decisions[group][variant][2], threshold) for variant in ("c50", "c51")} for group in ("B2", "C2")}
    r1["summary_C2"] = r1_summarize(r1["C2"])
    pre_diagnostics = {
        "blocks": raw_blocks,
        "r1": r1,
        "weights": weight_records,
        "elapsed_seconds_to_r1": time.perf_counter() - started,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }
    (output_dir / "probe_v2.json").write_text(
        json.dumps(pre_diagnostics, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "r1_decision.json").write_text(
        json.dumps(r1, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    if r1["summary_C2"] != "continue":
        raise RuntimeError(f"§8 stop: C2 R1 summary is {r1['summary_C2']}")
    ablations: dict[str, Any] = {}
    ablation_tasks = [
        (config, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode)
        for variant in ("c50", "c51")
        for group in ("B2", "C2")
        for sampling_mode in ("migration_mean", "all_mean", "no_delta_g2_5")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        for name, result in executor.map(_ablation_task, ablation_tasks):
            ablations[name] = result
    response: dict[str, Any] = {}
    response_tasks = [
        (config, weights_dir, variant, group)
        for variant in ("c50", "c51")
        for group in ("B2", "C2")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        for name, result in executor.map(_single_step_task, response_tasks):
            response[name] = result
    persistence: dict[str, Any] = {}
    persistence_tasks = [
        (config, weights_dir, variant, group, ediv_ab, ediv_c)
        for variant in ("c50", "c51")
        for group in ("B2", "C2")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        for name, result in executor.map(_persistence_task, persistence_tasks):
            persistence[name] = result
    for group in ("B2", "C2"):
        base = np.asarray(response[f"c50_{group}"]["single_step"]["std_z"], dtype=np.float64)
        p1_c50 = np.mean([row["p1_delta_vs_R"] for row in stage_rows[f"c50_{group}_block1"]])
        p1_c51 = np.mean([row["p1_delta_vs_R"] for row in stage_rows[f"c51_{group}_block1"]])
        p3_c50 = np.mean([row["p3_local"] for row in stage_rows[f"c50_{group}_block1"]])
        p3_c51 = np.mean([row["p3_local"] for row in stage_rows[f"c51_{group}_block1"]])
        for variant in ("c50", "c51"):
            current = np.asarray(response[f"{variant}_{group}"]["single_step"]["std_z"], dtype=np.float64)
            response[f"{variant}_{group}"]["single_step"]["std_ratio_c51_to_c50"] = (current / base).tolist()
            response[f"{variant}_{group}"]["response_slope"]["ratio_to_attenuation_upper"] = (
                np.asarray(response[f"{variant}_{group}"]["response_slope"]["ratio_to_true_beta"], dtype=np.float64)
                / np.asarray([0.89, 0.85, 0.93], dtype=np.float64)
            ).tolist()
        ratio = np.asarray(response[f"c51_{group}"]["single_step"]["std_ratio_c51_to_c50"])
        residual = np.asarray(response[f"c51_{group}"]["single_step"]["residual_z_std"])
        contraction = _contraction_label(
            r1[group]["c51"]["decision"], p1_c50, p1_c51, p3_c50, p3_c51, ratio, residual
        )
        response[f"c51_{group}"]["contraction_label"] = bool(contraction)
    diagnostics = {
        "training": weight_records,
        "stage_metrics": stage_rows,
        "rolling_ablation": ablations,
        "single_step": response,
        "persistence": persistence,
    }
    payload = {
        "blocks": raw_blocks,
        "r1": r1,
        "weights": weight_records,
        "diagnostics": diagnostics,
        "elapsed_seconds": time.perf_counter() - started,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }
    _make_stage_plots(output_dir, stage_rows)
    (output_dir / "probe_v2.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "r1_decision.json").write_text(json.dumps(r1, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", choices=("probe_v2", "d"), default="probe_v2")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thr-cov90", type=float, default=None)
    parser.add_argument("--weights-dir", type=Path, default=Path("runs/run_m2_probe_v2/weights"))
    parser.add_argument("--c50-weights-dir", type=Path, default=Path("runs/run_m2_probe_v2/weights"))
    parser.add_argument("--thr-file", type=Path, default=Path("runs/run_m2_cov90_threshold/20261129_151902/cov90_threshold.json"))
    parser.add_argument("--precheck-file", type=Path, default=Path("runs/run_m2_ou_sigma_aug/20261129_220000/ou_sigma_aug.json"))
    parser.add_argument("--c50-b2-reference", type=Path, default=Path("/private/tmp/m2-run-d-9f00e03/diag/c50_B2_single_step.json"))
    parser.add_argument("--ediv-ab", type=int, default=150)
    parser.add_argument("--ediv-c", type=int, default=60)
    args = parser.parse_args()
    if args.driver == "d":
        run_d(
            args.config,
            args.output_dir,
            args.weights_dir,
            args.c50_weights_dir,
            args.thr_file,
            args.precheck_file,
            args.ediv_ab,
            args.ediv_c,
            c50_b2_reference=args.c50_b2_reference,
        )
    else:
        if args.thr_cov90 is None:
            parser.error("--thr-cov90 is required for --driver probe_v2")
        run_probe_v2(args.config, args.output_dir, args.thr_cov90, args.weights_dir, args.ediv_ab, args.ediv_c)


if __name__ == "__main__":
    main()
