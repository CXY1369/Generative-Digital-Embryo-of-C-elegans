#!/usr/bin/env python3
"""M2 3b-1 probe helpers and the C2 R1 decision."""

from __future__ import annotations

import argparse
import json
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
from embryo4d.manifest import get_git_info
from embryo4d.models.division import DivisionOperator
from embryo4d.models.features import DT_MIN, FrameFeatures, FrameState, GROUPS, build_training_set, encode_frame
from embryo4d.models.generator import M2Generator
from embryo4d.models.migration import MigrationNet, MigrationOperator, make_migration_batch
from embryo4d.models.networks import TorchFeatures, collate_frames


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


def _registration(data, train_embryos: list[str]) -> dict[str, Any]:
    return {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in sorted(train_embryos)},
    }


def _weight_paths(weights_dir: Path, group: str, variant: str) -> tuple[Path, Path]:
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


def _migration_v0_loss(net, train, group: str) -> float:
    """Evaluate one fixed V0 draw; the same tau/z draw is reused by every epoch."""
    rng = np.random.default_rng(0)
    batch = (
        np.unique(train.migration.frame_idx)
        if group == "C2"
        else np.arange(len(train.migration.frame_idx), dtype=np.int64)
    )
    tf, extra, moving_rows, delta, _, z = make_migration_batch(train, batch, group, 0.0, rng)
    with torch.no_grad():
        raw = net(tf, extra)[moving_rows]
        sigma = torch.as_tensor(train.sigma_z, dtype=torch.float32)
        velocity = raw * sigma
        return float(((velocity - (delta - z)) ** 2).mean())


def _load_division_operator(group: str, hidden: int, path: Path) -> DivisionOperator:
    operator = DivisionOperator(group, hidden=hidden)
    from embryo4d.models.division import DivisionNet

    operator.net = DivisionNet(group, hidden=hidden)
    operator.net.load_state_dict(torch.load(path, map_location="cpu"))
    operator.net.eval()
    return operator


def _load_migration_operator(group: str, hidden: int, path: Path, sigma_z: np.ndarray) -> MigrationOperator:
    operator = MigrationOperator(group, hidden=hidden)
    operator.net = MigrationNet(group, hidden=hidden)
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
    else:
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


def _block_specs(data, variant: str, block: int, weights_dir: Path, ediv_ab: int, ediv_c: int) -> list[GeneratorSpec]:
    baselines = {spec.name: spec for spec in m1_baseline_specs()}
    specs = [baselines["L0"], baselines["L2"]]
    seed_indices = {"B2": (12, 15), "C2": (13, 16)}
    c = 50 if variant == "c50" else 51
    for group in ("B2", "C2"):
        ediv = ediv_ab if group == "B2" else ediv_c
        div_path, mig_path = _weight_paths(weights_dir, group, variant)
        seed_index = seed_indices[group][block - 1]
        common = {
            "group": group, "migration": "m2", "fold_id": 0, "c": c, "base_c": 50,
            "all_embryos": data.embryos, "epochs_div": ediv, "epochs_mig": 20,
            "multistep": variant == "c51", "migration_weights": str(mig_path),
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
) -> list[GeneratorSpec]:
    baselines = {spec.name: spec for spec in m1_baseline_specs()}
    div_path, mig_path = _weight_paths(weights_dir, group, variant)
    c = 50 if variant == "c50" else 51
    ediv = ediv_ab if group == "B2" else ediv_c
    common = {
        "group": group,
        "migration": "m2",
        "fold_id": 0,
        "c": c,
        "base_c": 50,
        "all_embryos": data.embryos,
        "epochs_div": ediv,
        "epochs_mig": 20,
        "multistep": variant == "c51",
        "migration_weights": str(mig_path),
    }
    return [
        baselines["L0"],
        baselines["L2"],
        GeneratorSpec(
            f"CTL_{group}mig_{variant}_{sampling_mode}",
            M2Generator,
            {**common, "division": "l2", "sampling_mode": "full"},
            "B2",
            "B2",
            12 if group == "B2" else 13,
            M_DEFAULT,
        ),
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
            M_DEFAULT,
        ),
    ]


def _evaluate_block_task(args: tuple[str | None, str, int, Path, int, int]) -> tuple[str, int, dict[str, Any]]:
    config, variant, block, weights_dir, ediv_ab, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _block_specs(data, variant, block, weights_dir, ediv_ab, ediv_c)
    return variant, block, evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)


def _ablation_task(args: tuple[str | None, str, str, Path, int, int, str]) -> tuple[str, dict[str, Any]]:
    config, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _diagnostic_specs(data, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode)
    evaluated = evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)
    target = f"M2_{group}_{variant}_{sampling_mode}"
    return f"{variant}_{group}_{sampling_mode}", {
        "stage_metrics": _stage_metrics(evaluated, data, target),
        "rows": [row for row in evaluated["inner"]["rows"] if row["generator"] == target],
    }


def _single_step_task(args: tuple[str | None, Path, str, str]) -> tuple[str, dict[str, Any]]:
    config, weights_dir, variant, group = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    return f"{variant}_{group}", _single_step_diagnostics(data, weights_dir, variant, group)


def _persistence_task(args: tuple[str | None, Path, str, str, int, int]) -> tuple[str, dict[str, Any]]:
    config, weights_dir, variant, group, ediv_ab, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    return f"{variant}_{group}", _persistence_diagnostics(data, weights_dir, variant, group, ediv_ab, ediv_c, n_samples=32)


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
) -> np.ndarray:
    """Sample n_z draws in one network batch, preserving sequential RNG order."""
    moving_idx = np.asarray(moving_idx, dtype=np.int64)
    if len(moving_idx) == 0:
        return np.empty((n_z, 0, 3), dtype=np.float64)
    tf = _sampling_features(feats, operator.group, moving_idx)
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
            extra = operator._extra_for_state(y, step / 8.0, expanded_idx, int(repeated.x_rel.shape[0]), repeated.x_rel.device)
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


def _single_step_diagnostics(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    n_samples: int = 400,
    n_z: int = 64,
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
    _, mig_path = _weight_paths(weights_dir, group, variant)
    metadata = json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8"))
    operator = _load_migration_operator(group, 128, mig_path, np.asarray(metadata["sigma_z"], dtype=np.float64))
    rows_by_frame: dict[int, list[tuple[int, int]]] = {}
    for row, (frame, cell) in enumerate(zip(v0.migration.frame_idx, v0.migration.cell_idx, strict=True)):
        rows_by_frame.setdefault(int(frame), []).append((row, int(cell)))
    all_rows = np.arange(len(v0.migration.frame_idx), dtype=np.int64)
    rng = np.random.default_rng(20261127)
    chosen = rng.choice(all_rows, size=min(n_samples, len(all_rows)), replace=len(all_rows) < n_samples)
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
        values = _sample_many_z(operator, features, moving_cells, seed, n_z)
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
        true = np.asarray(v0.migration.delta[int(row)], dtype=np.float64)
        true_deltas.append(true)
        lo, hi = np.percentile(base, [5.0, 95.0], axis=0, method="linear")
        coverages.append((true >= lo) & (true <= hi))
        widths.append(hi - lo)
        residual_z.append(np.divide(true - base.mean(axis=0), base.std(axis=0, ddof=0), out=np.full(3, np.nan), where=base.std(axis=0, ddof=0) > 0))
        derivatives.append(np.diagonal(np.mean((plus - minus) / 2.0, axis=0)))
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
            "true_beta": beta.tolist(),
            "ratio_to_true_beta": (np.mean(derivatives, axis=0) / beta).tolist(),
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
) -> dict[str, Any]:
    """Compare lagged deviation slopes for generated and V0 trajectories."""
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    div_path, mig_path = _weight_paths(weights_dir, group, variant)
    c = 50 if variant == "c50" else 51
    generator = M2Generator(
        group=group,
        division="m2",
        migration="m2",
        fold_id=0,
        c=c,
        base_c=50,
        all_embryos=data.embryos,
        epochs_div=ediv_ab if group == "B2" else ediv_c,
        epochs_mig=20,
        division_weights=str(div_path),
        migration_weights=str(mig_path),
        multistep=variant == "c51",
    )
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
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thr-cov90", type=float, required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path("runs/run_m2_probe_v2/weights"))
    parser.add_argument("--ediv-ab", type=int, default=150)
    parser.add_argument("--ediv-c", type=int, default=60)
    args = parser.parse_args()
    run_probe_v2(args.config, args.output_dir, args.thr_cov90, args.weights_dir, args.ediv_ab, args.ediv_c)


if __name__ == "__main__":
    main()
