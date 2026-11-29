#!/usr/bin/env python3
"""Select migration augmentation for direction A on a canonical OU precheck."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embryo4d.config import load_config
from embryo4d.eval.harness_m2 import build_inner_split, build_unit_train_tables, load_harness_data
from embryo4d.manifest import create_run_dir, get_git_info, write_manifest
from embryo4d.models.features import (
    DT_MIN,
    GROUPS,
    FrameFeatures,
    FrameState,
    build_training_set,
    encode_frame,
)
from embryo4d.models.migration import MigrationOperator
from embryo4d.models.networks import TorchFeatures, collate_frames
from embryo4d.models.synthetic_ou import (
    OU_BETA,
    OU_NOISE_STD,
    SYN_ENVELOPE_AXES,
    canonical_at,
    make_canonical,
    make_ou_training_set,
    synthetic_keys,
)


N_LETTERS = 7
TRAIN_EMBRYOS = 13
TRAIN_FRAMES = 145
ROLL_EMBRYOS = 4
ROLL_STEPS = 144
CANON_SEED = 20261201
TRAIN_SEED = 20261202
ROLL_SEED = 20261203
FIT_SEED = 20261210
HIDDEN = 128
EPOCHS = 20
T_REF = (60, 100, 140)
CANDIDATE_SIGMAS = (0.15, 0.25, 0.5)
ANCHORS = frozenset({"estimated", "known"})


def _experiment_values(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    values: dict[str, Any] = {
        "n_letters": N_LETTERS,
        "train_embryos": TRAIN_EMBRYOS,
        "train_frames": TRAIN_FRAMES,
        "roll_embryos": ROLL_EMBRYOS,
        "roll_steps": ROLL_STEPS,
        "canon_seed": CANON_SEED,
        "train_seed": TRAIN_SEED,
        "roll_seed": ROLL_SEED,
        "fit_seed": FIT_SEED,
        "hidden": HIDDEN,
        "epochs": EPOCHS,
        "beta": OU_BETA.copy(),
        "noise_std": OU_NOISE_STD.copy(),
        "envelope_axes": SYN_ENVELOPE_AXES.copy(),
        "candidate_sigmas": tuple(CANDIDATE_SIGMAS),
        "t_ref": tuple(T_REF),
    }
    if overrides:
        unknown = set(overrides) - set(values)
        if unknown:
            raise ValueError(f"unknown experiment override(s): {sorted(unknown)}")
        values.update(overrides)
    return values


def _json_value(value: Any) -> Any:
    return value.tolist() if isinstance(value, np.ndarray) else list(value) if isinstance(value, tuple) else value


def _combo_params(
    group: str,
    target: str,
    sigma: float,
    r2: np.ndarray,
    scale: np.ndarray,
    sigma_v: np.ndarray,
    anchor: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    params = {
        "group": group,
        "target": target,
        "sigma": float(sigma),
        "r2": np.asarray(r2, dtype=np.float64).tolist(),
        "scale": np.asarray(scale, dtype=np.float64).tolist(),
        "sigma_v": np.asarray(sigma_v, dtype=np.float64).tolist(),
        "anchor": anchor,
    }
    params.update({key: _json_value(value) for key, value in values.items()})
    return params


def _inner_train_v0_embryos(data) -> tuple[list[str], list[str]]:
    _, train_embryos, v0_embryos = build_inner_split(0, data.embryos)
    train_embryos = list(train_embryos)
    v0_embryos = list(v0_embryos)
    expected_v0 = ["Sample08", "Sample18", "Sample20"]
    if sorted(v0_embryos) != expected_v0:
        raise AssertionError(f"fold 0 V_0 mismatch: {v0_embryos!r}")
    if set(train_embryos) & set(v0_embryos):
        raise AssertionError("fold 0 I_0 and V_0 overlap")
    return train_embryos, v0_embryos


def _design_matrix(features_by_key: dict[str, tuple[int, np.ndarray, int]]) -> np.ndarray:
    root_dim = 10
    letter_dim = 10 * 6
    special_dim = 2
    matrix = np.zeros((len(features_by_key), 1 + root_dim + letter_dim + special_dim), dtype=np.float64)
    for row, key in enumerate(sorted(features_by_key)):
        root, letters, special = features_by_key[key]
        matrix[row, 0] = 1.0
        matrix[row, 1 + int(root)] = 1.0
        for depth, letter in enumerate(np.asarray(letters, dtype=np.int64)):
            if letter >= 0:
                matrix[row, 1 + root_dim + depth * 6 + int(letter)] = 1.0
        if int(special) >= 0:
            matrix[row, 1 + root_dim + letter_dim + int(special)] = 1.0
    return matrix


def _adjusted_r2(design: np.ndarray, values: np.ndarray) -> tuple[float, float, int, int]:
    rank = int(np.linalg.matrix_rank(design))
    p = rank - 1
    fitted = design @ np.linalg.lstsq(design, values, rcond=None)[0]
    residual = float(np.sum((values - fitted) ** 2))
    centered = values - values.mean()
    total = float(np.sum(centered * centered))
    r2 = 1.0 if total == 0.0 and residual == 0.0 else 1.0 - residual / total if total > 0.0 else 0.0
    denominator = len(values) - p - 1
    adjusted = 1.0 - (1.0 - r2) * (len(values) - 1) / denominator if denominator > 0 else r2
    return float(r2), float(adjusted), len(values), p


def estimate_canonical_structure(data) -> dict[str, Any]:
    """Estimate canonical structure only from fold-0 I_0."""
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    if set(train_embryos) & set(v0_embryos):
        raise AssertionError("I_0 and V_0 overlap")
    train_b2, _ = build_unit_train_tables(
        data.traj_df,
        data.cells_df,
        data.events_df,
        train_embryos,
        0,
        "centered",
        data.seeds["b1_anonymization_base"],
    )
    train = build_training_set(
        train_b2,
        {embryo: data.envelopes_by_embryo[embryo] for embryo in train_embryos},
    )
    if set(train.embryos) != set(train_embryos) or set(train.embryos) & set(v0_embryos):
        raise AssertionError("canonical structure used an embryo outside I_0")

    reference_records: list[dict[str, Any]] = []
    adjusted_values: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for t_min in T_REF:
        grid = int(round(float(t_min) / DT_MIN))
        states = {
            state.embryo: state
            for state in train.frames
            if int(round(float(state.t_min) / DT_MIN)) == grid
        }
        by_key: dict[str, dict[str, np.ndarray]] = {}
        identity: dict[str, tuple[int, np.ndarray, int]] = {}
        for embryo, state in states.items():
            features = encode_frame(state, "B2", train.envelope_axes)
            for cell_no, key in enumerate(state.attrs.keys):
                by_key.setdefault(str(key), {})[embryo] = state.pos[cell_no].copy()
                identity[str(key)] = (
                    int(features.b2_root[cell_no]),
                    np.asarray(features.b2_letters[cell_no], dtype=np.int64).copy(),
                    int(features.b2_special[cell_no]),
                )
        common = {key: values for key, values in by_key.items() if len(values) >= 3}
        typical = {key: np.mean(np.stack(list(values.values())), axis=0) for key, values in common.items()}
        features_by_key = {key: identity[key] for key in sorted(typical)}
        design = _design_matrix(features_by_key)
        adjusted_axis = []
        raw_axis = []
        typical_positions = np.stack([typical[key] for key in sorted(typical)], axis=0)
        for axis in range(3):
            raw, adjusted, n, p = _adjusted_r2(design, typical_positions[:, axis])
            raw_axis.append(raw)
            adjusted_axis.append(adjusted)
        scale_axis = typical_positions.std(axis=0, ddof=0)
        adjusted_values.append(np.asarray(adjusted_axis, dtype=np.float64))
        scales.append(scale_axis)
        reference_records.append(
            {
                "t_min": int(t_min),
                "n": int(len(typical_positions)),
                "p": int(np.linalg.matrix_rank(design) - 1),
                "r2_axis": raw_axis,
                "adjusted_r2_axis": adjusted_axis,
                "scale_axis": scale_axis.tolist(),
            }
        )

    pair_values: dict[tuple[str, str], list[np.ndarray]] = {}
    for row, (frame_idx, cell_idx) in enumerate(zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)):
        state = train.frames[int(frame_idx)]
        key = str(state.attrs.keys[int(cell_idx)])
        pair_values.setdefault((state.embryo, key), []).append(train.migration.delta[row])
    by_key: dict[str, list[np.ndarray]] = {}
    for (embryo, key), values in pair_values.items():
        by_key.setdefault(key, []).append(np.mean(np.stack(values), axis=0))
    velocities = np.stack([np.mean(np.stack(values), axis=0) for values in by_key.values() if len(values) >= 3])
    sigma_v = velocities.std(axis=0, ddof=0)
    adjusted = np.mean(np.stack(adjusted_values), axis=0)
    scale = np.mean(np.stack(scales), axis=0)
    return {
        "train_embryos": sorted(train_embryos),
        "v0_embryos": sorted(v0_embryos),
        "reference_times": reference_records,
        "r2_axis": np.clip(adjusted, 0.05, 0.95).tolist(),
        "scale_axis": scale.tolist(),
        "sigma_v_axis": sigma_v.tolist(),
        "gemini_r2_axis": [0.84, 0.13, 0.59],
    }


def _result_sigma(result: dict[str, Any]) -> float:
    for key in ("sigma_aug_mig_um", "sigma", "sigma_aug"):
        if key in result:
            return float(result[key])
    raise KeyError("result is missing sigma_aug_mig_um")


def _result_ratios(result: dict[str, Any]) -> np.ndarray:
    value = result.get("ratios", result.get("ratio"))
    if value is None:
        raise KeyError("result is missing ratios")
    return np.asarray(value, dtype=np.float64)


def select_sigma_aug(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the best noisy-current candidate and apply the precheck stop rules."""
    if not results:
        raise ValueError("results must not be empty")
    group = str(results[0].get("group", ""))
    clean = next((item for item in results if item.get("target") == "clean"), None)
    noisy = [item for item in results if item.get("target") == "noisy_current"]
    if clean is None or not noisy:
        raise ValueError("results must contain one clean control and noisy_current candidates")
    scores: dict[str, float] = {}
    ratios: dict[str, list[float]] = {}
    for item in results:
        sigma = _result_sigma(item)
        ratio = _result_ratios(item)
        score = float(item.get("score", np.mean(np.abs(np.log(ratio)))))
        label = "clean" if item.get("target") == "clean" else str(sigma)
        scores[label] = score
        ratios[label] = ratio.tolist()
    finite_noisy = [item for item in noisy if np.isfinite(float(item.get("score", np.mean(np.abs(np.log(_result_ratios(item)))))))]
    best = None
    selected = None
    if finite_noisy:
        min_score = min(float(item.get("score", np.mean(np.abs(np.log(_result_ratios(item)))))) for item in finite_noisy)
        tied = [item for item in finite_noisy if float(item.get("score", np.mean(np.abs(np.log(_result_ratios(item)))))) <= min_score + 0.01]
        best = min(tied, key=_result_sigma)
        selected = _result_sigma(best)

    stop_reasons: list[str] = []
    all_scores = list(scores.values())
    all_ratios = [value for value in ratios.values() for value in value]
    if not np.all(np.isfinite(np.asarray(all_scores + all_ratios, dtype=np.float64))):
        stop_reasons.append("nonfinite")
    if best is not None:
        best_ratios = _result_ratios(best)
        if np.any((best_ratios < 0.70) | (best_ratios > 1.25)):
            stop_reasons.append("best_out_of_range")
        clean_ratios = _result_ratios(clean)
        if np.all(clean_ratios <= 1.25):
            stop_reasons.append("clean_not_reproduced")
        clean_score = scores["clean"]
        best_score = scores[str(_result_sigma(best))]
        if best_score >= clean_score:
            stop_reasons.append("noisy_not_better")
        if math.isclose(selected, 0.5, rel_tol=0.0, abs_tol=0.0):
            stop_reasons.append("boundary_best_upper")
    notes = ["boundary_best_lower"] if selected is not None and math.isclose(selected, 0.15, rel_tol=0.0, abs_tol=0.0) else []
    return {
        "group": group,
        "selected": selected,
        "scores": scores,
        "ratios": ratios,
        "stop_reasons": stop_reasons,
        "notes": notes,
    }


def _sampling_features(feats: FrameFeatures, group: str, moving_idx: np.ndarray) -> TorchFeatures:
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
    def repeat_rows(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value.repeat((repeats,) + (1,) * (value.ndim - 1))

    n = int(tf.x_rel.shape[0])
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


def _sample_many_z(operator: MigrationOperator, feats: FrameFeatures, moving_idx: np.ndarray, seed: int, n_z: int) -> np.ndarray:
    moving_idx = np.asarray(moving_idx, dtype=np.int64)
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
    z = torch.cat(
        [
            torch.randn((len(moving_idx), 3), generator=generator, dtype=torch.float64)
            * torch.as_tensor(operator.sigma_z, dtype=torch.float64)
            for _ in range(n_z)
        ],
        dim=0,
    )
    y = z.clone()
    operator.net.eval()
    with torch.no_grad():
        for step in range(8):
            extra = operator._extra_for_state(
                y, step / 8.0, expanded_idx, int(repeated.x_rel.shape[0]), repeated.x_rel.device
            )
            raw = operator.net(repeated, extra)
            velocity = raw[expanded_idx] * torch.as_tensor(operator.sigma_z, dtype=raw.dtype)
            y = y + velocity.to(torch.float64) / 8.0
    return y.detach().cpu().numpy().reshape(n_z, len(moving_idx), 3)


def _probe_samples(
    operator: MigrationOperator,
    state: FrameState,
    group: str,
    cells: np.ndarray,
    n_z: int,
    seed: int,
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_features = encode_frame(state, group, SYN_ENVELOPE_AXES)
    base = _sample_many_z(operator, base_features, cells, seed, n_z)
    derivatives: list[np.ndarray] = []
    for direction in range(3):
        plus_by_cell: list[np.ndarray] = []
        minus_by_cell: list[np.ndarray] = []
        for cell in cells:
            plus = state.pos.copy()
            minus = state.pos.copy()
            plus[int(cell), direction] += step
            minus[int(cell), direction] -= step
            plus_features = encode_frame(state, group, SYN_ENVELOPE_AXES, pos=plus)
            minus_features = encode_frame(state, group, SYN_ENVELOPE_AXES, pos=minus)
            one_cell = np.asarray([int(cell)], dtype=np.int64)
            plus_by_cell.append(_sample_many_z(operator, plus_features, one_cell, seed, n_z)[:, 0, :])
            minus_by_cell.append(_sample_many_z(operator, minus_features, one_cell, seed, n_z)[:, 0, :])
        derivatives.append(np.mean((np.stack(plus_by_cell) - np.stack(minus_by_cell)) / (2.0 * step), axis=(0, 1)))
    response = np.asarray(derivatives, dtype=np.float64)
    return np.diag(response), base


def add_slope_ratios(result: dict[str, Any]) -> dict[str, Any]:
    measured = np.asarray(result["response_slope"]["measured"], dtype=np.float64)
    if measured.ndim == 2:
        measured = np.diag(measured)
    formula = np.asarray(result["response_slope"]["formula"], dtype=np.float64)
    result["slope_ratio_to_beta"] = (measured / OU_BETA).tolist()
    result["slope_ratio_to_formula"] = (measured / formula).tolist()
    return result


def _combo_task(args: tuple[Any, ...]) -> dict[str, Any]:
    if len(args) == 7:
        group, target, sigma, r2, scale, sigma_v, keys = args
        anchor = "estimated"
        values = _experiment_values()
        commit = get_git_info(Path.cwd()).get("commit")
    else:
        group, target, sigma, r2, scale, sigma_v, keys, anchor, values, commit = args
    torch.set_num_threads(1)
    mu0, velocity = make_canonical(keys, r2, scale, sigma_v, values["canon_seed"])
    if anchor == "known":
        if not np.all(mu0 == 0.0) or not np.all(velocity == 0.0):
            raise AssertionError("known anchor must produce zero canonical position and velocity")
    train, deviations = make_ou_training_set(
        group,
        keys,
        mu0,
        velocity,
        values["beta"],
        values["noise_std"],
        values["train_embryos"],
        values["train_frames"],
        values["train_seed"],
    )
    operator = MigrationOperator(group, hidden=values["hidden"])
    started = time.perf_counter()
    loss_curve = operator.fit(train, sigma, values["epochs"], seed=values["fit_seed"], target_mode=target)
    train_seconds = time.perf_counter() - started
    roll_train, _ = make_ou_training_set(
        group,
        keys,
        mu0,
        velocity,
        values["beta"],
        values["noise_std"],
        values["roll_embryos"],
        2,
        values["roll_seed"],
    )
    cells = np.random.default_rng(values["roll_seed"]).choice(len(keys), size=200, replace=True)
    slopes, base = _probe_samples(operator, roll_train.frames[0], group, cells, 64, values["roll_seed"], 1.0)
    s_true = deviations.reshape((-1, len(keys), 3)).std(axis=(0, 1), ddof=0)
    sigma = float(sigma)
    if target == "noisy_current":
        slope_formula = (values["beta"] * s_true**2 - sigma**2) / (s_true**2 + sigma**2)
    else:
        slope_formula = values["beta"] * s_true**2 / (s_true**2 + sigma**2)
    roll_deviations: list[np.ndarray] = []
    by_step: dict[str, list[float]] = {}
    for embryo_no in range(values["roll_embryos"]):
        state0 = roll_train.frames[embryo_no * 2]
        position = state0.pos.copy()
        generator = torch.Generator().manual_seed(values["roll_seed"] + embryo_no)
        for step_no in range(values["roll_steps"]):
            state = FrameState(state0.embryo, step_no, step_no * DT_MIN, state0.attrs, position)
            displacement = operator.sample(encode_frame(state, group, values["envelope_axes"]), np.arange(len(keys)), generator)
            position = position + displacement
            position -= position.mean(axis=0, keepdims=True)
            mu = canonical_at(mu0, velocity, step_no + 1)
            mu -= mu.mean(axis=0, keepdims=True)
            deviation = position - mu
            roll_deviations.append(deviation)
            if (step_no + 1) % 10 == 0:
                by_step[str(step_no + 1)] = [float(x) for x in deviation.std(axis=0, ddof=0)]
    roll_array = np.asarray(roll_deviations, dtype=np.float64).reshape((-1, len(keys), 3))
    roll_start = 100 if values["roll_steps"] >= 100 else max(0, values["roll_steps"] // 2)
    selected_roll = roll_array[(np.tile(np.arange(values["roll_steps"]), values["roll_embryos"]) >= roll_start)]
    s_roll = selected_roll.std(axis=(0, 1), ddof=0)
    ratios = s_roll / s_true
    result = {
        "group": group,
        "target": target,
        "sigma_aug_mig_um": sigma,
        "commit": commit,
        "anchor": anchor,
        "params": _combo_params(group, target, sigma, r2, scale, sigma_v, anchor, values),
        "s_true": s_true.tolist(),
        "response_slope": {"measured": slopes.tolist(), "formula": slope_formula.tolist()},
        "single_step_std_ratio": (base.std(axis=(0, 1), ddof=0) / train.sigma_z).tolist(),
        "s_roll": s_roll.tolist(),
        "ratios": ratios.tolist(),
        "score": float(np.mean(np.abs(np.log(ratios)))),
        "roll_std_by_step": by_step,
        "loss_curve": [float(x) for x in loss_curve],
        "train_seconds": float(train_seconds),
    }
    add_slope_ratios(result)
    finite_values = np.concatenate(
        [
            np.asarray(result["slope_ratio_to_beta"], dtype=np.float64),
            np.asarray(result["slope_ratio_to_formula"], dtype=np.float64),
            np.asarray(result["ratios"], dtype=np.float64),
            np.asarray(result["response_slope"]["measured"], dtype=np.float64).ravel(),
        ]
    )
    if not np.all(np.isfinite(finite_values)):
        raise FloatingPointError(f"non-finite combo result for {group} {target} sigma={sigma}")
    return result


def run_precheck(
    config: str | None,
    output_dir: Path,
    max_workers: int = 4,
    anchor: str = "estimated",
    combos: list[tuple[str, str, float]] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {sorted(ANCHORS)!r}, got {anchor!r}")
    values = _experiment_values(overrides)
    if anchor == "estimated":
        data = load_harness_data(config)
        canonical = estimate_canonical_structure(data)
        r2 = np.asarray(canonical["r2_axis"], dtype=np.float64)
        scale = np.asarray(canonical["scale_axis"], dtype=np.float64)
        sigma_v = np.asarray(canonical["sigma_v_axis"], dtype=np.float64)
    else:
        r2 = np.ones(3, dtype=np.float64)
        scale = np.zeros(3, dtype=np.float64)
        sigma_v = np.zeros(3, dtype=np.float64)
    output_dir.mkdir(parents=True, exist_ok=True)
    if anchor == "estimated":
        (output_dir / "canonical_structure.json").write_text(json.dumps(canonical, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    keys = synthetic_keys(values["n_letters"])
    if combos is None:
        combos = [
            (group, target, sigma)
            for group in ("B2", "C2")
            for target, sigma in (("clean", 0.5), ("noisy_current", 0.15), ("noisy_current", 0.25), ("noisy_current", 0.5))
        ]
    git_info = get_git_info(Path.cwd())
    commit = git_info.get("commit")
    tasks = []
    for group, target, sigma in combos:
        tasks.append((group, target, sigma, r2, scale, sigma_v, keys, anchor, values, commit))
    results: dict[tuple[str, str, float], dict[str, Any]] = {}
    if int(max_workers) == 1:
        completed = ((_combo_task(task), task) for task in tasks)
        for result, _ in completed:
            key = (result["group"], result["target"], float(result["sigma_aug_mig_um"]))
            results[key] = result
            label = f"{result['group']}_{result['target']}_{result['sigma_aug_mig_um']}".replace(".", "p")
            (output_dir / f"combo_{label}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        with ProcessPoolExecutor(max_workers=int(max_workers)) as executor:
            futures = {executor.submit(_combo_task, task): task for task in tasks}
            for future in as_completed(futures):
                result = future.result()
                key = (result["group"], result["target"], float(result["sigma_aug_mig_um"]))
                results[key] = result
                label = f"{result['group']}_{result['target']}_{result['sigma_aug_mig_um']}".replace(".", "p")
                (output_dir / f"combo_{label}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    selections = {}
    for group in ("B2", "C2"):
        group_results = [value for key, value in results.items() if key[0] == group]
        if any(value["target"] == "clean" for value in group_results) and any(value["target"] == "noisy_current" for value in group_results):
            selections[group] = select_sigma_aug(group_results)
    constants = {
        "n_letters": values["n_letters"], "train_embryos": values["train_embryos"], "train_frames": values["train_frames"],
        "roll_embryos": values["roll_embryos"], "roll_steps": values["roll_steps"], "canon_seed": values["canon_seed"],
        "train_seed": values["train_seed"], "roll_seed": values["roll_seed"], "fit_seed": values["fit_seed"],
        "hidden": values["hidden"], "epochs": values["epochs"], "beta": _json_value(values["beta"]),
        "noise_std": _json_value(values["noise_std"]), "envelope_axes": _json_value(values["envelope_axes"]),
        "anchor": anchor,
    }
    payload = {
        "constants": constants,
        "selections": selections,
        "commit": commit,
    }
    (output_dir / "ou_sigma_aug.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_manifest(
        output_dir,
        "run_m2_ou_sigma_aug",
        Path.cwd(),
        params={"anchor": anchor, **constants},
        input_hashes={},
        output_hashes={},
        git_info=git_info,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--anchor", choices=sorted(ANCHORS), default="estimated")
    args = parser.parse_args()
    cfg = load_config(args.config)
    output_dir = args.output_dir or create_run_dir(cfg.runs_dir, "run_m2_ou_sigma_aug")
    run_precheck(args.config, output_dir, args.max_workers, anchor=args.anchor)
    print(output_dir)


if __name__ == "__main__":
    main()
