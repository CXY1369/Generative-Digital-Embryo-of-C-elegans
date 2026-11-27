#!/usr/bin/env python3
"""Fit and evaluate the M2 level-1 single-step division operators."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from embryo4d.config import load_config
from embryo4d.eval.constants import make_sample_seeds
from embryo4d.eval.harness_m2 import (
    build_inner_split,
    build_unit_train_tables,
    dump_json,
    load_harness_data,
)
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest
from embryo4d.models.division import DivisionOperator
from embryo4d.models.features import GROUPS, build_frames_and_samples, build_training_set, encode_frame


SIGMA_AUG_UM = 0.5
EVAL_SAMPLES = 32


def _rms(first: np.ndarray, second: np.ndarray, true_first: np.ndarray, true_second: np.ndarray) -> float:
    return float(np.sqrt((np.sum((first - true_first) ** 2) + np.sum((second - true_second) ** 2)) / 2.0))


def _evaluate_group(
    operator: DivisionOperator,
    group: str,
    train,
    frames_v,
    division_v,
    sample_seeds: list[int],
) -> tuple[dict[str, float | int | list[float]], float]:
    start = time.perf_counter()
    rms_values: list[float] = []
    midpoint_values: list[float] = []
    spacing_values: list[float] = []
    frame_ids = sorted(set(int(x) for x in division_v.frame_idx.tolist()))
    division_by_frame = {
        frame_idx: np.flatnonzero(division_v.frame_idx == frame_idx).astype(np.int64)
        for frame_idx in frame_ids
    }
    for seed in sample_seeds:
        generator = torch.Generator().manual_seed(int(seed))
        for frame_idx in frame_ids:
            state = frames_v[int(frame_idx)]
            sample_rows = division_by_frame[frame_idx]
            mother_idx = division_v.mother_idx[sample_rows]
            features = encode_frame(state, group, train.envelope_axes, pos=state.pos)
            first, second = operator.sample(features, mother_idx, state.pos[mother_idx], generator)
            for local, sample_idx in enumerate(sample_rows):
                true_first = division_v.d_first[sample_idx]
                true_second = division_v.d_second[sample_idx]
                score = _rms(first[local], second[local], true_first, true_second)
                if GROUPS[group].symmetric:
                    score = min(_rms(first[local], second[local], true_second, true_first), score)
                rms_values.append(score)
                midpoint_values.append(float(np.linalg.norm(0.5 * (first[local] + second[local]) - 0.5 * (true_first + true_second))))
                spacing_values.append(float(abs(np.linalg.norm(second[local] - first[local]) - np.linalg.norm(true_second - true_first))))
    elapsed = time.perf_counter() - start
    return {
        "n_train_divisions": int(len(train.division.frame_idx)),
        "n_eval_divisions": int(len(division_v.frame_idx)),
        "rms_median_um": float(np.median(rms_values)),
        "rms_mean_um": float(np.mean(rms_values)),
        "midpoint_err_median_um": float(np.median(midpoint_values)),
        "spacing_err_median_um": float(np.median(spacing_values)),
        "sample_seconds": float(elapsed),
        "n_eval_pairs": int(len(rms_values)),
    }, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M2 single-step division checks.")
    parser.add_argument("--groups", default="A,B1,B2,C1,C2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or any(g not in GROUPS for g in groups):
        raise ValueError(f"invalid groups: {groups!r}")
    torch.set_num_threads(int(args.threads))

    cfg = load_config(args.config)
    data = load_harness_data(args.config)
    t0, i0, v0 = build_inner_split(0, data.embryos)
    if set(data.embryos) - set(t0) != {"Sample04"} or "Sample04" in i0 + v0:
        raise RuntimeError("Sample04 must be the outer test embryo and absent from I_0/V_0")

    train_b2, train_b1 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, i0, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    eval_b2, eval_b1 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train_tables = {"B1": train_b1, "B2": train_b2}
    eval_tables = {"B1": eval_b1, "B2": eval_b2}
    train_envelopes = {e: data.envelopes_by_embryo[e] for e in i0}

    run_dir = create_run_dir(cfg.runs_dir, "run_m2_division_check")
    output_path = run_dir / "division_check.json"
    payload = {
        "outer_test_embryo": "Sample04",
        "train_embryos": i0,
        "eval_embryos": v0,
        "sigma_aug_um": SIGMA_AUG_UM,
        "epochs": int(args.epochs),
        "threads": int(args.threads),
        "groups": groups,
        "results": {},
    }
    dump_json(payload, output_path)

    for group in groups:
        mode = GROUPS[group].mode
        train = build_training_set(train_tables[mode], train_envelopes)
        frames_v, _, division_v = build_frames_and_samples(eval_tables[mode])
        seed = 20261130 + 10000 * GROUPS[group].generator_idx + 1
        operator = DivisionOperator(group)
        train_start = time.perf_counter()
        loss_curve = operator.fit(train, SIGMA_AUG_UM, args.epochs, seed)
        train_seconds = time.perf_counter() - train_start
        sample_seeds = make_sample_seeds(data.seeds["sampling_base"], 0, GROUPS[group].generator_idx, EVAL_SAMPLES)
        metrics, _ = _evaluate_group(operator, group, train, frames_v, division_v, sample_seeds)
        metrics.update({
            "train_seconds": float(train_seconds),
            "epoch_seconds": [float(x) for x in operator.epoch_seconds],
            "loss_curve": [float(x) for x in loss_curve],
            "seed": int(seed),
        })
        payload["results"][group] = metrics
        dump_json(payload, output_path)

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m2_division_check",
        repo_root=cfg.repo_root,
        params={
            "train_embryos": i0,
            "eval_embryos": v0,
            "groups": groups,
            "epochs": int(args.epochs),
            "sigma_aug_um": SIGMA_AUG_UM,
            "threads": int(args.threads),
            "torch_version": torch.__version__,
        },
        input_hashes=hash_paths(data.input_paths, repo_root=cfg.repo_root),
        output_hashes=hash_paths([output_path], repo_root=cfg.repo_root),
        git_info=get_git_info(cfg.repo_root),
    )
    print(run_dir)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
