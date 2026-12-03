"""Frozen fold and random-stream definitions for fold-0 internal CV."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from embryo4d.eval.harness_m2 import HarnessData


CV_SEED = 20261202
CV_I0 = (
    "Sample05", "Sample06", "Sample07", "Sample09", "Sample10", "Sample11", "Sample12",
    "Sample13", "Sample14", "Sample15", "Sample16", "Sample17", "Sample19",
)
CV_HOLDOUT = {
    1: ("Sample06", "Sample12", "Sample15", "Sample19"),
    2: ("Sample07", "Sample11", "Sample16", "Sample17"),
    3: ("Sample05", "Sample09", "Sample10", "Sample13", "Sample14"),
}
STREAM = {"migration_train": 1, "division_train": 2, "sampling": 3, "diagnostics": 4, "bootstrap": 5}


def cv_seed(s: int, stream: str) -> int:
    return CV_SEED + 1000 * int(s) + STREAM[stream]


def cv_unit(s: int) -> dict:
    held_out = CV_HOLDOUT[s]
    return {
        "fold_id": 100 + s,
        "cv_fold": s,
        "train_embryos": sorted(set(CV_I0) - set(held_out)),
        "eval_embryos": sorted(held_out),
        "outer_test_embryo": "Sample04",
        "sampling_base": cv_seed(s, "sampling"),
    }


def cv_units() -> list[dict]:
    return [cv_unit(s) for s in sorted(CV_HOLDOUT)]


def validate_cv_units(units: Sequence[dict], data: HarnessData) -> None:
    if not 1 <= len(units) <= 3:
        raise ValueError("cv_inner requires one to three units")
    seen = set()
    for unit in units:
        s = unit.get("cv_fold")
        if type(s) is not int or s not in CV_HOLDOUT or unit != cv_unit(s):
            raise ValueError(f"unit does not match its registered CV fold: {unit!r}")
        if s in seen:
            raise ValueError(f"duplicate CV fold: {s}")
        seen.add(s)

    allowed = set(CV_I0)
    if sorted(data.embryos) != list(CV_I0):
        raise ValueError("cv_inner requires data.embryos to equal I_0")
    for name in ("traj_df", "cells_df", "events_df", "eval_frames_df"):
        table = getattr(data, name)
        unexpected = set(table["embryo"].astype(str)) - allowed
        if unexpected:
            raise ValueError(f"{name} contains embryos outside I_0: {sorted(unexpected)}")
    for name in ("stat_by_embryo", "envelopes_by_embryo"):
        unexpected = set(getattr(data, name)) - allowed
        if unexpected:
            raise ValueError(f"{name} contains embryos outside I_0: {sorted(unexpected)}")


def validate_cv_report(fold_records: Sequence[dict]) -> None:
    folds = [record.get("cv_fold") for record in fold_records]
    if len(folds) != 3 or set(folds) != {1, 2, 3}:
        raise ValueError("CV report must contain folds 1, 2, 3 exactly once")
    held_out = [embryo for record in fold_records for embryo in record["eval_embryos"]]
    if sorted(held_out) != list(CV_I0):
        raise ValueError("CV report must hold out each I_0 embryo exactly once")


def derived_permutation_check(all_embryos: Sequence[str]) -> None:
    from embryo4d.eval.harness_m2 import build_inner_split

    _, inner, _ = build_inner_split(0, list(all_embryos))
    if inner != list(CV_I0):
        raise ValueError("registered I_0 differs from formal fold 0")
    permutation = np.random.default_rng(CV_SEED).permutation(sorted(CV_I0)).tolist()
    a, b = permutation.index("Sample07"), permutation.index("Sample12")
    permutation[a], permutation[b] = permutation[b], permutation[a]
    groups = (permutation[:4], permutation[4:8], permutation[8:])
    if {s: tuple(sorted(group)) for s, group in enumerate(groups, 1)} != CV_HOLDOUT:
        raise ValueError("registered CV holdouts differ from the swapped permutation")
