#!/usr/bin/env python3
"""Compute the R-only, M-corrected coverage gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embryo4d.config import load_config
from embryo4d.eval.harness_m2 import evaluate, load_harness_data, m1_baseline_specs
from embryo4d.manifest import create_run_dir, get_git_info


M_COV_OFFSET = 0.054
EXPECTED_R_M = 13


def compute_threshold(evaluated: dict[str, Any]) -> dict[str, Any]:
    values: list[dict[str, Any]] = []
    for unit in evaluated["units"]:
        m = int(unit["m_by_gen"]["R"])
        if m != EXPECTED_R_M:
            raise RuntimeError(f"R M must be {EXPECTED_R_M}, got {m}")
        for embryo in unit["eval_embryos"]:
            row = next(row for row in evaluated["inner"]["rows"] if row["fold_id"] == unit["fold_id"] and row["embryo"] == embryo and row["generator"] == "R")
            values.append({"fold_id": int(unit["fold_id"]), "embryo": str(embryo), "coverage_90_macro": float(row["coverage_90_macro"])})
    if len(values) != 51:
        raise RuntimeError(f"expected 51 R fold/embryo values, got {len(values)}")
    raw_values = np.asarray([row["coverage_90_macro"] for row in values], dtype=np.float64)
    if not np.all(np.isfinite(raw_values)):
        raise RuntimeError("R coverage_90_macro contains a non-finite value")
    raw = float(np.percentile(raw_values, 5, method="linear"))
    if not 0.55 <= raw <= 0.75:
        raise RuntimeError(f"raw coverage gate is outside [0.55, 0.75]: {raw}")
    return {
        "values": values,
        "raw": raw,
        "offset": M_COV_OFFSET,
        "thr_cov90": raw + M_COV_OFFSET,
        "r_m": EXPECTED_R_M,
        "m2_m": 32,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(args.config)
    run_dir = args.run_dir or create_run_dir(cfg.runs_dir, "run_m2_cov90_threshold")
    output = args.output or run_dir / "cov90_threshold.json"
    data = load_harness_data(args.config)
    l0_spec = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    evaluated = evaluate([l0_spec], "inner", "centered", data, folds=list(range(17)), max_workers=1)
    payload = compute_threshold(evaluated)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
