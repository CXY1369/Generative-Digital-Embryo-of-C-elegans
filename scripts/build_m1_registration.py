#!/usr/bin/env python3
"""T3 & T6 registration builder: generate `configs/registration/m1_registration.yaml` from a clean
full 17-fold `run_m1_baselines` output after verifying all 5 T5 feasibility checks pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from embryo4d.config import load_config
from embryo4d.eval.constants import (
    DEFAULT_SEEDS,
    STAGES_MIN,
    build_registration_dict,
    select_eval_frames,
)
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, sha256_file, write_manifest


def _find_latest_baselines_json(runs_dir: Path) -> Path:
    base_dir = runs_dir / "run_m1_baselines"
    if not base_dir.is_dir():
        raise FileNotFoundError(f"No run_m1_baselines directory found under {runs_dir}")
    candidates = sorted(
        [p / "m1_baselines_and_power.json" for p in base_dir.iterdir() if (p / "m1_baselines_and_power.json").is_file()],
        key=lambda p: p.parent.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No m1_baselines_and_power.json found under {base_dir}")
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate configs/registration/m1_registration.yaml.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--baselines-json", type=str, default=None, help="Explicit m1_baselines_and_power.json path.")
    parser.add_argument(
        "--out-yaml",
        type=str,
        default="configs/registration/m1_registration.yaml",
        help="Output YAML path (relative to repo root if not absolute).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    baselines_json = Path(args.baselines_json).resolve() if args.baselines_json else _find_latest_baselines_json(cfg.runs_dir)
    data = json.loads(baselines_json.read_text(encoding="utf-8"))

    fc = data["eval_results"]["feasibility_checks"]
    if not fc["all_5_passed"] or fc["stop_for_author_decision"]:
        raise RuntimeError(
            "STOP (§5 #1): One or more T5 feasibility checks FAILED or P3 fallback triggered! "
            f"Do NOT finalize registration without author decision. Checks: {fc}"
        )

    derived = cfg.derived_dir
    traj_csv = derived / "trajectories.csv"
    traj_df = pd.read_csv(traj_csv)
    eval_frames_df = select_eval_frames(traj_df, stages=STAGES_MIN)

    input_files = [
        derived / "trajectories.csv",
        derived / "cells.csv",
        derived / "events.csv",
        derived / "seg_centroids.csv",
        derived / "lineage_reference.csv",
        derived / "sample04_fate_h.json",
        *(derived / "transforms" / f"{e}.json" for e in cfg.embryos),
        *(cfg.dataset_g_dir / e / f"{e}_Stat.csv" for e in cfg.embryos),
    ]

    reg_dict = build_registration_dict(
        repo_root=cfg.repo_root,
        embryos=cfg.embryos,
        eval_frames_df=eval_frames_df,
        rs_tables=data["rs_tables"],
        holdout_info=data["holdout_info"],
        input_file_paths=input_files,
        l1_sigmas_by_fold=data["eval_results"]["l1_sigmas_by_frame"],
        p4_calibration_by_fold=data["eval_results"]["p4_calibration_by_fold"],
        power_summary=data["power_results"],
        feasibility_checks=fc,
        seeds=DEFAULT_SEEDS,
    )
    # Record exact commit captured before writing YAML & full provenance (including v1.0.1 recheck if applicable)
    reg_dict["code_version"] = git_info
    if "source_baselines_json" in data:
        reg_dict["source_baselines_run"] = str(data["source_baselines_json"])
        reg_dict["feasibility_recheck_run"] = str(baselines_json.relative_to(cfg.repo_root))
    else:
        reg_dict["source_baselines_run"] = str(baselines_json.relative_to(cfg.repo_root))
    if "raw_loo_rmse_over_rs" in data["eval_results"]:
        reg_dict["stages"]["raw_loo_rmse_over_rs_centered"] = {
            int(k): float(v)
            for k, v in data["eval_results"]["raw_loo_rmse_over_rs"]["centered"]["stage_median"].items()
        }
        reg_dict["stages"]["raw_loo_rmse_over_rs_fixed"] = {
            int(k): float(v)
            for k, v in data["eval_results"]["raw_loo_rmse_over_rs"]["fixed"]["stage_median"].items()
        }

    out_yaml = Path(args.out_yaml)
    if not out_yaml.is_absolute():
        out_yaml = (cfg.repo_root / out_yaml).resolve()
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(
        yaml.safe_dump(reg_dict, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    yaml_hash = sha256_file(out_yaml)

    run_dir = create_run_dir(cfg.runs_dir, "build_m1_registration")
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="build_m1_registration",
        repo_root=cfg.repo_root,
        params={"baselines_json": str(baselines_json), "out_yaml": str(out_yaml)},
        input_hashes=hash_paths([baselines_json, *input_files]),
        output_hashes=hash_paths([out_yaml]),
        extra={"m1_registration_yaml_sha256": yaml_hash},
        git_info=git_info,
    )

    print(f"Wrote {out_yaml}")
    print(f"SHA256: {yaml_hash}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
