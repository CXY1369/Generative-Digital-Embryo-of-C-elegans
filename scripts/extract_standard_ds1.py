#!/usr/bin/env python3
"""T7 entry script: extract Standard Dataset 1 nucleus coordinates from a local `.mat` file
and generate the 46-embryo imaging parameter table from Supplementary Data 1.

HDF5 paths read (nuclei only; membrane voxels at /Dataset[0, 1] are NEVER dereferenced):
- WorkSpace_CellName.mat: /CellName -> (1, 9) refs -> 2D lineage cell-name grids
- WorkSpace_Dataset_NN.mat: /Dataset[0, 0] -> (46, 1) refs -> (1, 9) refs -> (3, 1) [dv, ap, lr]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embryo4d.config import load_config
from embryo4d.io.standard_ds1 import (
    extract_standard_ds1_frame,
    read_imaging_parameters,
    validate_sd1_frame_df,
)
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Standard Dataset 1 nucleus positions.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--mat", type=str, default=None, help="Path to WorkSpace_Dataset_NN.mat.")
    parser.add_argument("--frame-idx", type=int, default=1, help="1-based Standard Dataset 1 frame index (1..54).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mat_path = Path(args.mat).resolve() if args.mat else cfg.standard_ds1_frame1_mat
    out_dir = cfg.derived_dir / "standard_ds1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Imaging parameters table (46 embryos, groups 1/2/3 = 17/11/18)
    imaging_df = read_imaging_parameters(cfg.supplementary_data_1_xlsx)
    imaging_csv = out_dir / "imaging_params.csv"
    imaging_df.to_csv(imaging_csv, index=False)

    group_counts = imaging_df["imaging_group"].value_counts().sort_index().to_dict()
    assert group_counts == {1: 17, 2: 11, 3: 18}, f"Unexpected imaging group counts: {group_counts}"
    imaging_group_map = dict(zip(imaging_df["embryo"], imaging_df["imaging_group"]))

    # 2. Extract nucleus positions from .mat (nuclei only)
    frame_df = extract_standard_ds1_frame(
        dataset_mat_path=mat_path,
        cellname_mat_path=cfg.standard_ds1_cellname_mat,
        frame_idx=args.frame_idx,
        imaging_group_map=imaging_group_map,
    )
    summary = validate_sd1_frame_df(frame_df, frame_idx=args.frame_idx)

    frame_csv = out_dir / f"frame_{args.frame_idx:02d}.csv"
    frame_df.to_csv(frame_csv, index=False)

    run_dir = create_run_dir(cfg.runs_dir, "extract_standard_ds1")
    summary_json = run_dir / f"frame_{args.frame_idx:02d}_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    in_hashes = hash_paths(
        [mat_path, cfg.standard_ds1_cellname_mat, cfg.supplementary_data_1_xlsx]
    )
    out_hashes = hash_paths([frame_csv, imaging_csv, summary_json])
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="extract_standard_ds1",
        repo_root=cfg.repo_root,
        params={"frame_idx": args.frame_idx, "mat_path": str(mat_path)},
        input_hashes=in_hashes,
        output_hashes=out_hashes,
        extra={"validation": summary},
    )

    print(f"Wrote {frame_csv} ({summary['n_rows']} rows, {summary['n_embryos']} embryos)")
    print(f"Wrote {imaging_csv} (group counts: {summary['imaging_group_counts']})")
    for cell, st in summary["cell_stats"].items():
        print(
            f"  {cell:4s} (n={st['n']}): "
            f"ap={st['ap_mean']:+7.3f} ± {st['ap_std']:.3f}, "
            f"lr={st['lr_mean']:+7.3f} ± {st['lr_std']:.3f}, "
            f"dv={st['dv_mean']:+7.3f} ± {st['dv_std']:.3f}"
        )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
