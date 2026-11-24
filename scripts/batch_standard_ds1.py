#!/usr/bin/env python3
"""T7 batch script: sequentially download -> hash -> extract -> validate -> delete
Standard Dataset 1 `.mat` files (frames 2..54), with resume support and SHA256 ledger.

NOTE (M0 spec v1.0 Section 5 T7 & Section 6 #4):
Do NOT run against the 53 remote Google Drive files until frame 1 verification has been
reviewed by Claude. Supports custom URL templates or a manifest mapping frame -> URL.
Uses Python standard library `urllib.request` so no extra dependencies are introduced.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from embryo4d.config import load_config
from embryo4d.io.standard_ds1 import (
    read_imaging_parameters,
    run_sd1_batch_pipeline,
)
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest


def make_http_downloader(url_map: dict[int, str], timeout_sec: float = 300.0):
    """Build a streaming HTTP downloader for `{frame_idx: direct_url}`."""

    def _download(frame_idx: int, dest_path: Path) -> Path:
        if frame_idx not in url_map:
            raise KeyError(f"No download URL configured for frame {frame_idx}")
        url = url_map[frame_idx]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        tmp_path.replace(dest_path)
        return dest_path

    return _download


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch download, extract, validate, and delete Standard Dataset 1 .mat files."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--url-map-json",
        type=str,
        required=True,
        help="JSON file mapping frame index (string int, e.g. '2'..'54') to download URL.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=list(range(2, 55)),
        help="Frame indices to process (default: 2..54).",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-backoff-sec", type=float, default=5.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_map = json.loads(Path(args.url_map_json).read_text(encoding="utf-8"))
    url_map = {int(k): str(v) for k, v in raw_map.items()}

    imaging_df = read_imaging_parameters(cfg.supplementary_data_1_xlsx)
    imaging_group_map = dict(zip(imaging_df["embryo"], imaging_df["imaging_group"]))

    out_dir = cfg.derived_dir / "standard_ds1"
    run_dir = create_run_dir(cfg.runs_dir, "batch_standard_ds1")
    staging_dir = run_dir / "staging"
    ledger_path = out_dir / "batch_sha256_ledger.json"

    records = run_sd1_batch_pipeline(
        frame_indices=args.frames,
        output_dir=out_dir,
        cellname_mat_path=cfg.standard_ds1_cellname_mat,
        imaging_group_map=imaging_group_map,
        download_fn=make_http_downloader(url_map),
        staging_dir=staging_dir,
        ledger_path=ledger_path,
        max_retries=args.max_retries,
        retry_backoff_sec=args.retry_backoff_sec,
        delete_mat_after_extract=True,
    )

    in_hashes = hash_paths(
        [cfg.standard_ds1_cellname_mat, cfg.supplementary_data_1_xlsx, Path(args.url_map_json)]
    )
    out_hashes = hash_paths([Path(r.csv_path) for r in records] + [ledger_path])
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="batch_standard_ds1",
        repo_root=cfg.repo_root,
        params={"frames": args.frames, "max_retries": args.max_retries},
        input_hashes=in_hashes,
        output_hashes=out_hashes,
        extra={"records": [r.__dict__ for r in records]},
    )
    print(f"Processed {len(records)} frames. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
