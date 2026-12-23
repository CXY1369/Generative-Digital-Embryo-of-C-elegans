#!/usr/bin/env python3
"""Run the Exam A v2 observational report on local CShaper Sample04–20."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

from embryo4d.config import load_config
from embryo4d.mainline import exam_a_collection as collection
from embryo4d.mainline.contact_study import EMBRYOS, REFERENCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--repeat", help="a fresh named subdirectory for a rerun")
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--collect-only", action="store_true")
    phases.add_argument("--summarize", action="store_true", help="read the completed evidence")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = repo / "runs" / "mainline_dev" / "exam_a_v2"
    if args.repeat:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.repeat):
            parser.error("use a fresh name with letters, digits, underscores or hyphens")
        output /= args.repeat
    if any(path.is_symlink() for path in (*output.parents, output)):
        parser.error("output path must not traverse symbolic links")
    if not args.summarize:
        config = load_config()
        if (config.repo_root != repo or config.embryos != EMBRYOS or config.seg_voxel_um != 0.25
                or config.dt_min_group1 != collection.DT):
            parser.error("expected the repository root, CShaper Sample04–20 and the specified clock")
        output.mkdir(parents=True, exist_ok=False)
        proof = dict(
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip(),
            status=subprocess.check_output(["git", "status", "--short"], text=True, cwd=repo).splitlines(),
            started_utc=datetime.now(timezone.utc).isoformat(), workers=args.workers,
            threshold_um2=REFERENCE[0], gap_um=REFERENCE[1], resolution_um=REFERENCE[2],
        )
        (output / "manifest.json").write_text(json.dumps(proof, indent=2) + "\n")
        started = perf_counter()
        collection.collect(repo, config.dataset_g_dir, output, workers=args.workers)
        (output / "collection_timing.json").write_text(json.dumps(dict(
            seconds=perf_counter()-started, finished_utc=datetime.now(timezone.utc).isoformat(),
        ), indent=2) + "\n")
    if not args.collect_only:
        from embryo4d.mainline.exam_a_summary import summarize

        summarize(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
