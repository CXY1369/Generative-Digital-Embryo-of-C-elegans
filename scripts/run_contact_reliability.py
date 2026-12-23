#!/usr/bin/env python3
"""Run the CShaper Sample04–20 observed-contact development study."""

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from embryo4d.config import load_config
from embryo4d.mainline import contact_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--repeat", help="write a rerun to a new named subdirectory")
    parser.add_argument("--summarize", action="store_true", help="summarize already exported evidence")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = repo / "runs" / "mainline_dev" / "contact_reliability"
    if args.repeat:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.repeat) or args.repeat == "evidence":
            parser.error("choose a fresh rerun name")
        output /= args.repeat
    if any(path.is_symlink() for path in (*output.parents, output)):
        parser.error("output may not traverse symbolic links")

    started = perf_counter()
    if not args.summarize:
        cfg = load_config()
        if (cfg.repo_root != repo or cfg.seg_voxel_um != 0.25
                or cfg.embryos != contact_study.EMBRYOS):
            parser.error("run from the project root with the Sample04–20, 0.25 µm configuration")
        output.mkdir(parents=True, exist_ok=False)
        proof = dict(
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            git_status=subprocess.check_output(
                ["git", "status", "--short"], cwd=repo, text=True
            ).splitlines(), started_utc=datetime.now(timezone.utc).isoformat(),
            workers=args.workers, reference=dict(threshold_um2=2.0, gap_um=0.5, spacing_um=0.25),
        )
        (output / "manifest.json").write_text(json.dumps(proof, indent=2) + "\n")
        contact_study.collect(repo, cfg.dataset_g_dir, output, workers=args.workers)
        (output / "collection_timing.json").write_text(json.dumps(
            dict(seconds=perf_counter() - started, finished_utc=datetime.now(timezone.utc).isoformat()),
            indent=2,
        ) + "\n")
    if args.summarize:
        from embryo4d.mainline.contact_study_summary import summarize

        summarize(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
