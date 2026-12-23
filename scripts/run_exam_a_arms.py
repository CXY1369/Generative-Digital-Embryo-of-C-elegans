#!/usr/bin/env python3
"""Run or independently re-summarize the CShaper Exam A arm discrimination trial."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms import GAP, GRID, THRESHOLD
from embryo4d.mainline.exam_a_arms_summary import path_summary, summarize_scores
from embryo4d.mainline.exam_a_arms_trial import EVIDENCE, load_study, run_embryo
from embryo4d.mainline.exam_a_collection import save

STUDY = None
LARGE = {"mapped_edges", "geometry_units", "lookup_support"}


def init_worker(repo, source):
    global STUDY
    STUDY = load_study(repo, source)


def collect_fold(repo, embryo, r1):
    return run_embryo(STUDY, repo, embryo, r1)


def write_json(path, payload):
    with path.open("x") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def summarize(input_dir, output):
    scores = pd.read_csv(input_dir / "window_scores.csv")
    folds = pd.read_csv(input_dir / "folds.csv")
    paths = pd.read_csv(input_dir / "paths.csv")
    cohort = int(folds.r1_scheduled.sum())
    scores, differences, references, pairs = summarize_scores(scores, cohort)
    for name, rows in (("scores", scores), ("paired", differences), ("pair_references", references),
                       ("paired_windows", pairs), ("path_summary", path_summary(paths))):
        save(output, f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--repeat", help="fresh run subdirectory")
    parser.add_argument("--summarize", type=Path, help="recompute from a completed trial in a fresh output")
    parser.add_argument("--opening-proof", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = repo / "runs" / "mainline_dev" / "exam_a_arms"
    if args.repeat:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.repeat):
            parser.error("repeat must be a fresh name using letters, digits, underscores or hyphens")
        output /= args.repeat
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error("output path must not traverse symbolic links")
    if args.summarize:
        output.mkdir(parents=True, exist_ok=False)
        summarize(args.summarize, output)
        return

    cfg = load_config()
    if (cfg.repo_root != repo or cfg.embryos != EMBRYOS or cfg.seg_voxel_um != GRID
            or cfg.dt_min_group1 != 1.39):
        parser.error("expected the repository root, CShaper Sample04–20, and the specified grid and clock")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", dict(
        started_utc=datetime.now(timezone.utc).isoformat(), workers=args.workers,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        status=subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True).splitlines(),
        opening_proof=json.loads(args.opening_proof.read_text()) if args.opening_proof else None,
        embryos=EMBRYOS, grid_um=GRID, gap_um=GAP, threshold_um2=THRESHOLD, observation_evidence=EVIDENCE,
        power_weight_fit_um=1., window_min=10, strict_start_roster=True,
        body_axes="four SegCell founder centroids at the common stage start",
    ))
    started = perf_counter()
    groups = []
    # Use Sample04–09 to estimate the total conservatively in serial R1 CPU seconds.
    pilot = EMBRYOS[:6]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(repo, cfg.dataset_g_dir)) as pool:
        jobs = [pool.submit(collect_fold, repo, embryo, True) for embryo in pilot]
        groups.extend(job.result() for job in jobs)
        pilot_seconds = perf_counter() - started
        estimated = max(row["folds"][0]["r1_seconds"] for row in groups) * len(EMBRYOS)
        full_r1 = estimated <= 7200
        print(f"pilot {pilot_seconds:.1f}s wall, conservative R1 estimate {estimated:.1f}s serial; "
              f"R1 for {len(EMBRYOS) if full_r1 else len(pilot)} embryos", flush=True)
        jobs = [pool.submit(collect_fold, repo, embryo, full_r1) for embryo in EMBRYOS[len(pilot):]]
        groups.extend(job.result() for job in jobs)
    evidence_seconds = perf_counter() - started
    for name in groups[0]:
        rows = [row for group in groups for row in group[name]]
        save(output, f"{name}.csv" + (".gz" if name in LARGE else ""), rows)
    summarize(output, output)
    write_json(output / "timing.json", dict(
        pilot_wall_seconds=pilot_seconds, estimated_r1_serial_seconds=estimated,
        full_r1=full_r1, evidence_wall_seconds=evidence_seconds, total_wall_seconds=perf_counter()-started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
    ))
    print(output, flush=True)


if __name__ == "__main__":
    main()
