#!/usr/bin/env python3
"""Run the preregistered two-representation fairness check and export paired evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from multiprocessing import active_children
from pathlib import Path
from time import monotonic

import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline import exam_a_arms as arms, fair_check as fair, template_check as previous
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_trial import load_study
from embryo4d.mainline.exam_a_collection import DT

OUTPUT = Path("runs/mainline_dev/fair_check")
REPORT = Path("docs/reviews/2026-12-20-fair-check-report-GPT-Sol.md")
PRIOR = Path("runs/mainline_dev/template_check")
MAX_BYTES = 50_000_000
MAX_SECONDS = 3 * 60 * 60
CONTEXT = ()


def initialize(*context):
    global CONTEXT
    CONTEXT = context


def fold(embryo, mode, scope, common):
    training, observations, distances = CONTEXT
    return fair.score_fold(training, observations, embryo, mode, scope, common, distances)


def run_jobs(function, jobs, workers, deadline, *, context=()):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("the wall-clock budget has expired")
    results = {}
    pool = ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=context)
    try:
        futures = {pool.submit(function, *args): e for e, args in jobs.items()}
        for future in as_completed(futures, timeout=remaining):
            e = futures[future]
            results[e] = future.result()
            print(f"{function.__name__} {e} ({len(results)}/{len(jobs)})", flush=True)
    except BaseException:
        for process in active_children():
            process.terminate()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    return {e: results[e] for e in jobs}


def store(output, name, rows):
    table = pd.DataFrame(rows)
    buffer = BytesIO()
    table.to_csv(buffer, index=False, compression="gzip" if name.endswith(".gz") else None)
    payload = buffer.getbuffer()
    existing = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    if existing + len(payload) > MAX_BYTES:
        raise ValueError(f"{name} would exceed the 50 MB output budget")
    with (output / name).open("xb") as dest:
        dest.write(payload)
    return table


def score_phase(output, phase, mode, scope, workers, deadline, training, observations, common,
                scales, distances=None):
    print(f"Starting {phase}", flush=True)
    started = monotonic()
    results = run_jobs(fold, {e: (e, mode, scope, common[e]) for e in EMBRYOS},
                       workers, deadline, context=(training, observations, distances))
    exports = (("window_errors", 0), ("donor_errors", 1), ("donor_inputs", 2), ("window_inputs", 3))
    scores, donors, _, _ = [store(output, f"{phase}_{name}.csv.gz",
                                  [r for batch in results.values() for r in batch[index]])
                            for name, index in exports]
    if scope != "gap":
        comparisons = fair.COMPARISONS if scope == "common" else fair.COVERAGE_COMPARISONS
        summary, pairs = fair.summarize(scores, scales, comparisons)
        store(output, f"{phase}_paired.csv", summary)
        store(output, f"{phase}_paired_windows.csv.gz", pairs)
        store(output, f"{phase}_embryo_errors.csv.gz", previous.embryo_errors(scores))
    if phase == "a_common":
        store(output, "folds.csv", [r[4] for r in results.values()])
    return scores, donors, monotonic() - started


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    config = load_config()
    if (config.repo_root, config.embryos, config.seg_voxel_um, config.dt_min_group1) != (
            repo, EMBRYOS, arms.GRID, DT):
        parser.error("expected the CShaper Sample04–20 development clock and grid")
    output = repo / OUTPUT
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error("output may not traverse a symbolic link")
    registered = (repo / REPORT).read_bytes()
    if "## 开跑前登记".encode() not in registered:
        parser.error("write the preregistration before running")
    output.mkdir(parents=True, exist_ok=True)
    coverage = pd.read_csv(repo / PRIOR / "common_coverage.csv")
    ok = coverage.loc[coverage.status.eq("ok")]
    if len(coverage) != 115 or len(ok) != 51 or coverage.duplicated(["embryo", "window"]).any():
        parser.error("prior window support changed")
    common = {e: {int(r.window): set(r.common_roots.split(";"))
                  for r in ok.loc[ok.embryo.eq(e)].itertuples()} for e in EMBRYOS}
    scales = pd.read_csv(repo / PRIOR / "scales.csv")
    store(output, "scales.csv", scales.loc[scales.representation.isin(previous.PRIMARY)])
    store(output, "run_plan.csv", [dict(start_utc=datetime.now(timezone.utc).isoformat(),
          preregistration_bytes=len(registered), preregistration_sha256=sha256(registered).hexdigest(),
          workers=args.workers, primary_weight=.5, primary_metric=fair.PRIMARY_METRIC,
          primary_rep="d050", max_seconds=MAX_SECONDS, embryos=";".join(EMBRYOS))])
    deadline = started + MAX_SECONDS
    timing = []
    phase = "observation"
    try:
        study = load_study(repo, config.dataset_g_dir)
        observations = run_jobs(fair.observe, {
            e: (repo, study.source, study.symbols, e, study.clocks[e]) for e in EMBRYOS
        }, args.workers, deadline)
        store(output, "segcell_inputs.csv.gz", [r for o in observations.values() for r in o.raw_hashes])
        store(output, "observation_timing.csv", [dict(embryo=e, seconds=o.seconds)
                                               for e, o in observations.items()])
        training = fair.training_representations(study, observations)
        timing.append(dict(phase=phase, seconds=monotonic() - started, status="complete"))

        phase = "a_common"
        original, donors, elapsed = score_phase(output, phase, "A", "common", args.workers,
            deadline, training, observations, common, scales)
        timing.append(dict(phase=phase, seconds=elapsed, status="complete"))

        phase = "a_individual"
        store(output, "coverage.csv", fair.coverage_rows(observations, coverage))
        _, _, elapsed = score_phase(output, phase, "A", "individual", args.workers,
            deadline, training, observations, common, scales)
        timing.append(dict(phase=phase, seconds=elapsed, status="complete"))

        phase = "gap"
        gap_start = monotonic()
        calibrated = run_jobs(fair.gap_observe, {e: (study.symbols, o) for e, o in observations.items()},
                              args.workers, deadline)
        store(output, "gap_histograms.csv.gz", [r for _, histogram, _ in calibrated.values() for r in histogram])
        store(output, "gap_calibration.csv", [c for _, _, c in calibrated.values()])
        distances = {e: c["d_um"] for e, (_, _, c) in calibrated.items()}
        aligned, aligned_donors, _ = score_phase(output, phase, "A", "gap", args.workers, deadline,
            training, {e: o for e, (o, _, _) in calibrated.items()}, common, scales, distances)
        matched, donor_union = fair.match_gap(original, donors, aligned, aligned_donors)
        summary, pairs = fair.summarize(matched, scales, (("hold", "mismatch"),))
        store(output, "gap_matched_window_errors.csv.gz", matched)
        store(output, "gap_matched_donor_errors.csv.gz", donor_union)
        store(output, "gap_matched_paired.csv", summary)
        store(output, "gap_matched_paired_windows.csv.gz", pairs)
        timing.append(dict(phase=phase, seconds=monotonic() - gap_start, status="complete"))

        phase = "b_common"
        _, _, elapsed = score_phase(output, phase, "B", "common", args.workers, deadline,
            training, observations, common, scales)
        timing.append(dict(phase=phase, seconds=elapsed, status="complete"))
    except TimeoutError:
        print(f"Wall-clock cutoff during {phase}", flush=True)
        timing.append(dict(phase=phase, seconds=None, status="cutoff"))
    finally:
        elapsed = monotonic() - started
        store(output, "timing.csv", [*timing, dict(phase="total", seconds=elapsed,
              status="complete" if len(timing) == 5 and timing[-1]["status"] == "complete" else "incomplete")])
    print(f"Fair check ended after {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
