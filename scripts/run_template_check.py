#!/usr/bin/env python3
"""Run the preregistered CShaper template comparisons and export paired evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline import exam_a_arms as arms, template_check as check
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_summary import cluster_summary
from embryo4d.mainline.exam_a_arms_trial import load_study
from embryo4d.mainline.exam_a_collection import DT, save

OUTPUT = Path("runs/mainline_dev/template_check")
REPORT = Path("docs/reviews/2026-12-20-template-check-report-GPT-Sol.md")
MAX_BYTES = 50_000_000
CONTEXT = ()


def init_workers(*context):
    global CONTEXT
    CONTEXT = context


def score_worker(embryo):
    training, observations = CONTEXT
    return check.assess_fold(training, observations[embryo])


def individual_worker(embryo, rep, windows, fit, donors):
    training, observations = CONTEXT
    return check.individual_fold(training, observations, embryo, windows, fit, rep, donors)


def collect(pool, function, jobs, label):
    by_embryo = {pool.submit(function, *args): embryo for embryo, args in jobs.items()}
    results = {}
    for future in as_completed(by_embryo):
        embryo = by_embryo[future]
        results[embryo] = future.result()
        print(f"{label} {embryo} ({len(results)}/{len(jobs)})", flush=True)
    return {embryo: results[embryo] for embryo in EMBRYOS}


def flat(results, index):
    return [r for group in results.values() for r in group[index]]


def store(output, name, table, *, columns=None):
    if sum(path.stat().st_size for path in output.iterdir() if path.is_file()) >= MAX_BYTES:
        raise RuntimeError("output size limit reached")
    save(output, name, table, columns=columns)
    if sum(path.stat().st_size for path in output.iterdir() if path.is_file()) > MAX_BYTES:
        raise RuntimeError("output exceeded 50 MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    started = perf_counter()
    repo = Path(__file__).resolve().parents[1]
    config = load_config()
    if (config.repo_root, config.embryos, config.seg_voxel_um, config.dt_min_group1) != (
            repo, EMBRYOS, arms.GRID, DT):
        parser.error("expected the repository and the CShaper Sample04–20 development clock and grid")
    output = repo / OUTPUT
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error("output may not traverse a symbolic link")
    preregistration = (repo / REPORT).read_bytes()
    if b"## " not in preregistration or "## 开跑前登记".encode() not in preregistration:
        parser.error("write the preregistration into the report before running")
    output.mkdir(parents=True, exist_ok=True)
    store(output, "run_plan.csv", [dict(start_utc=datetime.now(timezone.utc).isoformat(),
          preregistration_bytes=len(preregistration), preregistration_sha256=sha256(preregistration).hexdigest(),
          workers=args.workers, duration_min=10, width=5, grid_um=arms.GRID,
          embryos=";".join(EMBRYOS))])
    study = load_study(repo, config.dataset_g_dir)
    print("Rebuilding four observational representations", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        observations = collect(pool, check.observe, {
            embryo: (repo, study.source, study.symbols, embryo, study.clocks[embryo])
            for embryo in EMBRYOS
        }, "read")
    store(output, "segcell_inputs.csv.gz", [r for block in observations.values() for r in block.raw_hashes])
    store(output, "observation_timing.csv", [dict(embryo=e, seconds=block.seconds)
                                               for e, block in observations.items()])
    refs = pd.DataFrame(check.reference_windows(observations))
    scales, components = check.select_contact_scales(refs)
    store(output, "scale_windows.csv.gz", refs)
    store(output, "scale_components.csv", components)
    store(output, "scales.csv", scales)
    training = check.representation_training(study, observations)
    store(output, "timing_observations.csv", [dict(wall_seconds=perf_counter()-started)])

    print("Matching the four representations and scoring test 1", flush=True)
    phase = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_workers,
                             initargs=(training, observations)) as pool:
        baseline = collect(pool, score_worker, {e: (e,) for e in EMBRYOS}, "matched")
    coverage = flat(baseline, 0)
    common = {e: r[1] for e, r in baseline.items()}
    raw = pd.DataFrame(flat(baseline, 3))
    if not any(common.values()):
        raise ValueError("no windows with four-representation contact coverage")
    paired, evidence = check.pair_tables(raw, scales, [("frequency", "hold")],
                                         check.DISTANCES, require_all=True)
    store(output, "common_coverage.csv", coverage)
    store(output, "test1_root_edges.csv.gz", flat(baseline, 2))
    store(output, "test1_window_errors.csv.gz", raw)
    store(output, "test1_paired_windows.csv.gz", evidence, columns=check.PAIR_EVIDENCE_COLUMNS)
    store(output, "test1_paired.csv", paired)
    store(output, "folds.csv", [r[5] for r in baseline.values()])
    store(output, "timing_test1.csv", [dict(wall_seconds=perf_counter()-phase)])

    donors = {e: list(check.donor_start_rows(study, observations, e, windows))
              for e, windows in common.items()}
    store(output, "donor_starts.csv.gz", [r for rows in donors.values() for r in rows])
    comparisons = [("hold", "mismatch")]
    comparisons.extend((arm, base) for arm in check.CONDITIONS for base in ("frequency", "hold"))
    for rep in check.PRIMARY:
        phase = perf_counter()
        print(f"Scoring test 2 ({rep})", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_workers,
                                 initargs=(training, observations)) as pool:
            individual = collect(pool, individual_worker,
                                 {e: (e, rep, common[e], baseline[e][4], donors[e]) for e in EMBRYOS},
                                 f"individual {rep}")
        all_errors = pd.concat([raw.loc[raw.representation.eq(rep)], pd.DataFrame(flat(individual, 0))],
                               ignore_index=True)
        result, paired_windows = check.pair_tables(all_errors, scales, comparisons, (rep,))
        name = f"test2_{rep}"
        store(output, f"{name}_window_errors.csv.gz", all_errors)
        store(output, f"{name}_embryo_errors.csv", check.embryo_errors(all_errors))
        store(output, f"{name}_paired.csv", result)
        store(output, f"{name}_paired_windows.csv.gz", paired_windows, columns=check.PAIR_EVIDENCE_COLUMNS)
        store(output, f"{name}_conditional_edges.csv.gz", flat(individual, 1))
        store(output, f"{name}_donor_errors.csv.gz", flat(individual, 2))
        store(output, f"{name}_donor_status.csv.gz", flat(individual, 3))
        store(output, f"timing_{name}.csv", [dict(wall_seconds=perf_counter()-phase)])

    phase = perf_counter()
    print("Describing original-label shape errors", flush=True)
    shape, details = check.shape_descriptions(study, observations, common, [r for v in donors.values() for r in v])
    shape = pd.DataFrame(shape)
    store(output, "shape_window_errors.csv", shape)
    store(output, "shape_donor_errors.csv.gz", details)
    store(output, "shape_embryo_errors.csv", check.embryo_errors(shape))
    store(output, "shape_summary.csv", [dict(metric=metric, arm=arm, **cluster_summary(group))
                                       for (metric, arm), group in shape.groupby(["metric", "arm"])])
    store(output, "timing_shape.csv", [dict(wall_seconds=perf_counter()-phase)])
    duration = perf_counter() - started
    store(output, "timing_total.csv", [dict(wall_seconds=duration)])
    print(f"Template check completed in {duration:.1f}s", flush=True)


if __name__ == "__main__":
    main()
