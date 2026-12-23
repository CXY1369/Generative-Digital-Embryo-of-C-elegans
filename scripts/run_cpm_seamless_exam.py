#!/usr/bin/env python3
"""Recalibrate the 10-minute × 5-frame Exam A read and replay its five arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.cpm_seamless_exam import (
    MEASURES, read_observation_block, rebuild_training, remeasure_fold, select_scales,
)
from embryo4d.mainline.exam_a_arms import GRID
from embryo4d.mainline.exam_a_arms_summary import DEPTHS, cluster_summary, summarize_scores
from embryo4d.mainline.exam_a_arms_trial import load_study
from embryo4d.mainline.exam_a_collection import DT, save

OUTPUT = Path("runs/mainline_dev/cpm_seamless/exam")
STUDY = None


def init_folds(study):
    global STUDY
    STUDY = study


def forecast_worker(repo, embryo, reads, distance):
    return remeasure_fold(STUDY, repo, embryo, reads, distance)


def signal_noise(rows):
    keys = ["kind", "width", "metric", "embryo", "pre", "post"]
    matched = rows.pivot(index=keys, columns="representation", values="value")
    matched = matched.dropna(subset=["original", "seamless"]).reset_index()
    measures = {}
    for (kind, m), subset in matched.groupby(["kind", "metric"], sort=True):
        for rep in ("original", "seamless"):
            measures[kind, m, rep] = cluster_summary(subset[["embryo", rep]].rename(columns={rep: "value"}))
    results = []
    for metric in MEASURES:
        for rep in ("original", "seamless"):
            signal = measures.get(("signal", metric, rep), {})
            noise = measures.get(("jitter", metric, rep), {})
            raw = measures.get(("jitter_raw", metric, rep), {})
            s, n = signal.get("median", np.nan), noise.get("median", np.nan)
            results.append(dict(metric=metric, representation=rep, signal=s, jitter=n,
                                signal_jitter_ratio=s / n if n > 0 else np.nan,
                                jitter_raw=raw.get("median", np.nan),
                                signal_windows=signal.get("n_windows", 0), signal_embryos=signal.get("n_embryos", 0),
                                jitter_pairs=noise.get("n_windows", 0), jitter_embryos=noise.get("n_embryos", 0),
                                jitter_raw_pairs=raw.get("n_windows", 0)))
    return results


def _output_table(output, name, rows, *, compressed=False):
    save(output, name + (".csv.gz" if compressed else ".csv"), rows)


def run_observations(repo, study, output, distance, workers):
    observed = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(read_observation_block, repo, study.source, study.symbols, embryo,
                            study.clocks[embryo], distance) for embryo in EMBRYOS]
        for job in as_completed(jobs):
            block = job.result()
            embryo = block["embryo"]
            observed[embryo] = block
            print(f"{embryo}: seamless reads complete ({block['seconds']:.1f}s)", flush=True)

    def rows(table):
        return [row for embryo in EMBRYOS for row in observed[embryo][table]]

    references = pd.DataFrame(rows("reference"))
    _output_table(output, "scale_windows", references, compressed=True)
    selected, components = select_scales(references)
    diag = pd.DataFrame(rows("diagnostics"))
    _output_table(output, "signal_noise", signal_noise(diag))
    _output_table(output, "signal_noise_windows", diag, compressed=True)
    _output_table(output, "observed_reads", rows("observed_rows"), compressed=True)
    _output_table(output, "scale_edge_units", rows("edge_units"), compressed=True)
    _output_table(output, "scale_shape_units", rows("shape_units"), compressed=True)
    _output_table(output, "scale_components", components)
    _output_table(output, "observational_fold_timing",
                  [dict(embryo=k, seconds=observed[k]["seconds"]) for k in EMBRYOS])
    temporary = ".exam_scales.csv"
    save(output, temporary, selected)
    (output / temporary).rename(output / "exam_scales.csv")
    print(f"Exam A scales frozen at {output / 'exam_scales.csv'}", flush=True)
    return observed


def run_forecasts(repo, study, observations, output, distance, workers):
    study = rebuild_training(study, observations)
    groups = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_folds, initargs=(study,)) as pool:
        jobs = {pool.submit(forecast_worker, repo, embryo, {k: observations[embryo][k] for
                            k in ("raw_reads", "smooth_reads")}, distance): embryo for embryo in EMBRYOS}
        for job in as_completed(jobs):
            embryo = jobs[job]
            groups[embryo] = job.result()
            print(f"{embryo}: five arms complete ({groups[embryo]['folds'][0]['seconds']:.1f}s)", flush=True)
    for table in ("window_scores", "forecast_frames", "coverage", "folds", "prediction_reads",
                  "geometry_units", "mapped_edges"):
        rows = [row for embryo in EMBRYOS for row in groups[embryo][table]]
        _output_table(output, table, rows, compressed=table != "folds")
    scores = pd.DataFrame([row for embryo in EMBRYOS for row in groups[embryo]["window_scores"]])
    outputs = summarize_scores(scores, len(EMBRYOS))
    for table, rows in zip(("scores", "paired", "pair_references", "paired_windows"), outputs, strict=True):
        _output_table(output, table, rows, compressed=table in ("pair_references", "paired_windows"))
    primary = pd.DataFrame(outputs[1]).loc[lambda t: ~t.metric.isin(DEPTHS)]
    if len(primary) != 38:
        raise ValueError(f"Expected 38 primary paired comparisons, found {len(primary)}")
    _output_table(output, "distinguished", [dict(n_total=len(primary),
                  n_distinguished=int(primary.distinguished.eq(True).sum()))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance-um", type=float, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if not np.isfinite(args.distance_um) or args.distance_um < GRID:
        parser.error("need the frozen distance in micrometres, at least one native voxel")
    repo = Path(__file__).resolve().parents[1]
    config = load_config()
    if (config.repo_root, config.embryos, config.seg_voxel_um, config.dt_min_group1) != (repo, EMBRYOS, GRID, DT):
        parser.error("expected the repository and Exam A CShaper Sample04–20 clock and grid")
    output = repo / OUTPUT
    if any(path.is_symlink() for path in (output, *output.parents)):
        parser.error("output may not traverse a symbolic link")
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    _output_table(output, "run_plan", [dict(start_utc=datetime.now(timezone.utc).isoformat(),
                  distance_um=args.distance_um, workers=args.workers, duration_min=10, width=5,
                  grid_um=GRID, embryos=";".join(EMBRYOS))])
    study = load_study(repo, config.dataset_g_dir)
    observations = run_observations(repo, study, output, args.distance_um, args.workers)
    observation_seconds = perf_counter() - started
    run_forecasts(repo, study, observations, output, args.distance_um, args.workers)
    elapsed = perf_counter() - started
    _output_table(output, "timing", [dict(observation_wall_s=observation_seconds, complete_wall_s=elapsed)])
    print(f"Exam A complete in {elapsed:.1f}s: {output}", flush=True)


if __name__ == "__main__":
    main()
