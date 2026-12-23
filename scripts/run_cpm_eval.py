#!/usr/bin/env python3
"""Run the preregistered CPM pilot on the R2 phase 1 starting frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.io import cshaper
from embryo4d.mainline import cpm_eval as trial
from embryo4d.mainline import exam_a_arms as arms
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_trial import EVIDENCE
from embryo4d.mainline.exam_a_collection import DT, save

OUTPUT = Path("runs/mainline_dev/cpm_eval")
SOURCE_INPUTS = Path("runs/mainline_dev/r2_phase1/inputs.json")
REPORT = Path("docs/reviews/2026-12-20-cpm-eval-report-GPT-Sol.md")
MAX_TOTAL_S = 4 * 3600
MAX_OUTPUT = 50_000_000


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def observe_motion(repo, held_out):
    positions = pd.read_csv(repo / "data/derived/trajectories.csv",
                            usecols=["embryo", "frame", "cell", "t_min", "ap", "lr", "dv"])
    records = []
    for embryo in sorted(set(EMBRYOS) - held_out):
        lineage = pd.read_csv(repo / EVIDENCE / embryo / "lineage.csv")
        rosters = {row.frame: set(row.cells.split(";")) for row in lineage.itertuples() if isinstance(row.cells, str)}
        coordinates = {frame: group.set_index("cell").sort_index()
                       for frame, group in positions[positions.embryo.eq(embryo)].groupby("frame")}
        for frame, cells in rosters.items():
            other = frame + 1
            if not 12 <= len(cells) <= 24 or rosters.get(other) != cells:
                continue
            before, after = coordinates.get(frame), coordinates.get(other)
            if before is None or after is None or set(before.index) != cells or set(after.index) != cells:
                continue
            if not before.index.is_unique or not after.index.is_unique:
                raise ValueError(f"duplicate nuclei in {embryo}/{frame}")
            dt = after.t_min.iloc[0] - before.t_min.iloc[0]
            if not np.isclose(dt, DT, rtol=0., atol=1e-8):
                raise ValueError(f"unexpected CShaper interval for {embryo}/{frame}")
            a,b = (table[["ap", "lr", "dv"]].to_numpy() for table in (before, after))
            if np.isfinite(a).all() and np.isfinite(b).all():
                records.append(dict(embryo=embryo, pre=frame, post=other, n_cells=len(cells),
                                    dt_min=dt, rms_um=trial.pair_distance_rms(a, b)))
    return pd.DataFrame(records)


def run_case(case, source, symbols, output, checkpoints, deadline):
    started = perf_counter()
    files = cshaper.list_segcell_files(source, case["embryo"])
    path = files[case["frame"]]
    if path.name != case["filename"] or digest(path) != case["segcell_sha256"]:
        raise ValueError(f"segmentation input has changed: {path.name}")
    data = cshaper.read_segcell_labels(path)
    roi = arms.crop(data)
    if [[a.start, a.stop] for a in roi] != case["roi"]:
        raise ValueError(f"cropping differs from Exam A for {path.name}")
    raw = data[roi]
    names = set(case["names"])
    dictionary = {code: name for code, name in symbols.items() if name in names}
    tables = trial.case_evidence(raw, dictionary, case, checkpoints, deadline)
    key = dict(embryo=case["embryo"], band=case["band"], frame=case["frame"])
    case_dir = output / f"{case['embryo']}_{case['frame']:03d}"
    with TemporaryDirectory(dir=output, prefix=".cpm_") as temporary:
        dest = Path(temporary) / "tables"
        dest.mkdir()
        for name, rows in tables.items():
            ext = ".csv.gz" if name in ("comparisons", "cells", "edges") else ".csv"
            save(dest, name + ext, rows)
        save(dest, "case_timing.csv", [key | dict(wall_s=perf_counter() - started, max_mcs=max(checkpoints))])
        dest.rename(case_dir)
    return key | dict(seconds=perf_counter() - started)


def calibration_and_cost(repo, observed, timing, motion, output):
    by_embryo = observed.groupby("embryo").rms_um.median()
    anchor = float(by_embryo.median())
    curve = (motion[motion.band.eq(16)].groupby(["mcs", "embryo"]).rms_um.median()
             .groupby("mcs").median().sort_index())
    curve.loc[0] = 0.
    curve = curve.sort_index()
    point = trial.calibrate_crossing(curve.index.to_numpy(), curve.to_numpy(), anchor) if np.isfinite(anchor) else None
    rate = point / DT if point is not None else np.nan
    bound = float(curve.index[-1] / DT) if point is None and np.isfinite(anchor) else np.nan
    save(output, "motion_calibration.csv", curve.rename("simulation_rms_um").reset_index().assign(
        observed_rms_um=anchor, n_training_embryos=len(by_embryo), n_training_steps=len(observed),
        mcs_per_min=rate, right_censored_mcs_per_min=bound))

    base = timing[timing.setting.eq("base")]
    run_keys = ["band", "embryo", "frame", "arm", "seed"]
    sums = base.groupby(run_keys)[["sim_s", "n_steps"]].sum()
    mcs_time = (sums.sim_s / sums.n_steps).groupby("band").median()
    read_time = base.groupby("band").read_s.median()
    denoise = pd.read_csv(repo / "runs/mainline_dev/exam_a_denoise/full/coverage.csv")
    counts = denoise[(denoise.duration_min == 10) & (denoise.width == 5)].pre_cells
    band_counts = {4: int(counts.lt(6).sum()), 8: int(counts.between(6, 11).sum()),
                   16: int(counts.between(12, 31).sum()), 50: int(counts.ge(32).sum())}
    estimate = rate if np.isfinite(rate) else bound
    cases = []
    for band, count in band_counts.items():
        mcs_per_window = np.ceil(10 * estimate)
        sim = mcs_per_window * mcs_time[band]
        read = 6 * read_time[band]
        cases.append(dict(band=band, test_windows=count, seconds_per_mcs=mcs_time[band],
                          checkpoint_read_s=read_time[band], mcs_per_10_min=mcs_per_window,
                          timing_status="anchored" if point is not None else "conditional_lower_bound",
                          single_10_min_sim_s=sim, single_10_min_six_reads_s=read,
                          loeo_six_trajectories_s=count * 6 * (sim + read)))
    save(output, "budget.csv", cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--max-mcs", type=int, choices=(30, 100, 300), default=300)
    args = parser.parse_args()
    started = perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config()
    if (cfg.repo_root, cfg.embryos, cfg.seg_voxel_um, cfg.dt_min_group1) != (repo, EMBRYOS, arms.GRID, DT):
        parser.error("expected Exam A CShaper Sample04–20 grid and clock")
    path = repo / SOURCE_INPUTS
    cases = json.loads(path.read_text())["frames"]
    if len(cases) != 12 or {(r["embryo"], r["band"]) for r in cases} != {
        (sample, band) for sample in ("Sample05", "Sample13", "Sample15") for band in trial.BANDS
    }:
        raise ValueError("phase one inputs differ from the preregistered CPM cohort")
    output = repo / OUTPUT
    if any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError("output cannot traverse a symlink")
    output.mkdir(parents=True, exist_ok=False)
    source = cfg.dataset_g_dir
    dictionary = source / "name_dictionary.csv"
    symbols = cshaper.read_name_dictionary(dictionary)
    checkpoints = tuple(step for step in trial.CHECKPOINTS if step <= args.max_mcs)
    save(output, "inputs.csv", cases)
    save(output, "preregistration.csv", [
        dict(started_utc=start_utc, head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                                                text=True).strip(),
             prior_inputs_sha256=digest(path), report_lock_sha256=digest(repo / REPORT),
             dictionary_sha256=digest(dictionary), numpy=np.__version__, arch=platform.machine(),
             workers=args.workers, checkpoints=";".join(map(str, checkpoints)),
             per_run_limit_s=trial.MAX_TRIAL_S, wall_limit_s=MAX_TOTAL_S, **trial.SCALES)
    ])
    observed = observe_motion(repo, {r["embryo"] for r in cases})
    save(output, "nuclear_motion_observed.csv", observed)
    print(f"Locked {len(cases)} starts / {len(observed)} independent nuclear intervals", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_case, case, source, symbols, output, checkpoints, started + MAX_TOTAL_S)
                for case in cases]
        for job in as_completed(jobs):
            done = job.result()
            print(f"{done['embryo']}/{done['frame']} band {done['band']}: {done['seconds']:.2f}s", flush=True)

    def read(name):
        return pd.concat([pd.read_csv(p) for p in sorted(output.glob(f"Sample*/{name}.csv*"))], ignore_index=True)

    summary = trial.summarize(read("comparisons"))
    save(output, "summary.csv", summary)
    save(output, "gates.csv", trial.gate_rows(summary))
    calibration_and_cost(repo, observed, read("timing"), read("motion"), output)
    save(output, "timing_run.csv", [dict(real_wall_s=perf_counter()-started, n_starts=len(cases),
                                       final_utc=datetime.now(timezone.utc).isoformat())])
    if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > MAX_OUTPUT:
        raise ValueError("CPM output exceeds 50 MB")


if __name__ == "__main__":
    main()
