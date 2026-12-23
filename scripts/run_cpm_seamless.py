#!/usr/bin/env python3
"""Calibrate, freeze and run the seamless CPM trial without persisting label grids."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, time

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.io import cshaper
from embryo4d.mainline import cpm_eval, cpm_seamless as model, exam_a_arms as arms, seamless
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_trial import EVIDENCE
from embryo4d.mainline.exam_a_collection import DT, save

OUTPUT = Path("runs/mainline_dev/cpm_seamless")
PHASE1 = Path("runs/mainline_dev/r2_phase1/inputs.json")
REPORT = Path("docs/reviews/2026-12-20-cpm-seamless-report-GPT-Sol.md")
EXAM_SCALES = Path("exam/exam_scales.csv")
MAX_RUN_BYTES = 50_000_000
MAX_WALL_S = 4 * 3600
HOLDOUT = ("Sample05", "Sample13", "Sample15")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def calibration_frames(repo, source):
    counts = pd.read_csv(repo / "data/derived/seg_centroids.csv", usecols=["embryo", "frame", "cell"])
    counts = counts.groupby(["embryo", "frame"]).cell.nunique()
    selected = []
    for embryo in sorted(set(EMBRYOS) - set(HOLDOUT)):
        path = repo / EVIDENCE / embryo
        windows = pd.read_csv(path / "windows.csv")
        roster = pd.read_csv(path / "lineage.csv").dropna(subset=["cells"])
        start = int(windows[windows.family == "10min"].pre.min())
        end = int(roster.loc[roster.cells.str.count(";").ge(49), "frame"].min())
        paths = cshaper.list_segcell_files(source, embryo)
        frames = [(int(frame), int(n)) for frame,n in counts.loc[embryo].items()
                  if start <= frame <= end + 2 and frame in paths]
        for band in model.BANDS:
            frame,n = min(frames, key=lambda item: (abs(item[1] - band), item[0]))
            selected.append(dict(embryo=embryo, band=band, frame=frame, n_cells=n, filename=paths[frame].name))
    return selected


def calibration_case(source, case):
    raw = cshaper.read_segcell_labels(cshaper.list_segcell_files(source, case["embryo"])[case["frame"]])
    raw = raw[arms.crop(raw)]
    n = np.count_nonzero(np.bincount(raw.ravel())[1:])
    if n != case["n_cells"]:
        raise ValueError(f"derived SegCell roster differs for {case}")
    rows, qc = seamless.measure_gaps(raw, cpm_eval.tissue_domain(raw))
    return [case | row for row in rows], case | qc


def calibrate(repo, output, source, workers):
    output.mkdir(parents=True, exist_ok=False)
    started, epoch = perf_counter(), time()
    start_proof = dict(start_epoch=epoch, head=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(), numpy=np.__version__,
        prior_inputs_sha256=digest(repo / PHASE1), registered_report_sha256=digest(repo / REPORT))
    save(output, "opening_proof.csv", [start_proof])
    cases = calibration_frames(repo, source)
    save(output, "calibration_frames.csv", cases)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(calibration_case, source, case) for case in cases]
        records = [f.result() for f in futures]
    histogram = pd.DataFrame([row for rows, _ in records for row in rows])
    save(output, "gap_widths.csv", histogram)
    save(output, "cavity_qc.csv", [qc for _,qc in records])
    d = model.select_distance(histogram)
    save(output, "distance_lock.csv", [d | dict(calibration_wall_s=perf_counter()-started,
                                                low_um=.5*d["primary_um"], high_um=1.5*d["primary_um"])])
    print(f"Frozen calibration {d}", flush=True)


def read_start(source, symbols, case):
    path = cshaper.list_segcell_files(source, case["embryo"])[case["frame"]]
    if path.name != case["filename"] or digest(path) != case["segcell_sha256"]:
        raise ValueError(f"starting segmentation differs from the earlier lock: {path.name}")
    raw = cshaper.read_segcell_labels(path)
    roi = arms.crop(raw)
    if [[s.start, s.stop] for s in roi] != case["roi"]:
        raise ValueError(f"ROI differs from the earlier lock: {path.name}")
    roster = set(case["names"])
    return raw[roi], {code: name for code,name in symbols.items() if name in roster}


def case_name(case):
    return f"{case['embryo']}_{case['frame']:03d}"


def qualify(repo, output, source):
    cases = json.loads((repo / PHASE1).read_text())["frames"]
    lock = pd.read_csv(output / "distance_lock.csv").iloc[0]
    symbols = cshaper.read_name_dictionary(source / "name_dictionary.csv")
    frame_rows, cell_rows = [], []
    started = perf_counter()
    for case in cases:
        raw, dictionary = read_start(source, symbols, case)
        shell = cpm_eval.tissue_domain(raw)
        for variant, distance in (("primary", lock.primary_um), ("d_low", lock.low_um), ("d_high", lock.high_um)):
            filled = seamless.fill_labels(raw, dictionary, shell, distance)
            qc, cells = seamless.quality_rows(raw, filled, dictionary, shell)
            key = {k: case[k] for k in ("embryo", "frame", "band", "n_cells")} | dict(
                variant=variant, distance_um=distance)
            eligible = (qc["cells_after"] == case["n_cells"] and qc["exterior_occupied_after"] == 0
                        and qc["disconnected_cells_after"] == 0 and qc["direct_faces_after"] > 0
                        and qc["changed_foreground_voxels"] == 0)
            frame_rows.append(key | qc | dict(eligible=eligible))
            cell_rows.extend(key | row for row in cells)
    save(output, "start_fill_qc.csv", frame_rows)
    save(output, "start_fill_cells.csv.gz", cell_rows)
    save(output, "fill_timing.csv", [dict(wall_s=perf_counter()-started)])
    primary = [r for r in frame_rows if r["variant"] == "primary"]
    if not all(r["eligible"] for r in primary):
        raise ValueError("the primary seamless transform failed geometry qualification; see start_fill_qc.csv")


def perform_case(source, symbols, case, output, phase, tasks, scales, deadline):
    started = perf_counter()
    raw, dictionary = read_start(source, symbols, case)
    prior = None
    name = case_name(case)
    if phase == "repeat":
        baseline = pd.read_csv(output / "baseline" / name / "timing.csv")
        chosen = baseline[baseline.arm.eq("uniform") & baseline.seed.eq(model.SEEDS[0])]
        prior = chosen.set_index("mcs").to_dict("index")
    evidence = model.case_evidence(raw, dictionary, case, phase, tasks, scales, deadline, prior)
    duration = perf_counter() - started
    key = dict(embryo=case["embryo"], band=case["band"], frame=case["frame"], phase=phase,
               case_wall_s=duration, planned_checkpoints=sum(len(t.checkpoints) for t in tasks),
               observed_checkpoints=len(evidence["timing"]))
    with TemporaryDirectory(dir=output / phase, prefix=".cpm_case_") as temp:
        holding = Path(temp) / "tables"
        holding.mkdir()
        for label,rows in evidence.items():
            if rows:
                suffix = ".csv.gz" if label in ("comparisons", "cells", "edges") else ".csv"
                save(holding, label + suffix, rows)
        save(holding, "case_timing.csv", [key])
        holding.rename(output / phase / name)
    return key


def collect(output, pattern):
    items = [pd.read_csv(path) for path in sorted(output.glob(pattern))]
    return pd.concat(items, ignore_index=True) if items else pd.DataFrame()


def freeze(repo, output):
    references_path = output / EXAM_SCALES
    references = pd.read_csv(references_path)
    scales = dict(zip(references.metric, references.value, strict=True))
    if set(scales) != set(model.MEASURES) or not all(np.isfinite(v) and v > 0 for v in scales.values()):
        raise ValueError("expected five identifiable seamless scales")
    if len(references) != len(scales) or (references.n_embryos < 12).any():
        raise ValueError("seamless scales lack the registered embryo coverage")
    start = pd.read_csv(output / "start_fill_qc.csv").query("variant == 'primary'")
    if len(start) != 12 or not start.eligible.all():
        raise ValueError("the primary fill needs all 12 geometry checks before the CPM freeze")
    if "## CPM 实跑前新尺度锁" not in (repo / REPORT).read_text():
        raise ValueError("record actual new scales in the report before the CPM freeze")
    save(output, "cpm_preregistration.csv", [
        dict(report_sha256=digest(repo / REPORT), scales_sha256=digest(references_path),
             distance_sha256=digest(output / "distance_lock.csv"), locked_epoch=time(), **scales)
    ])


def run_sequence(out, source, symbols, cases, d_um, scales, workers):
    opening = pd.read_csv(out / "opening_proof.csv").iloc[0]
    deadline = perf_counter() + MAX_WALL_S - (time() - opening.start_epoch)
    phase_order = list(model.PHASES)
    ten_mcs = None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for phase in phase_order:
            if perf_counter() >= deadline:
                break
            if phase == "time10":
                tasks = model.tasks_for(phase, d_um, ten_mcs=ten_mcs)
            else:
                tasks = model.tasks_for(phase, d_um)
            started = perf_counter()
            target = out / phase
            target.mkdir(exist_ok=True)
            futures = [pool.submit(perform_case, source, symbols, c, out, phase, tasks, scales, deadline)
                       for c in cases if not (target / case_name(c)).is_dir()]
            for future in as_completed(futures):
                row = future.result()
                print(f"{phase} {row['embryo']}/{row['frame']} ({row['band']}): "
                      f"{row['observed_checkpoints']}/{row['planned_checkpoints']} checks in "
                      f"{row['case_wall_s']:.1f}s", flush=True)
            evidence = collect(out, f"{phase}/Sample*/case_timing.csv")
            complete = len(evidence) == len(cases) and evidence.observed_checkpoints.eq(
                evidence.planned_checkpoints).all()
            t = target / "phase_timing.csv"
            if not t.exists():
                save(target, "phase_timing.csv", [dict(phase=phase, wall_s=perf_counter()-started,
                                                      complete=bool(complete))])
            measure_size(out)
            if phase == "baseline":
                motions = collect(out, "baseline/Sample*/motion.csv")
                if not motions.empty:
                    curve, facts = model.motion_anchor(motions)
                    ten_mcs = facts["ten_min_mcs"]
                    if not (out/"motion_anchor.csv").exists():
                        save(out, "motion_anchor.csv", curve)
                        save(out, "time_mapping.csv", [facts])
                    if complete and ten_mcs is not None and ten_mcs not in model.LONG:
                        phase_order.insert(phase_order.index("repeat") + 1, "time10")
            if not complete:
                print(f"Stopping before lower-priority phases: {phase} is incomplete", flush=True)
                break


def measure_size(output):
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    if size > MAX_RUN_BYTES:
        raise ValueError(f"seamless output is {size} bytes, above the 50 MB limit")
    return size


def summarize(repo, output, scales):
    rows = collect(output, "*/Sample*/comparisons.csv.gz")
    if not rows.empty and not (output / "cpm_summary.csv").exists():
        summary = model.summarize(rows, scales)
        save(output, "cpm_summary.csv", summary)
        save(output, "cpm_gates.csv", model.gates(summary))
    timing = collect(output, "baseline/Sample*/timing.csv")
    if not timing.empty and (output / "time_mapping.csv").exists() and not (output / "timing_scale.csv").exists():
        grouped = timing.groupby(["band", "embryo", "arm", "seed"])[["sim_s", "n_steps"]].sum()
        seconds = grouped.sim_s / grouped.n_steps
        rates = seconds.groupby("band").median().rename("median_seconds_per_mcs").reset_index()
        mapping = pd.read_csv(output / "time_mapping.csv").iloc[0]
        bound = (mapping.ten_min_mcs if pd.notna(mapping.ten_min_mcs) else
                 np.ceil(10 * mapping.last_supported_mcs / DT) if mapping.last_supported_mcs else np.nan)
        rates["mcs_10_min"] = bound
        rates["wall_10_min_s"] = rates.median_seconds_per_mcs * bound
        rates["time_status"] = mapping.status
        read = timing.groupby("band").read_s.median()
        rates["single_read_s"] = rates.band.map(read)
        planned = pd.read_csv(repo / "runs/mainline_dev/exam_a_denoise/full/coverage.csv")
        counts = planned[(planned.duration_min == 10) & (planned.width == 5)].pre_cells
        weights = {4: counts.lt(6).sum(), 8: counts.between(6, 11).sum(),
                   16: counts.between(12, 31).sum(), 50: counts.ge(32).sum()}
        rates["loeo_windows"] = rates.band.map(weights)
        rates["loeo_work_s"] = 6 * rates.loeo_windows * (rates.wall_10_min_s + 6 * rates.single_read_s)
        save(output, "timing_scale.csv", rates)
    measure_size(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "qualify", "freeze", "run", "summarize"))
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    args = parser.parse_args()
    cfg = load_config()
    repo = Path(__file__).resolve().parents[1]
    if (cfg.repo_root, cfg.embryos, cfg.seg_voxel_um, cfg.dt_min_group1) != (repo, EMBRYOS, arms.GRID, DT):
        parser.error("expected the project CShaper Sample04–20 cohort and Exam A clock")
    output = repo / OUTPUT
    if any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError("output path cannot traverse a symlink")
    source = cfg.dataset_g_dir
    if args.action == "calibrate":
        calibrate(repo, output, source, args.workers)
        return
    if args.action == "qualify":
        qualify(repo, output, source)
        return
    if args.action == "freeze":
        freeze(repo, output)
        return
    lock = pd.read_csv(output / "cpm_preregistration.csv").iloc[0]
    if digest(output / EXAM_SCALES) != lock.scales_sha256:
        raise ValueError("Exam A scale table changed after the CPM freeze")
    if digest(output / "distance_lock.csv") != lock.distance_sha256:
        raise ValueError("Calibration distance changed after the CPM freeze")
    scales = {m: float(lock[m]) for m in model.MEASURES}
    if args.action == "run":
        proof = pd.read_csv(output / "opening_proof.csv").iloc[0]
        if digest(repo / PHASE1) != proof.prior_inputs_sha256:
            raise ValueError("the locked CPM inputs changed after calibration")
        cases = json.loads((repo / PHASE1).read_text())["frames"]
        if len(cases) != 12 or {(c["embryo"], c["band"]) for c in cases} != {
            (e,b) for e in HOLDOUT for b in model.BANDS
        }:
            raise ValueError("CPM starts differ from the frozen starting set")
        d_um = float(pd.read_csv(output/"distance_lock.csv").primary_um.iloc[0])
        symbols = cshaper.read_name_dictionary(source / "name_dictionary.csv")
        run_sequence(output, source, symbols, cases, d_um, scales, args.workers)
    summarize(repo, output, scales)


if __name__ == "__main__":
    main()
