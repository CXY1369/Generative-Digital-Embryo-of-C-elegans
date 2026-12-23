#!/usr/bin/env python3
"""Execute the locked development trial in two stages, selecting from stage A only."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.io import cshaper
from embryo4d.mainline import exam_a_arms as arms, exam_a_denoise as denoise, exam_a_summary as v2
from embryo4d.mainline import r2_mesh as meshes, r2_phase1 as phase, r2_solver
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.exam_a_arms_trial import EVIDENCE
from embryo4d.mainline.exam_a_collection import save

OUTPUT = Path("runs/mainline_dev/r2_phase1")
DENOISE = Path("runs/mainline_dev/exam_a_denoise/full")
MAX_OUTPUT = 50_000_000


def digest(content):
    return hashlib.sha256(content).hexdigest()


def write_json(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def metadata(row):
    return dict(embryo=str(row["embryo"]), band=int(row["band"]),
                frame=int(row["frame"]), n_cells=int(row["n_cells"]))


def volume_references(repo, source, symbols):
    denoised = pd.read_csv(repo / DENOISE / "observed_reads.csv")
    windows = pd.read_csv(repo / DENOISE / "coverage.csv")
    shifts = pd.read_csv(repo / DENOISE / "window_scores.csv")
    shifts = shifts[(shifts.duration_min == 10) & (shifts.width == 5) & (shifts.kind == "reference")
                    & shifts.metric.isin(phase.MEASURES) & shifts.series.isin(("shift_minus", "shift_plus"))]
    refs = shifts.assign(direction=shifts.series.map({"shift_minus": -1, "shift_plus": 1}))[
        ["embryo", "window", "pre", "post", "direction", "metric", "value", "n_units"]].to_dict("records")
    for embryo in EMBRYOS:
        _, active, _, _, _, geometry = v2.load_evidence(repo / EVIDENCE / embryo)
        frame_info = denoised[(denoised.embryo == embryo) & (denoised.width == 5)].set_index("frame")
        candidates = windows[(windows.embryo == embryo) & (windows.width == 5) & (windows.duration_min == 10)]
        start, finish = int(candidates.pre.min()), min(t for t, names in active.items() if len(names) >= 50)
        stage = {t: names for t, names in active.items() if start <= t <= finish}
        files = cshaper.list_segcell_files(source, embryo)
        raw_volumes = {}
        smoothed = {}
        for window in candidates.itertuples():
            for direction in (-1, 1):
                shifted = window.post + direction
                if not window.observed_start or not window.observed_end or shifted not in stage:
                    continue
                for center in (window.post, shifted):
                    if center in smoothed:
                        continue
                    values = defaultdict(list)
                    info = frame_info.loc[center]
                    frames = tuple(int(t) for t in str(info.used_frames).split(";")) if info.n_used else ()
                    if not set(frames) <= set(denoise.endpoint_frames(stage, center, 5)):
                        raise ValueError(f"endpoint frames differ from Exam A for {embryo}/{center}")
                    for frame in frames:
                        if (frame, arms.GRID) in geometry:
                            sample = {name: row["volume"] for name, row in geometry[frame, arms.GRID].items()}
                        else:
                            if frame not in raw_volumes:
                                counts = np.bincount(cshaper.read_segcell_labels(files[frame]).ravel())
                                raw_volumes[frame] = {symbols[i]: count * arms.GRID**3
                                                      for i, count in enumerate(counts) if count and i in symbols}
                            sample = raw_volumes[frame]
                        for name in stage[center] & sample.keys():
                            volume = sample[name]
                            if volume is not None:
                                values[name].append(volume)
                    smoothed[center] = {name: median(items) for name, items in values.items() if len(items) >= 2}
                a, b = smoothed[window.post], smoothed[shifted]
                names = stage[window.pre] & stage[window.post] & stage[shifted] & a.keys() & b.keys()
                differences = [abs(b[n] / a[n] - 1.) for n in sorted(names)]
                refs.append(dict(embryo=embryo, window=window.window, pre=window.pre, post=window.post,
                                 direction=direction, metric="volume_relative", n_units=len(differences),
                                 value=float(np.mean(differences)) if differences else None))
    return pd.DataFrame(refs)


def choose_frames(repo, source, symbols):
    chosen, scans = [], []
    for embryo in EMBRYOS:
        windows, active, _, _, _, geometry = v2.load_evidence(repo / EVIDENCE / embryo)
        start = int(windows[windows.family == "10min"].pre.min())
        finish = min(t for t, names in active.items() if len(names) >= 50)
        transform = arms.segmentation_axes(embryo, start, geometry[start, arms.GRID])
        files = cshaper.list_segcell_files(source, embryo)
        embryo_frames = []
        for band in (4, 8, 16, 50):
            if band == 50:
                candidates = sorted((t for t in active if abs(t - finish) <= 2 and 48 <= len(active[t]) <= 52),
                                    key=lambda t: (abs(50 - len(active[t])), t))
            else:
                candidates = sorted(t for t in active if start <= t <= finish and len(active[t]) == band)
            # SegCell daughters can become distinguishable shortly after a
            # lineage-clock birth. Match the full roster, then use only that
            # single observed frame as the geometry input.
            pairs = [(observed, clock) for clock in candidates for observed in range(clock, clock + 3)]
            pairs.sort(key=lambda pair: (abs(band - len(active[pair[1]])), pair[0], pair[0] - pair[1]))
            for frame, clock in pairs:
                source_file = files.get(frame)
                if source_file is None:
                    scans.append(dict(embryo=embryo, band=band, frame=frame, clock_frame=clock, status="no_segcell"))
                    continue
                raw = cshaper.read_segcell_labels(source_file)
                present = {symbols[i] for i, n in enumerate(np.bincount(raw.ravel())) if n and i in symbols}
                missing = active[clock] - present
                extra = present - active[clock]
                scans.append(dict(embryo=embryo, band=band, frame=frame, clock_frame=clock,
                                  status="roster_mismatch" if missing or extra else "ok",
                                  missing_names=";".join(sorted(missing)),
                                  extra_names=";".join(sorted(extra))))
                if missing or extra:
                    continue
                roi = arms.crop(raw)
                origin = np.asarray(transform["origin_um"]) - np.array([sl.start * arms.GRID for sl in roi])
                embryo_frames.append(dict(embryo=embryo, band=band, frame=frame, clock_frame=clock,
                                          n_cells=len(active[clock]),
                                          filename=source_file.name, segcell_sha256=digest(source_file.read_bytes()),
                                          names=sorted(active[clock]), roi=[[s.start, s.stop] for s in roi],
                                          origin_um=origin.tolist(),
                                          rotation_seg_to_body=np.asarray(transform["rotation_seg_to_body"]).tolist()))
                break
        if len(embryo_frames) == 4:
            chosen.extend(embryo_frames)
        if len(chosen) == 12:
            break
    return chosen, scans


def read_start(source, symbols, frame):
    path = cshaper.list_segcell_files(source, frame["embryo"])[frame["frame"]]
    if path.name != frame["filename"] or digest(path.read_bytes()) != frame["segcell_sha256"]:
        raise ValueError(f"SegCell input changed for {metadata(frame)}")
    raw = cshaper.read_segcell_labels(path)
    roi = arms.crop(raw)
    if [[s.start, s.stop] for s in roi] != frame["roi"]:
        raise ValueError("current Exam A ROI differs from the locked input")
    crop = raw[roi]
    codes = {name: code for code, name in symbols.items() if name in frame["names"]}
    return crop, codes, arms.read_prediction(crop, symbols, None)


def world_input(local, frame):
    world = {n: phase.local_to_body(mesh, frame) for n, mesh in local.items()}
    dest = io.StringIO()
    names = r2_solver.write_input(dest, world)
    return dest.getvalue().encode("ascii"), names, world


def add_quality(tables, key, items):
    qualities = []
    for name, mesh in sorted(items.items()):
        qc = meshes.mesh_quality(mesh)
        qualities.append(qc | dict(cell=name, eligible=phase.eligible_mesh(qc)))
    tables["mesh_qc"].extend(key | row for row in qualities)
    return bool(qualities) and all(q["eligible"] for q in qualities)


def measure(tables, key, local, crop, codes, symbols, ref, scales, *, baseline=None):
    start = perf_counter()
    grid, voxel, cell_voxels = meshes.voxelize(local, crop.shape, codes)
    voxel_seconds = perf_counter() - start
    start = perf_counter()
    read = arms.read_prediction(grid, symbols, None)
    reading_seconds = perf_counter() - start
    totals, cells, edges = phase.compare_reads(ref, read, set(codes))
    tables["cell_reads"].extend(key | dict(reference="raw") | r | cell_voxels.get(r["cell"], {}) for r in cells)
    tables["edge_reads"].extend(key | dict(reference="raw") | r for r in edges)
    tables["voxel_qc"].append(key | voxel | dict(voxel_s=voxel_seconds, read_s=reading_seconds))
    if baseline is not None:
        extra, cells, edges = phase.compare_reads(baseline, read, set(codes))
        tables["cell_reads"].extend(key | dict(reference="b") | r for r in cells)
        tables["edge_reads"].extend(key | dict(reference="b") | r for r in edges)
        tables["readings"].append(key | dict(reference="b", status="ok") | extra | phase.gate_values(extra, scales))
    return read, key | dict(reference="raw", status="ok") | totals | phase.gate_values(totals, scales)


def save_tables(output, tables, suffix):
    for key, rows in tables.items():
        compressed = ".gz" if key in ("cell_reads", "edge_reads") else ""
        save(output, f"{key}_{suffix}.csv{compressed}", rows)
    if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > MAX_OUTPUT:
        raise ValueError("record tables exceed 50 MB")


def phase_a(repo, source, symbols, output):
    start = perf_counter()
    dev_refs = volume_references(repo, source, symbols)
    scales, scale_rows = phase.cohort_scales(dev_refs)
    frames, scans = choose_frames(repo, source, symbols)
    save(output, "scale_windows.csv", dev_refs)
    save(output, "scales.csv", [row | dict(gate_scale=scales.get(row["metric"])) for row in scale_rows])
    save(output, "frame_screen.csv", scans)
    write_json(output / "inputs.json", dict(frames=frames, scales=scales,
              dictionary_sha256=digest((source / "name_dictionary.csv").read_bytes()),
              head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
              generated_utc=datetime.now(timezone.utc).isoformat()))
    print(f"Frozen {len(frames)} frames, scales={scales}", flush=True)
    if len(frames) < 12:
        raise ValueError("fewer than three four-band development embryos")
    tables = defaultdict(list)
    for frame in frames:
        crop, codes, ref = read_start(source, symbols, frame)
        for sigma, stride in phase.SETTINGS:
            key = metadata(frame) | dict(stage="a", sigma=sigma, stride=stride)
            try:
                before = perf_counter()
                local = meshes.extract_meshes(crop, codes, sigma, stride)
                vtk, names, world = world_input(local, frame)
                conversion_s = perf_counter() - before
                valid = add_quality(tables, key, local)
                _, row = measure(tables, key, local, crop, codes, symbols, ref, scales)
                tables["readings"].append(row | dict(mesh_ok=valid, conversion_s=conversion_s,
                                                     vtk_sha256=digest(vtk), input_bytes=len(vtk),
                                                     vertices=sum(len(v) for v, _ in world.values())))
            except ValueError as exc:
                tables["readings"].append(key | dict(reference="raw", status="error", mesh_ok=False, error=str(exc)))
        print(f"A {frame['embryo']}/{frame['frame']} ({frame['n_cells']} cells)", flush=True)
    save_tables(output, tables, "a")
    lock_selection(output, frames, pd.DataFrame(tables["readings"]), perf_counter() - start)


def lock_selection(output, frames, evidence, elapsed):
    rankings = []
    for (sigma, stride), group in evidence.groupby(["sigma", "stride"]):
        good = group[group.mesh_ok & group.status.eq("ok")]
        passed = int((good.metric_gate & good.volume_gate & good.complete_roster).sum()) if len(good) else 0
        worst = good.worst_times.max() if len(good) == len(frames) else np.inf
        rankings.append(dict(sigma=sigma, stride=int(stride), all_meshes_eligible=len(good) == len(frames),
                             frames_passing=passed, worst_times=worst, vertices=good.vertices.sum() if len(good) else 0))
    def rank(row):
        return not row["all_meshes_eligible"], -row["frames_passing"], row["worst_times"], row["vertices"]

    rankings.sort(key=rank)
    save(output, "parameter_ranking.csv", rankings)
    best = rankings[0]
    selected = []
    for _, group in evidence.groupby(["embryo", "frame"]):
        good = group[group.mesh_ok & group.status.eq("ok")]
        if good.empty:
            continue
        if best["all_meshes_eligible"]:
            chosen = good[(good.sigma == best["sigma"]) & (good.stride == best["stride"])].iloc[0]
        else:
            chosen = (good.assign(passed=good.metric_gate & good.volume_gate & good.complete_roster)
                      .sort_values(["passed", "worst_times", "vertices"], ascending=[False, True, True]).iloc[0])
        selected.append(metadata(chosen) | dict(sigma=float(chosen.sigma), stride=int(chosen.stride),
                                                 vtk_sha256=chosen.vtk_sha256))
    write_json(output / "selection.json", dict(selection=selected, selected_utc=datetime.now(timezone.utc).isoformat(),
                                               elapsed_s=elapsed))
    print(f"A complete, parameters locked for {len(selected)} starts", flush=True)


def phase_solver(source, symbols, output, embryo=None, *, frozen_remesh=False):
    manifest = json.loads((output / "inputs.json").read_text())
    if manifest["dictionary_sha256"] != digest((source / "name_dictionary.csv").read_bytes()):
        raise ValueError("label dictionary changed after phase A")
    selected = json.loads((output / "selection.json").read_text())["selection"]
    scales = manifest["scales"]
    frames = {(f["embryo"], f["frame"]): f for f in manifest["frames"]}
    tables = defaultdict(list)
    tasks = (("b", 0, False, False), ("b_repeat", 0, False, False),
             ("remesh", 0, True, False), ("remesh_repeat", 0, True, False),
             ("c_weak", 300, False, True), ("c_weak_repeat", 300, False, True),
             ("c_default", 300, False, False))
    if frozen_remesh:
        tasks = (("b_remeshed", 0, True, False), *tasks[-3:])
    for item in selected:
        if embryo and item["embryo"] != embryo:
            continue
        frame = frames[item["embryo"], item["frame"]]
        prefix = "diagnostic" if frozen_remesh else "solver"
        case_dir = output / f"{prefix}_{item['embryo']}_{item['frame']:03d}"
        if case_dir.is_dir():
            print(f"Already recorded {item['embryo']}/{item['frame']}", flush=True)
            continue
        crop, codes, ref = read_start(source, symbols, frame)
        local = meshes.extract_meshes(crop, codes, item["sigma"], item["stride"])
        vtk, names, world = world_input(local, frame)
        if digest(vtk) != item["vtk_sha256"]:
            raise ValueError(f"VTK changed since phase A for {metadata(frame)}")
        retained, baseline = {}, None
        input_hash = item["vtk_sha256"]
        for stage, steps, remesh, weak in tasks:
            key = metadata(item) | dict(sigma=item["sigma"], stride=item["stride"], stage=stage)
            if frozen_remesh and steps and baseline is None:
                points, qc = {}, dict(status="missing_frozen_start")
            else:
                points, qc = r2_solver.run_solver(vtk, names, steps, remesh=remesh, weak=weak)
            folders = qc.pop("files_removed", {})
            for name, size in folders.items():
                tables["deleted_files"].append(key | dict(file=name, bytes=size))
            tables["solver_qc"].append(key | dict(steps_requested=steps, remesh=remesh, weak=weak,
                                                  vtk_sha256=input_hash) | qc)
            status = qc["status"]
            if points:
                if stage.endswith("_repeat"):
                    base = retained.pop(stage.removesuffix("_repeat"), None)
                    if base:
                        pair, cells = r2_solver.compare_nodes(base, points)
                        tables["repeat_qc"].append(key | dict(status="ok") | pair)
                        tables["repeat_cells"].extend(key | c for c in cells)
                    else:
                        tables["repeat_qc"].append(key | dict(status="missing_first"))
                else:
                    if stage in ("b", "remesh", "c_weak"):
                        retained[stage] = points
                    if stage == "b":
                        pair, cells = r2_solver.compare_nodes(world, points)
                        init_key = key | dict(stage="input_to_b")
                        tables["repeat_qc"].append(init_key | dict(status="diagnostic") | pair)
                        tables["repeat_cells"].extend(init_key | c for c in cells)
                    if stage in ("b", "b_remeshed", "c_weak", "c_default"):
                        mapped = {n: meshes.Mesh(*phase.body_to_local(v, f, frame)) for n, (v, f) in points.items()}
                        try:
                            valid = add_quality(tables, key, mapped)
                            read, row = measure(tables, key, mapped, crop, codes, symbols, ref, scales,
                                                baseline=baseline if steps else None)
                            tables["readings"].append(row | dict(mesh_ok=valid))
                            if stage == "b":
                                baseline = read
                            if stage == "b_remeshed" and valid:
                                dest = io.StringIO()
                                names = r2_solver.write_input(dest, points)
                                vtk = dest.getvalue().encode("ascii")
                                input_hash = digest(vtk)
                                baseline = read
                        except ValueError as exc:
                            status = f"read_error: {exc}"
            if status != "ok":
                if stage.endswith("_repeat"):
                    tables["repeat_qc"].append(key | dict(status=status))
                else:
                    tables["readings"].append(key | dict(reference="raw", status=status, mesh_ok=False))
            print(f"{stage} {item['embryo']}/{item['frame']} ({item['n_cells']} cells): {status}", flush=True)
        with TemporaryDirectory(dir=output, prefix=".r2_case_") as pending:
            written = Path(pending) / "tables"
            written.mkdir()
            save_tables(written, tables, "solver")
            if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > MAX_OUTPUT:
                raise ValueError("record tables exceed 50 MB")
            written.rename(case_dir)
        tables.clear()
        del vtk, world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("a", "solver", "remeshed-diagnostic"))
    parser.add_argument("--embryo", choices=EMBRYOS, help="run only this embryo in the solver stage")
    args = parser.parse_args()
    cfg = load_config()
    repo = Path(__file__).resolve().parents[1]
    if (cfg.repo_root, cfg.embryos, cfg.seg_voxel_um, cfg.dt_min_group1) != (repo, EMBRYOS, arms.GRID, 1.39):
        parser.error("expected the repository root and CShaper Sample04–20 with the Exam A grid and clock")
    output = repo / OUTPUT
    if any(p.is_symlink() for p in (output, *output.parents)):
        parser.error("output path cannot traverse a symlink")
    source = cfg.dataset_g_dir
    symbols = cshaper.read_name_dictionary(source / "name_dictionary.csv")
    if args.stage == "a":
        if args.embryo:
            parser.error("--embryo is only for the solver stage")
        output.mkdir(parents=True, exist_ok=False)
        phase_a(repo, source, symbols, output)
    else:
        phase_solver(source, symbols, output, args.embryo, frozen_remesh=args.stage == "remeshed-diagnostic")


if __name__ == "__main__":
    main()
