#!/usr/bin/env python3
"""Run the preregistered CShaper Sample04–20 reconstruction ceiling."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
import subprocess
from time import perf_counter, time

import numpy as np
import pandas as pd
from scipy import ndimage

from embryo4d.config import load_config
from embryo4d.geometry.power_formal import scaled_targets
from embryo4d.io import cshaper
from embryo4d.mainline import recon_ceiling as rc
from embryo4d.mainline.exam_a_collection import DT
from embryo4d.registration.affine import apply_affine
from embryo4d.viz import glb, meshes

EMBRYOS = tuple(f"Sample{i:02}" for i in range(4, 21))
CALIBRATE = EMBRYOS[:3]
BANDS = ("4–8", "9–16", "17–24")
OUTPUT = Path("runs/mainline_dev/recon_ceiling")
REPORT = Path("docs/reviews/2026-12-21-recon-ceiling-report-GPT-Sol.md")
PLAN = Path("docs/plans/2026-12-21-recon-ceiling-dispatch-GPT-Sol-claude.md")
RUN_LIMIT = 3 * 3600
CORE_LIMIT = 50_000_000
MESH_LIMIT = 30_000_000


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def registered_section(repo):
    """Extract the byte-identical registration from either version of the report."""
    report = (repo / REPORT).read_bytes()
    section = report.split("\n## 文件清单\n".encode(), 1)[0]
    return section.rstrip() + b"\n"


def save(output, name, rows, *, append=False):
    path = output / name
    pd.DataFrame(rows).to_csv(path, mode="a" if append else "x",
                              header=not (append and path.exists()), index=False)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def band(count):
    return BANDS[int(count >= 9) + int(count >= 17)]


def prepare(project):
    derived, source = project.derived_dir, project.dataset_g_dir
    cells = pd.read_csv(derived / "cells.csv", usecols=["embryo", "cell", "mother", "birth_frame", "end_frame"])
    seg = pd.read_csv(derived / "seg_centroids.csv", usecols=["embryo", "cell", "frame", "n_voxels"])
    nuclei = pd.read_csv(derived / "trajectories.csv", usecols=["embryo", "cell", "frame", "cd_x", "cd_y", "cd_z"])
    symbols = cshaper.read_name_dictionary(source / "name_dictionary.csv")
    for table, columns in ((cells, ["embryo", "cell"]), (seg, ["embryo", "frame", "cell"]),
                           (nuclei, ["embryo", "frame", "cell"])):
        if set(table.embryo) != set(EMBRYOS) or table.duplicated(columns).any():
            raise ValueError(f"unexpected embryo or duplicate identity in {columns}")
    tasks = {}
    for embryo in EMBRYOS:
        files = cshaper.list_segcell_files(source, embryo)
        lineage = cells[cells.embryo == embryo]
        seg_rows = seg[(seg.embryo == embryo) & (seg.n_voxels > 0)]
        roster = {int(t): {r.cell: r.n_voxels for r in group.itertuples()}
                  for t, group in seg_rows.groupby("frame")}
        known = set(lineage.cell)
        plans, births = {}, {}
        for frame, observed in roster.items():
            for name in observed:
                births.setdefault(name, frame)
            if not 4 <= len(observed) <= 24:
                continue
            if frame not in files or not known.issuperset(observed):
                raise ValueError(f"{embryo}:{frame}: SegCell file or lineage identity missing")
            active = set(lineage[lineage.birth_frame.le(frame) & lineage.end_frame.ge(frame)].cell)
            plans[frame] = dict(embryo=embryo, frame=frame, n_cells=len(observed),
                                band=band(len(observed)), selection=embryo in CALIBRATE,
                                seg_only=";".join(sorted(observed.keys() - active)),
                                lineage_only=";".join(sorted(active - observed.keys())),
                                lineage_n=len(active), roster=";".join(sorted(observed)),
                                segcell=files[frame].name)
        sisters, events = {}, {}
        for mother, daughters in lineage.dropna(subset=["mother"]).groupby("mother"):
            pair = tuple(sorted(daughters.cell))
            if len(pair) == 2 and all(cell in births for cell in pair):
                first = max(births[cell] for cell in pair)
                sisters[pair] = first
                events[mother] = (first, pair)
        case = []
        if embryo == "Sample04":
            anchor = min(t for mother, (t, pair) in events.items()
                         if t - 1 in plans and len(roster[t - 1]) == 8
                         and mother in roster[t - 1] and mother not in roster[t]
                         and set(pair) <= roster[t].keys()
                         and set(range(t - 3, t + 4)) <= plans.keys())
            case = list(range(anchor - 3, anchor + 4))
        for t, row in plans.items():
            row["case_offset"] = t - case[3] if t in case else None
            row["just_split"] = ";".join(mother for mother, (start, _) in events.items() if t == start)
        coords = nuclei[(nuclei.embryo == embryo) & nuclei.frame.isin(plans)]
        matrix = json.loads((derived / "transforms" / f"{embryo}.json").read_text())["affine_cd_to_seg"]
        positions = apply_affine(coords[["cd_x", "cd_y", "cd_z"]].to_numpy(), np.asarray(matrix))
        nuclear = {(r.frame, r.cell): p for r, p in zip(coords.itertuples(), positions, strict=True)}
        tasks[embryo] = (plans, files, roster, symbols, nuclear, sisters, case)
    return tasks


def read_frame(path, expected, symbols):
    raw = cshaper.read_segcell_labels(path)
    observed = np.bincount(raw.ravel())
    codes = {symbols[b]: int(b) for b in np.flatnonzero(observed) if b}
    if {n: int(observed[c]) for n, c in codes.items()} != expected:
        raise ValueError(f"name or counts in SegCell differ from derived evidence: {path.name}")
    box = ndimage.find_objects(raw > 0, max_label=1)[0]
    crop = tuple(slice(max(0, axis.start - 5), min(size, axis.stop + 5))
                 for axis, size in zip(box, raw.shape, strict=True))
    cropped = raw[crop]
    lookup = np.zeros(len(observed), dtype=np.uint8)
    names = dict(enumerate(sorted(codes), 1))
    for code, name in names.items():
        lookup[codes[name]] = code
    return lookup[cropped], names, tuple(axis.start for axis in crop)


def truths(path, expected, symbols, *, calibrating=False):
    raw, names, origin = read_frame(path, expected, symbols)
    shell, core = rc.shell_and_core(raw)
    filled = rc.fill_truth(raw, names, shell, core)
    truth = {"d050": rc.observe(filled, names, origin, shell, core, use_reads=("d050",)),
             "old": rc.observe(raw, names, origin, shell, core,
                               use_reads=() if calibrating else ("old",))}
    return truth, shell, core, names, origin


def centroid_arrays(truth, names):
    return np.asarray([[truth.geometry[name][axis] for axis in ("x", "y", "z")]
                       for name in names.values()])


def tuning_frames(plans):
    chosen = set()
    for stage in BANDS:
        frames = sorted(t for t, row in plans.items() if row["band"] == stage)
        if frames:
            chosen.update(frames[i] for i in (0, len(frames)//2, -1))
    return sorted(chosen)


def calibrate(embryo, task, deadline):
    plans, files, roster, symbols, *_ = task
    scores = []
    for t in tuning_frames(plans):
        check_time(deadline)
        start = perf_counter()
        truth, shell, core, names, origin = truths(files[t], roster[t], symbols, calibrating=True)
        domain = shell & ~core
        target = scaled_targets([roster[t][n] for n in names.values()], int(domain.sum()))
        _, p1, _ = rc.partitions(domain, centroid_arrays(truth["old"], names), target)
        for sigma, steps in rc.SETTINGS:
            grid, swaps = rc.smooth(p1, len(names), sigma=sigma, steps=steps)
            obs = rc.observe(grid, names, origin, shell, core, use_reads=("d050",))
            stats, _ = rc.compare(truth["d050"], obs, "d050", names.values())
            illegal = bool(obs.qc["overlap"] or obs.qc["gap"] or obs.qc["roster_error"]
                           or obs.qc["cavity_occupied"] or obs.qc["exterior_occupied"])
            scores.append(dict(embryo=embryo, frame=t, band=plans[t]["band"], sigma=sigma,
                               steps=steps, swaps=swaps, illegal=illegal,
                               score=np.mean([stats[m] for m in rc.CALIBRATION]), **stats))
        elapsed = perf_counter() - start
        for row in scores[-len(rc.SETTINGS):]:
            row["frame_seconds"] = elapsed
    print(f"{embryo} calibration: {len(scores)//len(rc.SETTINGS)} frames", flush=True)
    return scores


def edge_rows(key, old, new, frame, sisters, wall, cavity):
    rows = []
    for pair in sorted(old.keys() | new.keys()):
        a, b = old.get(pair, 0.), new.get(pair, 0.)
        if max(a, b) < rc.THRESHOLD:
            continue
        a = a if a >= rc.THRESHOLD else 0.
        b = b if b >= rc.THRESHOLD else 0.
        recent = pair in sisters and 0 <= frame - sisters[pair] < 3
        rows.append(key | dict(cell_a=pair[0], cell_b=pair[1], true_um2=a, pred_um2=b,
                               abs_error_um2=abs(a-b), union_um2=max(a,b), gain=a == 0,
                               loss=b == 0, recent_sisters=recent,
                               at_shell=pair in wall, near_cavity=pair in cavity,
                               no_true_contact=a == 0))
    return rows


def reference_rows(history, t, plan, truth):
    rows = []
    for lag in (1, 7):
        if (earlier := history.get(t - lag)) is None:
            continue
        common = earlier["d050"].geometry.keys() & truth["d050"].geometry.keys()
        same_roster = len(common) == len(truth["d050"].geometry) == len(earlier["d050"].geometry)
        for read in rc.READS:
            stats = {metric: None for metric in rc.MEASURES}
            if len(common) >= 2:
                stats, _ = rc.compare(earlier[read], truth[read], read, common, temporal=True)
            rows.append(plan | dict(read=read, pre_frame=t-lag, lag_frames=lag, lag_min=lag*DT,
                                    common_cells=len(common), same_roster=same_roster) | stats)
    return rows


def check_time(deadline):
    if time() >= deadline:
        raise TimeoutError("reconstruction budget exhausted")


def method_rows(plan, site, grid, truth, names, origin, shell, core, target, info,
                sisters, wall, cavity):
    obs = rc.observe(grid, names, origin, shell, core)
    raw_counts = np.array([round(truth["old"].geometry[n]["volume"] / rc.GRID**3) for n in names.values()])
    realized = np.bincount(grid.ravel(), minlength=len(names) + 1)[1:]
    err_raw = np.abs(realized - raw_counts) / raw_counts
    err_target = np.abs(realized - target) / target
    meta = dict(site=site, status="scored", raw_max_error=float(err_raw.max()),
                raw_volume_error=float(np.median(err_raw)), target_max_error=float(err_target.max()),
                target_volume_error=float(np.median(err_target)), raw_within_2pct=bool(err_raw.max() <= .02),
                target_within_2pct=bool(err_target.max() <= .02),
                cavity_occupied=obs.qc["cavity_occupied"], exterior_occupied=obs.qc["exterior_occupied"])
    frames, cells, edges = [], [], []
    targets = dict(zip(names.values(), map(int, target), strict=True))
    for read in rc.READS:
        key = {col: plan[col] for col in ("embryo", "frame", "n_cells", "band", "selection")}
        key |= dict(site=site, method=info["method"], read=read)
        stats, detail = rc.compare(truth[read], obs, read, names.values())
        frames.append(plan | meta | info | dict(read=read) | stats)
        cells.extend(key | row | dict(target_voxels=targets[row["cell"]]) for row in detail)
        edges.extend(edge_rows(key, truth[read].contacts[read], obs.contacts[read],
                               plan["frame"], sisters, wall, cavity))
    return frames, cells, edges


def export_mesh(folder, frame, track, grid, names, origin):
    path = folder / track
    path.mkdir(exist_ok=True)
    relative = Path(track) / f"frame_{frame:03d}.glb"
    surfaces = meshes.frame_meshes(grid, names, rc.GRID, np.eye(3), -rc.GRID * np.asarray(origin))
    glb.write_glb(folder / relative, surfaces, extras={
        "study": "CShaper Sample04 reconstruction ceiling", "track": track, "frame": frame,
        "coordinate_frame": "common native SegCell axes", "purpose": "development display",
    })
    return dict(track=track, frame=frame, path=relative.as_posix(), mesh_count=len(surfaces))


def evaluate(embryo, task, setting, deadline, stride, mesh_folder):
    plans, files, roster, symbols, nuclear, sisters, case = task
    selected = set(sorted(plans)[::stride]) | set(case)
    history, rows, cells, edges, refs, coverage, assets = {}, [], [], [], [], [], []
    for t, plan in sorted(plans.items()):
        check_time(deadline)
        start = perf_counter()
        truth, shell, core, names, origin = truths(files[t], roster[t], symbols)
        refs.extend(reference_rows(history, t, plan, truth))
        history[t] = truth
        history.pop(t - 7, None)
        if t not in selected:
            continue
        domain = shell & ~core
        target = scaled_targets([roster[t][n] for n in names.values()], int(domain.sum()))
        wall, cavity = rc.edge_context(truth["d050"].labels, shell, core, names)
        positions = np.array([nuclear.get((t, n), [np.nan] * 3) for n in names.values()])
        missing = ~np.isfinite(positions).all(axis=1)
        nuclear_ok = not missing.any() and len(np.unique(positions, axis=0)) == len(names)
        state = "scored" if nuclear_ok else ("missing_nucleus" if missing.any() else "duplicate_site")
        detail = ";".join(name for name, absent in zip(names.values(), missing, strict=True) if absent)
        plan = plan | dict(shell_voxels=int(shell.sum()), core_voxels=int(core.sum()),
                           domain_voxels=int(domain.sum()), raw_voxels=int(sum(roster[t].values())),
                           truth_unfilled_voxels=int(np.count_nonzero(domain & (truth["d050"].labels == 0))),
                           nuclear_status=state, missing_nuclei=detail)
        start_row = len(rows)
        for site, sites in zip(rc.SITES, (centroid_arrays(truth["old"], names),
                                         positions - rc.GRID*np.asarray(origin)), strict=True):
            if site == "nucleus" and not nuclear_ok:
                rows.extend(plan | dict(site=site, method=method, read=read, status=state)
                            for method, read in product(rc.METHODS, rc.READS))
                continue
            check_time(deadline)
            v0, p1, diag = rc.partitions(domain, sites, target)
            p2, swaps = rc.smooth(p1, len(names), sigma=setting[0], steps=setting[1])
            for method, grid in zip(rc.METHODS, (v0, p1, p2), strict=True):
                if np.any(grid[~domain]) or np.any(grid[domain] == 0):
                    raise ValueError(f"{embryo}:{t}:{site}:{method} violates tissue or cavity coverage")
                extra = {"method": method}
                if method != "V0":
                    extra |= diag
                if method == "P2":
                    extra["swaps"] = swaps
                f, c, e = method_rows(plan, site, grid, truth, names, origin, shell, core, target,
                                      extra, sisters, wall, cavity)
                rows.extend(f)
                cells.extend(c)
                edges.extend(e)
            if mesh_folder is not None and t in case and site == "centroid":
                assets.extend((export_mesh(mesh_folder, t, "observed", truth["old"].labels, names, origin),
                               export_mesh(mesh_folder, t, "p2", p2, names, origin)))
        elapsed = perf_counter() - start
        for row in rows[start_row:]:
            row["frame_seconds"] = elapsed
        coverage.append(plan | dict(frame_seconds=elapsed))
    print(f"{embryo}: {len(coverage)}/{len(plans)} frames, "
          f"{sum(row['nuclear_status'] == 'scored' for row in coverage)} nuclear, "
          f"{sum(row['frame_seconds'] for row in coverage):.1f}s worker data time", flush=True)
    return embryo, {"frames": rows, "cells": cells, "edges": edges, "reference_pairs": refs,
                    "coverage": coverage}, assets


def by_embryo(table, groups):
    return table.groupby([*groups, "embryo"], observed=True)[list(rc.MEASURES)].median().reset_index()


def paired_tables(frames):
    groups = ["read", "site", "embryo", "frame"]
    delta = []
    for better, other in (("P2", "P1"), ("P1", "V0")):
        a = frames[frames.method == better].set_index(groups)[list(rc.MEASURES)]
        b = frames[frames.method == other].set_index(groups)[list(rc.MEASURES)]
        diff = (a - b).reset_index()
        diff["contrast"] = f"{better}-{other}"
        delta.append(diff)
    paired = pd.concat(delta, ignore_index=True)
    keys = ["read", "site", "contrast"]
    per_embryo = by_embryo(paired, keys)
    long = per_embryo.melt(id_vars=[*keys, "embryo"], var_name="metric")
    long = long.dropna(subset=["value"]).assign(
        lower=lambda x: x.value < 0, higher=lambda x: x.value > 0, tied=lambda x: x.value == 0,
    )
    summary = long.groupby([*keys, "metric"]).agg(
        median_delta=("value", "median"), lower=("lower", "sum"),
        higher=("higher", "sum"), tied=("tied", "sum"), embryos=("value", "size")).reset_index()
    return paired, per_embryo, summary


def summarize(output):
    frames = pd.read_csv(output / "frames.csv.gz").sort_values(["embryo", "frame", "site", "method", "read"])
    refs = pd.read_csv(output / "reference_pairs.csv.gz")
    keys = ["read", "site", "method"]
    frame_embryo = by_embryo(frames, keys)
    reference_embryo = by_embryo(refs, ["read", "lag_frames"])
    reference = reference_embryo.groupby(["read", "lag_frames"])[list(rc.MEASURES)].median()
    write = lambda name, table: save(output, f"{name}.csv.gz", table)
    write("embryos", frame_embryo)
    write("reference_embryos", reference_embryo)
    judged = []
    for read, site, method in product(rc.READS, rc.SITES, rc.METHODS):
        group = frame_embryo[(frame_embryo.read == read) & (frame_embryo.site == site)
                             & (frame_embryo.method == method)]
        for cohort, subset in (("all", group), ("calibration", group[group.embryo.isin(CALIBRATE)]),
                               ("remaining", group[~group.embryo.isin(CALIBRATE)])):
            for name in rc.MEASURES:
                actual = subset[name].median()
                near, far = [reference.loc[(read, lag), name] for lag in (1, 7)]
                judged.append(dict(read=read, site=site, method=method, cohort=cohort, metric=name,
                                   embryos=int(subset[name].count()), value=actual, adjacent=near,
                                   ten_min=far, grade=rc.grade(actual, near, far),
                                   reference_inverted=near > far))
    write("grades", judged)
    stage_keys = [*keys, "band"]
    band_embryo = by_embryo(frames, stage_keys)
    write("stage_embryos", band_embryo)
    write("stages", band_embryo.groupby(stage_keys, observed=True)[list(rc.MEASURES)].median().reset_index())
    for name, table in zip(("paired_frames", "paired_embryos", "paired_summary"), paired_tables(frames), strict=True):
        write(name, table)
    site_keys = ["read", "method", "embryo", "frame"]
    centroid = frames[frames.site == "centroid"].set_index(site_keys)[list(rc.MEASURES)]
    nucleus = frames[frames.site == "nucleus"].set_index(site_keys)[list(rc.MEASURES)]
    delta = (nucleus - centroid).reset_index()
    write("site_paired_embryos", by_embryo(delta, ["read", "method"]))
    write("case", frames[(frames.embryo == "Sample04") & frames.case_offset.notna()])
    edges = pd.read_csv(output / "edges.csv.gz")
    layers = dict(all=np.ones(len(edges), dtype=bool), recent_sisters=edges.recent_sisters,
                  at_shell=edges.at_shell, near_cavity=edges.near_cavity,
                  no_true_contact=edges.no_true_contact,
                  other=~(edges.recent_sisters | edges.at_shell | edges.near_cavity | edges.no_true_contact))
    edge_keys = [*keys, "embryo"]
    layers_by_embryo = []
    for name, mask in layers.items():
        layer = edges.loc[mask].groupby(edge_keys).agg(
            n_pairs=("abs_error_um2", "size"), sum_abs_um2=("abs_error_um2", "sum"),
            median_abs_um2=("abs_error_um2", "median"), union_um2=("union_um2", "sum"),
            gains=("gain", "sum"), losses=("loss", "sum")).reset_index()
        layers_by_embryo.append(layer.assign(layer=name))
    by_layer = pd.concat(layers_by_embryo, ignore_index=True)
    write("edge_layers_embryos", by_layer)
    write("edge_layers", by_layer.groupby([*keys, "layer"]).agg(
        embryos=("embryo", "size"), n_pairs=("n_pairs", "sum"),
        sum_abs_um2=("sum_abs_um2", "sum"), union_um2=("union_um2", "sum"),
        embryo_median_abs_um2=("median_abs_um2", "median"),
        gains=("gains", "sum"), losses=("losses", "sum")).reset_index())


def persist_results(output, tables):
    # Group completion order changes with scheduling. Each shard carries original
    # frame IDs; column order is carried from the first completed embryo.
    for name, rows in tables.items():
        if not rows:
            continue
        file = output / f"{name}.csv.gz"
        table = pd.DataFrame(rows)
        if file.exists():
            columns = pd.read_csv(file, nrows=0).columns
            if set(table.columns) - set(columns):
                raise ValueError(f"new columns when appending {name}")
            table = table.reindex(columns=columns)
        save(output, file.name, table, append=True)


def run(project, output, workers, mesh_folder):
    started, start_epoch = perf_counter(), time()
    deadline = start_epoch + RUN_LIMIT
    if (output / "opening_proof.json").exists():
        raise FileExistsError("this run already has an opening proof")
    proof = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 plan_sha256=digest(project.repo_root / PLAN), start_epoch=start_epoch,
                 registration_sha256=digest(output / "preregistration.md"),
                 workers=workers, numpy=np.__version__,
                 source_hashes={str(path.relative_to(project.repo_root)): digest(path) for path in (
                     project.derived_dir/"cells.csv", project.derived_dir/"seg_centroids.csv",
                     project.derived_dir/"trajectories.csv", Path(__file__),
                     Path(rc.__file__), *sorted((project.derived_dir/"transforms").glob("Sample*.json")),
                 ) if path.stem not in ("Sample01", "Sample02", "Sample03")})
    if sha256(registered_section(project.repo_root)).hexdigest() != proof["registration_sha256"]:
        raise ValueError("report and pre-results registration snapshot differ")
    write_json(output / "opening_proof.json", proof)
    tasks = prepare(project)
    save(output, "plan.csv.gz", [row for task in tasks.values() for row in task[0].values()])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(calibrate, e, tasks[e], deadline) for e in CALIBRATE]
        cal = pd.DataFrame(row for job in jobs for row in job.result())
        save(output, "calibration_frames.csv.gz", cal)
        ranks = cal.groupby(["sigma", "steps", "embryo"]).agg(
            illegal=("illegal", "max"), score=("score", "median")).reset_index().groupby(
            ["sigma", "steps"]).agg(illegal=("illegal", "max"), score=("score", "median")).reset_index()
        ranks = ranks.sort_values(["illegal", "score", "steps", "sigma"])
        save(output, "calibration_ranking.csv.gz", ranks)
        winner = ranks.iloc[0]
        setting = (int(winner.sigma), int(winner.steps))
        # Each calibration frame includes four corrections, but one site and one read.
        # A 3x factor on the 90th-percentile frame time reserves both site arms and scoring.
        n_frames = sum(len(task[0]) for task in tasks.values())
        estimate = float(cal.frame_seconds.quantile(.9) * n_frames * 3 / workers)
        stride = 2 if time() + estimate > deadline - 300 else 1
        lock = dict(sigma=setting[0], steps=setting[1], embryos=list(CALIBRATE),
                    ranking_sha256=digest(output/"calibration_ranking.csv.gz"),
                    frozen_epoch=time(), estimated_evaluation_seconds=estimate, stride=stride)
        write_json(output / "frozen_p2.json", lock)
        print(f"P2 frozen: σ={setting[0]}, steps={setting[1]}, stride={stride}, "
              f"budget estimate {estimate:.0f}s for {n_frames} frames", flush=True)
        if mesh_folder is not None:
            mesh_folder.mkdir()
        pending = {pool.submit(evaluate, e, task, setting, deadline, stride,
                               mesh_folder if e == "Sample04" else None): e for e, task in tasks.items()}
        for job in as_completed(pending):
            embryo, tables, assets = job.result()
            persist_results(output, tables)
            if assets:
                write_json(mesh_folder / "index.json", assets)
            pending.pop(job)
    check_time(deadline)
    summarize(output)
    core_bytes = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    mesh_bytes = sum(path.stat().st_size for path in mesh_folder.rglob("*") if path.is_file()) if mesh_folder else 0
    if core_bytes > CORE_LIMIT or mesh_bytes > MESH_LIMIT:
        raise ValueError(f"size cap exceeded: core {core_bytes} bytes, meshes {mesh_bytes} bytes")
    check_time(deadline)
    write_json(output / "run_complete.json", dict(wall_seconds=perf_counter()-started,
               core_bytes=core_bytes, mesh_bytes=mesh_bytes, n_planned_frames=n_frames,
               stride=stride, calibration_frames=len(cal)//len(rc.SETTINGS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--meshes", action="store_true", help="export the optional Sample04 GLB pairs")
    args = parser.parse_args()
    project = load_config()
    if (project.embryos, project.seg_voxel_um, project.dt_min_group1) != (EMBRYOS, rc.GRID, DT):
        parser.error("expected CShaper Sample04–20 with the native grid and clock")
    output = project.repo_root / OUTPUT
    output.mkdir(exist_ok=True)
    registration = output / "preregistration.md"
    if not registration.exists():
        # Copy the preregistration automatically on a clean rerun. Use the section
        # preceding the appended results when the report has already been completed.
        registration.write_bytes(registered_section(project.repo_root))
    run(project, output, args.workers, output.parent/"recon_ceiling_blender" if args.meshes else None)


if __name__ == "__main__":
    main()
