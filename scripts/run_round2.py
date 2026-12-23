#!/usr/bin/env python3
"""Run the registered round-two diagnostic on the development folds."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import islice
from multiprocessing import get_context
import os
import zlib
from zipfile import ZIP_DEFLATED, ZipFile
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter, time

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.mainline import level1, level1b, level1c, round2
import run_level1 as old
import run_level1b as prior
import run_level1c as paired
from run_recon_e5 import within

RUNS = Path("runs/mainline_dev")
OUT = RUNS / "round2"
R1, R1C, V5 = (RUNS / name for name in ("level1_r1", "level1_r1c", "recon_v5"))
REPORT = Path("docs/reviews/2026-12-22-round2-report-GPT-Sol.md")
HELD = tuple(f"Sample{i:02d}" for i in range(7, 21))
FOLD = {e: k for k, group in enumerate(old.FOLDS, 1) for e in group}
NUMBERS = tuple(range(65, 73))
STAGES = (14, 24)
COUNTS = (12, 13, 13, 13)
DEADLINE = 3 * 3600
MODES = ("normal", "orthogonal")


def load(root, name, **kwargs):
    return pd.read_csv(root / f"{name}.csv.gz", **kwargs)


def write(root, name, records):
    pd.DataFrame(records).to_csv(root / f"{name}.csv.gz", index=False, mode="x")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stage_rows(table, column):
    return {(e, stage): int(g.loc[g.n_cells.ge(stage), column].min())
            for e, g in table.groupby("embryo") for stage in STAGES}


def read_reference(project):
    manifest = load(V5, "plan")
    assert len(manifest) == 511 and set(manifest.embryo) == set(HELD)
    assert not manifest.duplicated(["embryo", "frame"]).any()
    rosters = {e: {k.frame: frozenset(k.roster.split(";")) for k in g.itertuples()}
               for e, g in manifest.groupby("embryo")}
    cells = pd.read_csv(project.derived_dir / "cells.csv", usecols=["embryo", "cell", "mother"])
    parents = {e: dict(g[["cell", "mother"]].dropna().itertuples(index=False, name=None))
               for e, g in cells.groupby("embryo") if e in HELD}
    contacts = load(V5, "contacts", usecols=["method", "embryo", "frame", "a", "b", *MODES])
    contacts = contacts[contacts.method.isin(("truth", "T"))]
    networks = contact_networks(contacts, ("method", "embryo"))
    return manifest, rosters, parents, networks


def contact_networks(table, groups):
    networks = defaultdict(lambda: {mode: {} for mode in MODES})
    for key, g in table.groupby([*groups, "frame"], sort=False):
        ids, frame = key[:-1], key[-1]
        keys = [tuple(sorted(pair)) for pair in zip(g.a, g.b, strict=True)]
        for mode in MODES:
            assert len(keys) == len(set(keys)), (ids, frame, mode)
            networks[ids][mode][frame] = dict(zip(keys, g[mode], strict=True))
    return dict(networks)


def time_check(reference):
    _, rosters, parents, net = reference
    rng = np.random.default_rng(0)
    rows = []
    for method in ("truth", "T", "shuffled"):
        for embryo, roster in sorted(rosters.items()):
            order = round2.shuffle_frames(roster, rng) if method == "shuffled" else None
            area = net["truth" if order else method, embryo]
            rows.append(dict(method=method, embryo=embryo) |
                        round2.time_metrics(roster, area["normal"], area["orthogonal"],
                                            parents[embryo], order))
    means = pd.DataFrame(rows).groupby("method").mean(numeric_only=True)
    target = np.array([[.0054, .0294, .9716, .0900, .1009],
                       [.0030, .0225, .9786, .0710, .1043]])
    observed = means.loc[["truth", "T"]].to_numpy()
    shuffled = means.loc["shuffled"].to_numpy()
    delta = shuffled - observed[0]
    # Lower retention and higher rates of change both indicate a disrupted sequence.
    passed = np.max(np.abs(observed - target)) <= .001
    passed = passed and np.all(delta * [1, 1, -1, 1, 1] > .005)
    return rows, means.to_dict("index"), bool(passed)


def whole_vectors(features, frozen, family, mode, ids, coordinates=None):
    read = "shared" if family == "shape" else mode
    block = features[features.family.eq(family) & features.readout.eq(read)]
    if family == "embryo":
        block = block[block.band.eq("all")]
    indices = frozen[frozen.family.eq(family)].sort_values("index").feature.tolist()
    tables = {method: group.pivot(index="embryo", columns="feature", values="value")
              for method, group in block.groupby("method")}
    if coordinates is None:
        y = tables["truth"].reindex(index=ids, columns=indices)
        coordinates = list(y.columns[y.notna().all(axis=0)])
    return {method: df.reindex(columns=coordinates) for method, df in tables.items()}, coordinates


def distance_check(features, coords):
    targets = {"contact": (459, .0218, .0311), "shape": (108, .1811, .2256),
               "temporal": (24, .0034, .0079)}
    records = []
    for family, (count, n, q) in targets.items():
        matrices, keys = whole_vectors(features, coords, family, "normal", HELD)
        values = {}
        for arm in ("truth", "N_T", "Q_T"):
            by_fold = []
            for k in range(1, 5):
                held = [e for e in HELD if FOLD[e] == k]
                x, y = (matrices[a].loc[held].to_numpy() for a in (arm, "truth"))
                by_fold.append(round2.distance(x, y, paired=True))
            values[arm] = float(np.mean(by_fold))
        records.append(dict(family=family, coordinates=len(keys), target_N=n, target_Q=q,
                            D=values, passed=len(keys) == count and values["truth"] == 0 and
                            abs(values["N_T"] - n) <= .0002 and abs(values["Q_T"] - q) <= .0002))
    return records


def generation(project, reference, out, *, save=True):
    tree, observations, templates = prior.read_truth(R1)
    dt = project.dt_min_group1
    manifest, rosters, _, _ = reference
    raw = load(R1C, "skeletons", dtype={"sample": str})
    old_points = raw[raw["sample"].isin([str(n) for n in NUMBERS]) & raw.arm.isin(("E", "B+"))]
    del raw
    old_points = old_points.set_index(["fold", "arm", "sample", "frame", "cell"]).sort_index()
    evidence = load(R1C, "fold_fit_isolation")
    evidence1 = load(R1, "fold_fit_isolation")
    signs = load(R1, "signs")
    isolate, checks, bodies, failures = [], [], {}, []
    for k in range(1, 5):
        train, held = paired.cohort(k, observations[k])
        recorded = evidence[evidence.fold.eq(k)]
        recorded1 = evidence1[evidence1.fold.eq(k)]
        sign_training = set(signs.loc[signs.fold.eq(k) & signs.role.eq("training"), "embryo"])
        clean = (set(recorded.embryo) == set(held) and recorded.equal.all() and
                 set(recorded1.held_embryo) == set(held) and recorded1.equal.all() and
                 sign_training == set(train) and len(train) == COUNTS[k - 1])
        isolate.append(dict(fold=k, train=len(train), held=len(held), passed=bool(clean)))
        model = level1c.fit(tree, train, observations[k], templates[k], dt, COUNTS[k - 1])
        matrix, scale = level1c.pairing_mixer(model, k)
        for number in NUMBERS:
            path, marks, duration = model.draw(level1.random_stream(k, number))
            elastic = level1c.mixed_paths(model, path, matrix, scale)
            current = {}
            for arm, paths in (("B+", path), ("E", elastic)):
                body, shell, _ = model.realize(paths[0], marks[0], float(duration[0]))
                current[arm] = (body, shell)
                j, i = np.nonzero(body.active)
                original = old_points.loc[k, arm, str(number)].reset_index()
                same_index = (np.array_equal(original.frame, body.frames[j]) and
                              np.array_equal(original.cell, i))
                diff = (body.position[j, i] - original[["x", "y", "z"]].to_numpy()
                        if same_index else np.full((1, 3), np.inf))
                max_component = float(np.abs(diff).max())
                max_point = float(np.linalg.norm(diff, axis=1).max())
                checks.append(dict(fold=k, arm=arm, sample=number, frames=len(body.frames),
                                   points=len(j), same_index=same_index,
                                   max_component_um=max_component, max_point_um=max_point))
            a, sa = current["B+"]
            b, sb = current["E"]
            if not (np.array_equal(a.frames, b.frames) and np.array_equal(a.events, b.events) and
                    np.array_equal(a.share, b.share, equal_nan=True) and
                    np.array_equal(a.shell, b.shell) and
                    np.array_equal(sa.log_volume_ratio, sb.log_volume_ratio)):
                failures.append(f"paired marks: fold {k}, sample {number}")
            bodies[k, number] = current
    if sum(len(p["E"][0].frames) for p in bodies.values()) != 1201:
        failures.append("E frame count differs from 1,201")
    if max(row["max_point_um"] for row in checks) > 1e-5:
        failures.append("per-point positional discrepancy exceeds 1e-5 µm")
    absolute = stage_rows(manifest, "frame")
    clock = []
    for e in HELD:
        frames = rosters[e]
        zero = min(t for t, names in frames.items() if len(names) >= 8)
        real = observations[FOLD[e]][e]
        if set(real.frames + zero) != set(frames):
            failures.append(f"absolute frame set: {e}")
        for t, active in zip(real.frames + zero, real.active, strict=True):
            names = frozenset(np.asarray(tree.names)[active])
            if names != frames.get(t):
                failures.append(f"absolute roster: {e} frame {t}")
        clock.extend(dict(embryo=e, stage=s, zero=zero, absolute_frame=absolute[e, s],
                          relative_frame=absolute[e, s] - zero) for s in STAGES)
    for stage in STAGES:
        expected = {rosters[e][absolute[e, stage]] for e in HELD}
        if len(expected) != 1 or len(next(iter(expected))) != stage:
            failures.append(f"truth roster at stage {stage}")
        for (k, number), arms in bodies.items():
            for arm, (body, _) in arms.items():
                roster = frozenset(np.asarray(tree.names)[body.active[round2.stage_row(body, stage)]])
                if roster not in expected:
                    failures.append(f"stage roster: fold {k}, {arm}{number}, {stage} cells")
    if save:
        write(out, "skeleton_replay", checks)
        write(out, "frame_alignment", clock)
    return (tree, observations, templates, bodies, absolute), dict(
        isolation=isolate, pair_and_alignment_errors=failures,
        max_component_um=max(row["max_component_um"] for row in checks),
        max_point_um=max(row["max_point_um"] for row in checks),
        passed=not failures and all(row["passed"] for row in isolate))


def selfcheck(project, out):
    reference = read_reference(project)
    historical = load(R1C, "features_level2", low_memory=False)
    coords = load(V5, "frozen_coordinates")
    rows, means, time_pass = time_check(reference)
    write(out, "selfcheck_time", rows)
    distances = distance_check(historical, coords)
    state, generated = generation(project, reference, out)
    result = dict(time=means, time_pass=time_pass, distance=distances, skeleton=generated,
                  passed=time_pass and all(x["passed"] for x in distances) and generated["passed"])
    old.write_json(out / "selfcheck.json", result)
    return result, reference, historical, coords, state


@dataclass(frozen=True)
class StandardBody:
    body: level1.Skeleton
    shell: level1.Shell
    offset: int
    names: tuple[str, ...]
    onsets: dict[int, int]


def standard_body(tree, body, shell, offset):
    return StandardBody(body, shell, offset, tree.names,
                        {i: int(body.frames[np.flatnonzero(body.active[:, i])[0]])
                         for i in range(len(tree.names)) if i not in tree.roots and body.active[:, i].any()})


def workloads(project, reference, replay):
    tree, truth, templates, bodies, absolute = replay
    _, rosters, _, _ = reference
    dt = project.dt_min_group1
    tensors, ages = (load(R1, name) for name in ("fold_tensors", "fold_age"))
    tensor, age = {}, {}
    for k in range(1, 5):
        tr = tensors[tensors.fold.eq(k)]
        tensor[k] = {(band, name): old.v4run.symmetric(values) for band, name, *values in
                     tr[["band", "cell", *old.v5.LOG]].itertuples(index=False, name=None)}
        age[k] = ages[ages.fold.eq(k)].set_index(["band", "cell"]).to_dict("index")
    bases, seen = old.v5run.stored_bases(project), old.v5run.all_ages(project)
    signs = load(R1, "signs").set_index(["fold", "embryo"]).sign
    tasks = old.prepare(project)
    group = defaultdict(dict)
    for e in HELD:
        k = FOLD[e]
        body = truth[k][e]
        ts, rad, _ = templates[k]
        mark = level1b.shell_marks(body)
        shell = level1.Shell(ts, rad, mark)
        offset = min(t for t, names in rosters[e].items() if len(names) >= 8)
        data = standard_body(tree, body, shell, offset)
        payload = (tensor[k], {}, age[k], bases[e], old.v5run.numeric_sign(signs[k, e]), seen[e])
        group[k][e] = (data, tasks[e], payload)
    pilots, whole_q, whole_e = [], [], []
    for k, samples in sorted(group.items()):
        donors = round2.share_donors(samples)
        for e, (data, task, payload) in samples.items():
            focus = {absolute[e, s]: s for s in STAGES}
            indexes = {int(t): i for i, t in enumerate(data.body.frames + data.offset)}
            for t, stage in sorted(focus.items()):
                other = samples[donors[e]][0]
                j = round2.stage_row(other.body, stage)
                donor_share = other.body.share[j, other.body.active[j]]
                args = (e, k, t, stage, data, task, payload, dt, indexes[t], donors[e], donor_share)
                pilots.append(("real-focus", args))
            args = [(e, k, int(t), None, data, tensor[k], age[k], dt, i, None)
                    for t, i in indexes.items() if t not in focus]
            whole_q.extend(blocks("standard", args))
    for (k, number), arms in sorted(bodies.items()):
        e = f"F{k}-{number:03d}"
        for arm, (body, shell) in sorted(arms.items()):
            data = standard_body(tree, body, shell, 0)
            focus = {round2.stage_row(body, s): s for s in STAGES}
            args = [(e, k, int(t), focus.get(i), data, tensor[k], age[k], dt, i, arm)
                    for i, t in enumerate(body.frames)]
            pilots.append(("standard", [args[i] for i in sorted(focus)]))
            if arm == "E":
                whole_e.extend(blocks("standard", [row for i, row in enumerate(args) if i not in focus]))
    assert sum(5 if mode == "real-focus" else len(args) for mode, args in pilots) == 268
    assert sum(len(args) for _, args in whole_q) == 483
    assert sum(len(args) for _, args in whole_e) == 1137
    return pilots, whole_q, whole_e


def blocks(mode, args, size=4):
    return [(mode, args[i:i + size]) for i in range(0, len(args), size)]


def records(tables, sample, fold, arm, frame, stage, names, dt, start, quality, geometry=None, reads=None):
    key = dict(embryo=sample, fold=fold, method=arm, frame=frame, n_cells=len(names),
               band=old.band(len(names)), stage=stage, roster=";".join(names.values()))
    tables["frame_status"].append(key | dict(minutes=dt, seconds=perf_counter() - start) | quality)
    if geometry is not None:
        # Hard failures remain in the distributions whenever there is a measurement.
        old.v4run.obs_records(tables, {k: v for k, v in key.items() if k != "roster"},
                              geometry, reads, True)


def panel(labels, names, axis_index):
    lookup = np.zeros(max(names) + 1, dtype=np.uint8)
    for code, name in names.items():
        lookup[code] = TREE_NAMES.index(name) + 1
    return lookup[labels[:, :, axis_index]].T


def save_label(payload, frame, dt, low, labels, names):
    buffer = BytesIO()
    np.save(buffer, labels.astype(np.uint8, copy=False), allow_pickle=False)
    key = f"frame_{frame:+05d}.npy"
    payload["labels"].append((key, zlib.compress(buffer.getvalue(), level=3),
                             dict(frame=int(frame), time_minutes=float(dt),
                                  origin_voxel=np.asarray(low).tolist(), file=key,
                                  shape=list(labels.shape), roster=list(names.values()))))


def measure_standard(tables, e, k, t, stage, data, tensor, age, dt, row, arm,
                     donor_shares=None, donor=None):
    started = perf_counter()
    body, shell = data.body, data.shell
    method = arm or "Q均"
    active = np.flatnonzero(body.active[row])
    names = dict(enumerate((data.names[i] for i in active), 1))
    roster = list(names.values())
    offset_frame = t - data.offset
    kages = {(t, data.names[i]): (offset_frame - data.onsets[i]) * dt if i in data.onsets else np.nan
             for i in active}
    metric = old.v5run.frame_parameters(t, old.band(len(roster)), roster,
                                       (tensor, {}, age, {t: np.eye(3)}, np.ones(3), kages), True)[1]
    xyz = body.position[row, active]
    shares = body.share[row, active] if donor_shares is None else donor_shares
    minutes = offset_frame * dt
    adjustment = dict(donor=donor)
    try:
        mask, low, adjusted = level1c.shell_mask(shell, minutes, np.zeros(3), np.eye(3),
                                                xyz, shares, metric, old.rc.GRID)
        core = np.zeros_like(mask)
        targets = old.integer_targets(shares, int(mask.sum()))
        _, _, labels, quality = old.v5run.partitions(mask, xyz - low * old.rc.GRID,
                                                      targets, metric, names, mask, core)
        inside = paired.inside_mask(mask, xyz, low)
        quality |= old.corrected_quality(labels, names, mask, core, quality)
        quality |= dict(all_sites_inside=bool(inside.all()), outside=";".join(np.asarray(roster)[~inside]),
                        adjusted_voxels=adjusted)
        geometry = old.rc.observe(labels, names, tuple(low), mask, core, use_reads=())
        reads = old.v4.face_readouts(labels, names, mask)
    except (ValueError, FloatingPointError) as err:
        records(tables, e, k, method, t, stage, names, minutes, started,
                adjustment | dict(corrected_ok=False, hard_ok=False, failures=type(err).__name__ + ": " + str(err)))
        return
    if (e == "F1-065" and method == "E") or (e == "Sample08" and method == "Q均"):
        stages = {round2.stage_row(body, s): s for s in level1.STAGES}
        if row in stages:
            tables["panels"].append((e, stages[row], panel(labels, names, -low[2]), low[:2]))
        if method == "E":
            save_label(tables, t, minutes, low, labels, names)
    records(tables, e, k, method, t, stage, names, minutes, started, quality | adjustment, geometry, reads)


def measure_native(tables, e, k, t, stage, data, task, payload, dt, row, donor, share):
    dt_frame = (t - data.offset) * dt
    input_time = perf_counter()
    item = paired.frame_input(task, t, payload, data.shell, data.offset, dt)
    shared_seconds = perf_counter() - input_time
    ref = old.honest_topology(item.truth, item.names, item.native, item.core)
    if e == "Sample08":
        center_z = int(round(item.center[2] / old.rc.GRID))
        tables["panels"].append(("truth", stage, panel(item.truth, item.names, center_z),
                                 np.asarray(item.origin[:2]) - np.rint(item.center[:2] / old.rc.GRID)))
    for arm in ("N折", "Q帧", "Q均原"):
        started = perf_counter()
        try:
            if arm == "N折":
                mask, low, adjusted = item.native, np.zeros(3, dtype=int), 0
            else:
                q = item
                if arm == "Q均原":
                    q = replace(item, base=data.shell, volume=round2.q_scale(data.shell.log_volume_ratio)[0])
                mask, low, adjusted = paired.raster(q)
            core = np.zeros_like(mask)
            targets = old.scaled_targets(item.masses, int(mask.sum()))
            _, _, labels, quality = old.v5run.partitions(mask, item.sites - low * old.rc.GRID,
                                                         targets, item.metric, item.names, mask, core)
            quality |= old.corrected_quality(labels, item.names, mask, core, quality, ref)
            inside = paired.inside_mask(mask, item.sites, low)
            quality |= dict(all_sites_inside=bool(inside.all()),
                            outside=";".join(np.asarray(list(item.names.values()))[~inside]),
                            adjusted_voxels=adjusted)
            origin = tuple(np.asarray(item.origin) + low)
            geometry = old.rc.observe(labels, item.names, origin, mask, core, use_reads=())
            reads = old.v4.face_readouts(labels, item.names, mask)
        except (ValueError, FloatingPointError) as err:
            quality = dict(corrected_ok=False, hard_ok=False, failures=type(err).__name__ + ": " + str(err))
            geometry, reads = None, None
        records(tables, e, k, arm, t, stage, item.names, dt_frame, started - shared_seconds / 3,
                quality, geometry, reads)
    tensor, _, age, *_ = payload
    args = (e, k, t, stage, data, tensor, age, dt, row)
    measure_standard(tables, *args, None)
    measure_standard(tables, *args, "Q均换份额", share, donor)


def execute_job(job):
    mode, args = job
    tables = defaultdict(list)
    if mode == "real-focus":
        measure_native(tables, *args)
    else:
        for row in args:
            measure_standard(tables, *row)
    return dict(tables), os.getpid(), prior.rss_bytes()


def execute_child(job, due):
    with within(due):
        return execute_job(job)


FRAME_COLUMNS = ("embryo", "fold", "method", "frame", "n_cells", "band", "stage", "roster",
                 "minutes", "seconds", "hard_ok", "corrected_ok", "failures", "all_sites_inside",
                 "outside", "adjusted_voxels", "donor", *old.v2run.PASS_FIELDS, "solver_max")
FRAME_COLUMNS = list(dict.fromkeys(FRAME_COLUMNS))


def file_budget(out):
    size = sum(path.stat().st_size for path in out.iterdir() if path.is_file())
    if size > 50_000_000:
        raise RuntimeError(f"round-two artifacts exceeded the 50 MB budget ({size} bytes)")
    return size


class RunWriter:
    """Append evidence as jobs finish and keep display slices in memory."""
    def __init__(self, out, memory):
        self.out = out
        self.memory = memory
        self.peaks = {}
        self.panels = {}
        self.labels = []
        self.frames = []
        self.archive = ZipFile(out / "example_E65.zip", "x", compression=ZIP_DEFLATED, compresslevel=3)

    def finalize(self):
        try:
            self.archive.writestr("manifest.json", json.dumps(
                dict(fold=1, method="E", sample=65, grid_um=old.rc.GRID,
                     axes="xyz", label_zero="background", frames=sorted(self.labels, key=lambda x: x["frame"])),
                ensure_ascii=False, indent=2))
        finally:
            self.archive.close()
        if (self.out / "example_E65.zip").stat().st_size > 10_000_000:
            raise RuntimeError("label sequence exceeded the registered 10 MB budget")

    def append(self, result):
        tables, pid, peak = result
        self.peaks[pid] = max(peak, self.peaks.get(pid, 0))
        self.peaks[os.getpid()] = max(prior.rss_bytes(), self.peaks.get(os.getpid(), 0))
        if sum(self.peaks.values()) > self.memory:
            raise RuntimeError(f"conservative summed peak RSS exceeds {self.memory} bytes: {self.peaks}")
        for sample, stage, image, low in tables.pop("panels", []):
            self.panels[sample, stage] = (image, low)
        for key, encoded, info in tables.pop("labels", []):
            self.archive.writestr(key, zlib.decompress(encoded))
            self.labels.append(info)
        self.frames.extend(tables["frame_status"])
        for name, rows in tables.items():
            data = pd.DataFrame(rows)
            if name == "frame_status":
                data = data.reindex(columns=FRAME_COLUMNS)
            if name != "observations":
                old.append_csv(self.out, name, data, fmt="%.10g")

    def phase(self, pool, jobs, due, name):
        begin = perf_counter()
        before = len(self.frames)
        pending = set()
        work = iter(jobs)
        for job in islice(work, 2):
            pending.add(pool.submit(execute_child, job, due))
        for job in work:
            self.append(execute_job(job))
            done = {f for f in pending if f.done()}
            for future in done:
                self.append(future.result())
            pending -= done
            for reserved in islice(work, 2 - len(pending)):
                pending.add(pool.submit(execute_child, reserved, due))
            if (len(self.frames) - before) // 24 > getattr(self, "bucket", -1):
                self.bucket = (len(self.frames) - before) // 24
                print(f"{name}: {len(self.frames) - before} frames, {perf_counter() - begin:.1f}s", flush=True)
        for f in as_completed(pending):
            self.append(f.result())
        self.bucket = -1
        elapsed = perf_counter() - begin
        print(f"{name} complete: {len(self.frames) - before} frames, {elapsed:.1f}s", flush=True)
        file_budget(self.out)
        return elapsed


MAC_CJK_FONTS = (Path("/System/Library/Fonts/PingFang.ttc"),
                 Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                 Path("/System/Library/Fonts/Supplemental/Songti.ttc"))


def render_example(writer, project):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.colors import ListedColormap

    # The native focus jobs already read the 14- and 24-cell segmentation.
    task = old.prepare(project)["Sample08"]
    for stage in (4, 8):
        t = min(t for t, r in task[0].items() if r["n_cells"] >= stage)
        _, _, labels, names, origin, moments, _, _, _, _ = old.v4run.native_frame(task, t)
        center, _, _ = old.v4run.v2.shell_axes(moments)
        shift = np.rint(center / old.rc.GRID).astype(int)
        writer.panels["truth", stage] = panel(labels, names, shift[2]), np.asarray(origin[:2]) - shift[:2]
    font_path = next(path for path in MAC_CJK_FONTS if path.is_file())
    font = font_manager.FontProperties(fname=font_path)
    colors = ListedColormap([(1, 1, 1, 1), *plt.colormaps["turbo"](np.linspace(.05, .95, len(TREE_NAMES)))])
    fig, axes = plt.subplots(3, 4, figsize=(10, 6), layout="constrained")
    extent = []
    for image, low in writer.panels.values():
        extent.append(np.r_[low - .5, low - .5 + np.asarray(image.shape[::-1])] * old.rc.GRID)
    lower, upper = np.min(extent, axis=0)[:2], np.max(extent, axis=0)[2:]
    for row, sample in enumerate(("F1-065", "Sample08", "truth")):
        for col, stage in enumerate(level1.STAGES):
            ax = axes[row, col]
            ax.set(xticks=[], yticks=[], xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal")
            if (sample, stage) in writer.panels:
                image, low = writer.panels[sample, stage]
                left, bottom = (low - .5) * old.rc.GRID
                dy, dx = np.asarray(image.shape) * old.rc.GRID
                ax.imshow(image, origin="lower", extent=(left, left + dx, bottom, bottom + dy),
                          cmap=colors, vmin=0, vmax=len(TREE_NAMES), interpolation="nearest")
            else:
                ax.text(.5, .5, "无可用切面", transform=ax.transAxes, ha="center", fontproperties=font)
            if row == 0:
                ax.set_title(f"{stage} 细胞", fontproperties=font)
            if col == 0:
                label = ("折 1 · E65", "Sample08 · Q均", "Sample08 · 分割真值")[row]
                ax.set_ylabel(label, fontproperties=font)
    fig.suptitle("示例，未挑选，不参加判定", fontproperties=font)
    path = writer.out / "example_sections.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    assert path.stat().st_size <= 2_000_000


def decode(project, out, due, reference, replay):
    global TREE_NAMES
    TREE_NAMES = replay[0].names
    focus, whole_q, whole_e = workloads(project, reference, replay)
    writer = RunWriter(out, prior.memory_limit() // 2)
    pool = ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork"))
    complete = False
    try:
        duration = writer.phase(pool, focus, due, "two-stage")
        assert len(writer.frames) == 268
        timings = pd.DataFrame(writer.frames)
        # Full Q and E use the same decoder. Calibrate its two measured stages
        # against the whole critical-path wall clock, before any score is read.
        cost = timings[timings.method.isin(["Q均", "E"])].groupby("n_cells").seconds.mean()
        n_cells = [int(row[4].body.active[row[8]].sum()) for _, batch in whole_q + whole_e for row in batch]
        stage_costs = np.interp(n_cells, [14, 24], [cost[14], cost[24]])
        throughput = duration / timings.seconds.sum()
        projected = DEADLINE - (due - time()) + float(throughput * stage_costs.sum()) + 120
        limit = 70 if projected > 165 * 60 else 72
        old.write_json(out / "budget.json", dict(pilot_wall_seconds=duration, average_qe_seconds=cost.to_dict(),
                       projected_total_seconds=projected, chosen_last_id=limit, workers=3,
                       memory_limit=writer.memory, reserved_summary_seconds=120))
        if limit == 70:
            whole_e = [job for job in whole_e if int(job[1][0][0].split("-")[1]) <= limit]
        writer.phase(pool, whole_q, due, "Q mean whole")
        writer.phase(pool, whole_e, due, "E whole")
        assert len(writer.frames) == 268 + 483 + sum(len(rows) for _, rows in whole_e)
        render_example(writer, project)
        complete = True
    finally:
        pool.shutdown(wait=complete, cancel_futures=True)
        writer.finalize()
        old.write_json(out / "decode_status.json", dict(complete=complete, frames=len(writer.frames),
                       labels=len(writer.labels), peak_rss_by_pid=writer.peaks, bytes=file_budget(out)))


STAIR_TWO = ("truth", "N折", "Q帧", "Q均原", "Q均", "E")
STAIR_WHOLE = ("truth", "N旧", "Q均", "E")
WHOLE_FAMILIES = ("contact", "shape", "temporal", "embryo")
TWO_FAMILIES = ("contact", "shape")
FAMILY_LABEL = dict(contact="接触", shape="形状", temporal="相邻变化", embryo="胚级",
                    sphericity="球度", elongation="伸长", occurrence="接触出现率",
                    conditional_area="有接触时面积", nearest="近邻间距")
SOURCE_LABEL = {None: "分不清", ("truth", "N折"): "第二级解码", ("truth", "N旧"): "第二级解码",
                ("N折", "Q帧"): "壳", ("Q帧", "Q均原"): "尺度简化",
                ("Q均原", "Q均"): "姿态和网格", ("N旧", "Q均"): "壳及流程合计",
                ("Q均", "E"): "骨架"}
METHOD_LABEL = {"truth": "Y", "B+": "B⁺"}


def two_tables(frames, shapes, reference, contacts, budget):
    manifest, rosters, _, areas = reference
    absolute = stage_rows(manifest, "frame")
    focus = frames[frames.stage.notna() & allowed(frames, budget)]
    shape_map = shapes[shapes.stage.notna()].set_index(["method", "embryo", "frame", "cell"])
    c_map = contact_networks(contacts[contacts.stage.notna()], ("method", "embryo"))
    readable = set(shape_map.index.droplevel("cell"))
    rows = [dict(method="truth", fold=FOLD[e], embryo=e, frame=absolute[e, stage],
                 stage=stage, roster=";".join(sorted(rosters[e][absolute[e, stage]])))
            for e in HELD for stage in STAGES]
    rows += focus[["method", "fold", "embryo", "frame", "stage", "roster"]].to_dict("records")
    contact_rows, shape_rows = [], []
    for row in rows:
        method, e, frame = (row[k] for k in ("method", "embryo", "frame"))
        names = row.pop("roster").split(";")
        row["stage"] = int(row["stage"])
        source = areas.get(("truth", e), {}) if method == "truth" else c_map.get((method, e), {})
        net = {mode: source.get(mode, {}).get(frame, {}) for mode in MODES}
        # A failed frame with no observation has missing coordinates, including areas.
        known = method == "truth" or (method, e, frame) in readable
        for a, b in round2.pairs(names):
            values = {mode: net[mode].get((a, b), 0.) if known else np.nan for mode in MODES}
            contact_rows.append(row | dict(a=a, b=b, present=values["orthogonal"] >= old.rc.THRESHOLD
                                           if known else np.nan) | values)
        for cell in names:
            key = (method, e, frame, cell)
            values = (shape_map.loc[key, ["sphericity", "elongation"]].to_dict()
                      if key in shape_map.index else dict(sphericity=np.nan, elongation=np.nan))
            shape_rows.append(row | dict(cell=cell) | values)
    return pd.DataFrame(contact_rows), pd.DataFrame(shape_rows)


def allowed(table, budget):
    code = table.embryo.str.extract(r"^F\d-(\d+)$", expand=False).astype(float)
    return code.isna() | code.le(budget)


def two_vectors(contacts, shapes, family, mode):
    left = contacts.assign(feature=contacts[["stage", "a", "b"]].astype(str).agg("|".join, axis=1))
    right = shapes.assign(prefix=shapes[["stage", "cell"]].astype(str).agg("|".join, axis=1))
    if family in ("contact", "occurrence", "conditional_area"):
        column = "present" if family == "occurrence" else mode
        values = left[column].astype(float)
        if family == "conditional_area":
            values = values.where(left.present.astype("boolean").fillna(False))
        table = left.assign(value=values if family != "contact" else values / 100)
    else:
        fields = ("sphericity", "elongation") if family == "shape" else (family,)
        table = right.melt(id_vars=["embryo", "method", "prefix"], value_vars=fields,
                          var_name="field")
        table["feature"] = table.prefix + "|" + table.field
        table["value"] /= table.field.map({"sphericity": .1, "elongation": .5})
    return {method: g.pivot(index="embryo", columns="feature", values="value")
            for method, g in table.groupby("method")}


def whole_inputs(frames, contacts, shapes, net_frames, reference, tree, limit):
    manifest, truth_rosters, parents, original = reference
    whole = frames[frames.method.isin(("Q均", "E")) & allowed(frames, limit)]
    rosters = {e: {r.frame: frozenset(r.roster.split(";")) for r in g.itertuples()}
               for e, g in whole.groupby("embryo")}
    lineage = {tree.names[i]: tree.names[j] for i, j in tree.parents.items()}
    assert all(whole[whole.method.eq("Q均")].groupby("embryo").size().reindex(HELD) ==
               manifest.groupby("embryo").size().reindex(HELD))
    assert all(rosters[e] == truth_rosters[e] for e in HELD)
    parsed = contact_networks(contacts[contacts.method.isin(("Q均", "E")) &
                                       allowed(contacts, limit)], ("method", "embryo"))
    times, lag, areas = [], [], {}
    for (method, e), block in whole.groupby(["method", "embryo"]):
        area = parsed.get((method, e), {mode: {} for mode in MODES})
        roster = rosters[e]
        pars = parents[e] if e in parents else lineage
        readable = set(net_frames.loc[(net_frames.method.eq(method)) & (net_frames.embryo.eq(e)), "frame"])
        time_roster = {t: names for t, names in roster.items() if t in readable}
        times.append(dict(method=method, embryo=e, fold=int(block.fold.iat[0])) |
                     round2.time_metrics(time_roster, area["normal"], area["orthogonal"], pars))
        for r in block.itertuples():
            t = r.frame
            if t in readable:
                areas[e, t, method] = {mode: area[mode].get(t, {}) for mode in MODES}
            if t not in readable or t + 1 not in readable:
                continue
            mapping = old.v4run.v2.root_mapping(roster[t], roster[t + 1], pars)
            assert mapping is not None, (e, t)
            for mode in MODES:
                a, b = (area[mode].get(t + lag, {}) for lag in (0, 1))
                lag.append(dict(method=method, embryo=e, band=r.band, readout=mode, lag=1) |
                           old.v4.network(a, old.v4.collapse(b, mapping), roster[t]))
    truth_stage = manifest[["embryo", "frame", "band", "roster"]].assign(method="truth")
    arms = whole[["embryo", "frame", "band", "roster", "method"]]
    q_e = old.v4run.features(arms, net_frames[net_frames.method.isin(("Q均", "E")) & allowed(net_frames, limit)],
                             shapes[shapes.method.isin(("Q均", "E")) & allowed(shapes, limit)],
                             pd.DataFrame(lag), areas)
    for (method, e), area in original.items():
        if method == "truth":
            areas.update({(e, t, method): {mode: area[mode].get(t, {}) for mode in MODES}
                          for t in rosters[e]})
    return q_e, times, pd.concat([truth_stage, arms], ignore_index=True), areas


def whole_contact_components(manifest, areas, coords, mode):
    rows = []
    keep = set(coords)
    for (e, m, band), g in manifest.groupby(["embryo", "method", "band"]):
        counts, seen, sums = Counter(), Counter(), Counter()
        for r in g.itertuples():
            if (e, r.frame, m) not in areas:
                continue
            counts.update(round2.pairs(r.roster.split(";")))
            area = areas[e, r.frame, m]
            seen.update(area["orthogonal"].keys())
            sums.update(area[mode])
        for (a, b), n in counts.items():
            feature = f"{band}|{a}|{b}"
            if feature in keep:
                rows.append(dict(embryo=e, method=m, feature=feature,
                                 occurrence=seen[a, b] / n,
                                 conditional_area=round2.ratio(sums[a, b], seen[a, b])))
    frame = pd.DataFrame(rows)
    return {field: {m: g.pivot(index="embryo", columns="feature", values=field)
                    for m, g in frame.groupby("method")} for field in ("occurrence", "conditional_area")}


def ids_by_fold(last_id):
    return {k: ([e for e in HELD if FOLD[e] == k],
                [f"F{k}-{n:03d}" for n in NUMBERS if n <= last_id]) for k in range(1, 5)}


def stack_metric(table, ids, names):
    return table.reindex(index=ids, columns=names).to_numpy(dtype=float)


def stat_pair(x, y, paired):
    return np.array((round2.distance(x, y, paired=paired), *round2.bias_spread(x, y)))


def distribute(vectors, coords, last_id, stair, context, outputs, rng_plan):
    by_fold = ids_by_fold(last_id)
    actual, deleted = [], []
    methods = [name for name in (*stair, "Q均换份额", "B+") if name in vectors]
    for method in methods:
        want = [e for y, g in by_fold.values() for e in (g if method in ("E", "B+") else y)]
        x = vectors[method].reindex(index=want, columns=coords)
        rows, cols = np.nonzero(x.isna().to_numpy())
        outputs["missing_coordinates"].extend(context | dict(method=method, embryo=x.index[i], feature=coords[j])
                                               for i, j in zip(rows, cols, strict=True))
    groups = {}
    for fold, (true, sim) in by_fold.items():
        groups[fold] = {m: stack_metric(vectors[m], sim if m in ("E", "B+") else true, coords)
                        for m in methods}
        actual.append({m: stat_pair(x, groups[fold]["truth"], m not in ("E", "B+"))
                       for m, x in groups[fold].items()})
        outputs["fold_scores"].extend(context | dict(fold=fold, method=m) | score_row(value)
                                      for m, value in actual[-1].items())
    observed = {m: np.mean([fold[m] for fold in actual], axis=0) for m in methods}
    outputs["fold_scores"].extend(context | dict(fold=0, method=m) | score_row(value)
                                  for m, value in observed.items())
    for drop in HELD:
        fold = FOLD[drop]
        true, _ = by_fold[fold]
        indices = [i for i, e in enumerate(true) if e != drop]
        target = groups[fold]["truth"][indices]
        estimates = {m: stat_pair(x if m in ("E", "B+") else x[indices], target, m not in ("E", "B+"))
                     for m, x in groups[fold].items()}
        mean = {m: np.mean([estimates[m] if j == fold else actual[j - 1][m]
                             for j in by_fold], axis=0) for m in methods}
        deleted.append(mean)
        outputs["delete_one"].extend(context | dict(dropped=drop, fold=fold, method=m) | score_row(v)
                                     for m, v in mean.items())
    boot_index, noise_index = rng_plan
    if not {"Q均", "E"} <= groups[1].keys():
        return observed, None
    boot, noise = [], []
    for draw in range(len(noise_index)):
        value = []
        for k, (_, sim) in by_fold.items():
            donors = noise_index[draw][k]
            x = stack_metric(vectors["Q均"], donors, coords)
            value.append(stat_pair(x, groups[k]["truth"], False) - actual[k - 1]["Q均"])
        noise.append(np.mean(value, axis=0))
        outputs["resampling"].append(context | dict(kind="other_Q", draw=draw + 1, method="Q均→E") |
                                     score_row(noise[-1]))
    simulated = [method for method in ("E", "B+") if method in methods]
    for draw in range(len(boot_index)):
        for method in simulated:
            samples = []
            for k, (_, _) in by_fold.items():
                x = groups[k][method][boot_index[draw][k]]
                samples.append(stat_pair(x, groups[k]["truth"], False))
            mean = np.mean(samples, axis=0)
            if method == "E":
                boot.append(mean - observed["Q均"])
            outputs["resampling"].append(context | dict(kind="bootstrap", draw=draw + 1, method=method) |
                                         score_row(mean))
    steps = []
    for fold, score in enumerate([*actual, observed], 1):
        steps.append([score[m][0] for m in stair])
    gains = np.diff(np.asarray(steps), axis=1)
    gain_deleted = np.diff(np.array([[g[m][0] for m in stair] for g in deleted]), axis=1)
    noise_ci = np.quantile(noise, [.025, .975], axis=0)
    boot_ci = np.quantile(boot, [.025, .975], axis=0)
    source = round2.primary_source(gains[:4], gain_deleted, noise_ci[:, 0])
    for k, gain in zip((1, 2, 3, 4, 0), gains, strict=True):
        outputs["increments"].extend(context | dict(fold=k, from_arm=a, to_arm=b, delta=value)
                                     for a, b, value in zip(stair, stair[1:], gain))
    for drop, gain in zip(HELD, gain_deleted, strict=True):
        outputs["delete_one_increments"].extend(context | dict(dropped=drop, from_arm=a, to_arm=b, delta=value)
                                                for a, b, value in zip(stair, stair[1:], gain))
    step = gains[-1, -1]
    relation = ("不可判" if not np.isfinite(step + noise_ci[:, 0].sum()) else
                "高于底线" if step > noise_ci[1, 0] else
                "低于底线" if step < noise_ci[0, 0] else "在底线内")
    result = context | dict(source=SOURCE_LABEL[None if source is None else (stair[source], stair[source + 1])],
                           skeleton_delta=step, noise_low=noise_ci[0, 0], noise_high=noise_ci[1, 0],
                           bias_noise_low=noise_ci[0, 1], bias_noise_high=noise_ci[1, 1],
                           boot_low=boot_ci[0, 0], boot_high=boot_ci[1, 0],
                           delete_low=np.min(gain_deleted[:, -1]), delete_high=np.max(gain_deleted[:, -1]),
                           relation=relation,
                           cancellation=round2.cancellation(observed["E"][2], observed["Q均"][2],
                               observed["E"][1], observed["Q均"][1], noise_ci[1, 1]))
    for i, (a, b) in enumerate(zip(stair, stair[1:])):
        outputs["increment_ranges"].append(context | dict(from_arm=a, to_arm=b,
            delta=gains[-1, i], folds_positive=int(np.sum(gains[:4, i] > 0)),
            delete_low=np.min(gain_deleted[:, i]), delete_high=np.max(gain_deleted[:, i])))
    return observed, result


def score_row(values):
    return dict(zip(("D", "bias", "spread"), values, strict=True))


def draws(last_id):
    groups = ids_by_fold(last_id)
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(2)
    boot = [{k: rng1.integers(len(sim), size=len(sim)) for k, (_, sim) in groups.items()}
            for _ in range(1000)]
    noise = [{k: rng2.choice([e for e in HELD if FOLD[e] != k], 8, replace=False)
              for k in groups} for _ in range(500)]
    return boot, noise


def components(vectors, metrics, last_id, context):
    rows = []
    for metric in metrics:
        tables = vectors[metric]
        names = list(tables["truth"].columns)
        for k, (held, simulated) in ids_by_fold(last_id).items():
            y = stack_metric(tables["truth"], held, names)
            for arm, table in tables.items():
                x = stack_metric(table, simulated if arm in ("E", "B+") else held, names)
                finite_x, finite_y = np.isfinite(x), np.isfinite(y)
                n_x, n_y = finite_x.sum(axis=0), finite_y.sum(axis=0)
                both = (n_x >= 2) & (n_y >= 2)
                if not both.any():
                    bias = spread = np.nan
                else:
                    m_x = np.nanmean(x[:, both], axis=0)
                    m_y = np.nanmean(y[:, both], axis=0)
                    vy = np.nanvar(y[:, both], axis=0, ddof=1).mean()
                    bias = np.sqrt(np.mean((m_x - m_y) ** 2) / vy) if vy > 0 else np.nan
                    vx = np.nanvar(x[:, both], axis=0, ddof=1).mean()
                    spread = np.sqrt(vx / vy) if vy > 0 else np.nan
                rows.append(context | dict(fold=k, method=arm, metric=metric, bias=bias, spread=spread,
                                           coordinates=int(both.sum())))
    return rows


def conserved(contacts):
    rows = []
    y = contacts[contacts.method.eq("truth")]
    for (stage, fold), g in contacts.groupby(["stage", "fold"]):
        train = y[y.stage.eq(stage) & y.fold.ne(fold)]
        frequencies = train.groupby(["a", "b"]).present.mean()
        always = set(frequencies.index[frequencies.eq(1)])
        never = set(frequencies.index[frequencies.eq(0)])
        for (method, e), observation in g.groupby(["method", "embryo"]):
            if observation.present.isna().any():
                rows.append(dict(stage=stage, fold=fold, method=method, embryo=e, available=False,
                                 missing=np.nan, always=len(always), new=np.nan, never=len(never)))
                continue
            edges = set(observation[observation.present.astype(bool)][["a", "b"]].itertuples(index=False, name=None))
            rows.append(dict(stage=stage, fold=fold, method=method, embryo=e, available=True,
                             missing=len(always - edges), always=len(always), new=len(never & edges), never=len(never)))
    return rows


def variance_effect(b, e, y):
    delta = e - b
    ds = delta - delta.mean(axis=0)
    bs = b - b.mean(axis=0)
    v_delta = delta.var(axis=0, ddof=1)
    covariance_twice = 2 * np.sum(ds * bs, axis=0) / (len(b) - 1)
    observed = e.var(axis=0, ddof=1) - b.var(axis=0, ddof=1)
    real = y.var(axis=0, ddof=1)
    assert np.allclose(v_delta + covariance_twice, observed, rtol=1e-9, atol=1e-9, equal_nan=True)
    return np.mean(delta ** 2, axis=0), real, v_delta, covariance_twice, observed


def paired_effect(contact, shape, last_id, replay, bootstrap):
    tree, truth, _, bodies, _ = replay
    detail, aggregate, resampled = [], [], []
    for stage in STAGES:
        for read, metric, vectors in (
            ("normal", "contact", two_vectors(contact[contact.stage.eq(stage)],
                                              shape[shape.stage.eq(stage)], "contact", "normal")),
            ("orthogonal", "contact", two_vectors(contact[contact.stage.eq(stage)],
                                                  shape[shape.stage.eq(stage)], "contact", "orthogonal")),
            ("shared", "sphericity", two_vectors(contact[contact.stage.eq(stage)],
                                                shape[shape.stage.eq(stage)], "sphericity", "normal")),
            ("shared", "nearest", None),
        ):
            sample_folds = []
            for k, (held, simulation) in ids_by_fold(last_id).items():
                if metric == "nearest":
                    train, _ = paired.cohort(k, truth[k])
                    pairs = level1c.near_pairs(np.stack([level1c.stage_points(truth[k][e], stage) for e in train]))
                    names = [f"{tree.names[a]}|{tree.names[b]}" for a, b in pairs]
                    b, e = (level1c.pair_distances(np.stack([
                        level1c.stage_points(bodies[k, int(name.split("-")[1])][m][0], stage)
                        for name in simulation]), pairs) for m in ("B+", "E"))
                    y = level1c.pair_distances(np.stack([level1c.stage_points(truth[k][name], stage)
                                                        for name in held]), pairs)
                else:
                    names = list(vectors["truth"].columns)
                    b, e = (stack_metric(vectors[m], simulation, names) for m in ("B+", "E"))
                    y = stack_metric(vectors["truth"], held, names)
                    scale = 100 if metric == "contact" else .1
                    b, e, y = b * scale, e * scale, y * scale
                fields = ("delta_square", "truth_variance", "delta_variance", "twice_covariance", "variance_diff")
                result = variance_effect(b, e, y)
                base = dict(stage=stage, readout=read, metric=metric, fold=k,
                            pairs=len(names), sample_count=len(simulation))
                detail.extend(base | dict(feature=name) | dict(zip(fields, values, strict=True))
                              for name, values in zip(names, zip(*result, strict=True), strict=True))
                pooled = dict(zip(fields, map(np.mean, result), strict=True))
                v = pooled["truth_variance"]
                aggregate.append(base | pooled | dict(
                    rms_delta_over_truth_sd=np.sqrt(round2.ratio(pooled["delta_square"], v)),
                    spread_B=np.sqrt(round2.ratio(b.var(axis=0, ddof=1).mean(), v)),
                    spread_E=np.sqrt(round2.ratio(e.var(axis=0, ddof=1).mean(), v))))
                ids = np.stack([draw[k] for draw in bootstrap])
                bx, ex = b[ids], e[ids]
                dx = ex - bx
                vd = np.var(dx, axis=1, ddof=1).mean(axis=1)
                vb = np.var(bx, axis=1, ddof=1).mean(axis=1)
                ve = np.var(ex, axis=1, ddof=1).mean(axis=1)
                scaled = np.sqrt(np.mean(dx ** 2, axis=(1, 2)) / v)
                sample_folds.append(np.column_stack((scaled, vd, ve - vb - vd, ve - vb,
                                                      np.sqrt(vb / v), np.sqrt(ve / v))))
            estimates = np.mean(sample_folds, axis=0)
            names = ("rms_delta_over_truth_sd", "delta_variance", "twice_covariance", "variance_diff",
                     "spread_B", "spread_E")
            resampled.extend(dict(stage=stage, readout=read, metric=metric, draw=i) |
                             dict(zip(names, row, strict=True)) for i, row in enumerate(estimates, 1))
    return detail, aggregate, resampled


def swap_results(contact, shape, last_id):
    rows = []
    for stage in STAGES:
        c, s = contact[contact.stage.eq(stage)], shape[shape.stage.eq(stage)]
        for metric, read in (("contact", "normal"), ("contact", "orthogonal"), ("sphericity", "shared")):
            vectors = two_vectors(c, s, metric, read)
            names = list(vectors["truth"].columns)
            fixed = []
            for k, (held, _) in ids_by_fold(last_id).items():
                y = stack_metric(vectors["truth"], held, names)
                q, swap = (stack_metric(vectors[m], held, names) for m in ("Q均", "Q均换份额"))
                q_spread, swap_spread = (round2.bias_spread(x, y)[1] for x in (q, swap))
                fixed.append((q_spread, swap_spread))
                rows.append(dict(stage=stage, metric=metric, readout=read, fold=k,
                                 Q=q_spread, swap=swap_spread, ratio=swap_spread / q_spread))
            q_spread, swap_spread = np.mean(fixed, axis=0)
            rows.append(dict(stage=stage, metric=metric, readout=read, fold=0,
                             Q=q_spread, swap=swap_spread, ratio=swap_spread / q_spread))
    return rows


def old_native_difference(contact, shape):
    old_points = load(R1, "level2_points").query("method == 'N_T'")
    total = contact[contact.method.eq("N折")].groupby(["embryo", "frame", "stage"])[list(MODES)].sum()
    total = total.reset_index().melt(id_vars=["embryo", "frame", "stage"], var_name="readout", value_name="area_new")
    sphere = shape[shape.method.isin(("truth", "N折"))].pivot(
        index=["embryo", "frame", "cell"], columns="method", values="sphericity")
    sphere = (sphere["N折"] - sphere["truth"]).abs().groupby(["embryo", "frame"]).median()
    pair = total.merge(old_points[["embryo", "frame", "readout", "pred_total", "sphericity"]],
                       on=["embryo", "frame", "readout"], how="left", validate="one_to_one")
    pair = pair.join(sphere.rename("sphericity_error_new"), on=["embryo", "frame"])
    return pair.rename(columns={"pred_total": "area_old", "sphericity": "sphericity_error_old"}).assign(
        area_delta=lambda d: d.area_new - d.area_old,
        sphericity_error_delta=lambda d: d.sphericity_error_new - d.sphericity_error_old)


def summarize(project, out):
    reference = read_reference(project)
    plan = json.loads((out / "budget.json").read_text())
    limit = plan["chosen_last_id"]
    frames, contact, shape, net_frames = (load(out, key, low_memory=False)
                                         for key in ("frame_status", "contacts", "shapes", "net_frames"))
    assert not frames.duplicated(["embryo", "frame", "method"]).any()
    truth_shape = load(V5, "shapes").query("method == 'truth'")
    manifest = reference[0]
    stage = pd.DataFrame([dict(embryo=e, stage=s, frame=t) for (e, s), t in stage_rows(manifest, "frame").items()])
    truth_shape = truth_shape.merge(stage, on=["embryo", "frame"], validate="many_to_one")
    two_contact, two_shape = two_tables(frames, pd.concat([truth_shape, shape], ignore_index=True),
                                      reference, contact, limit)
    write(out, "two_contacts", two_contact)
    write(out, "two_shapes", two_shape)
    tree, truth, templates, bodies, absolute = generation(project, reference, out, save=False)[0]
    replay = tree, truth, templates, bodies, absolute
    focus = frames.stage.notna()
    if focus.sum() != 268:
        raise ValueError("first phase did not finish all registered frames")
    e_frames = frames[frames.method.eq("E") & allowed(frames, limit)]
    e_fails = (~e_frames.corrected_ok.eq(True)).sum()
    eligible = len(e_frames) and e_fails / len(e_frames) <= .01
    expected = {f"F{k}-{n:03d}": len(arms["E"][0].frames)
                for (k, n), arms in bodies.items() if n <= limit}
    whole_done = (frames.method.eq("Q均").sum() == 511 and
                  e_frames.groupby("embryo").size().to_dict() == expected)
    historical = load(R1C, "features_level2", low_memory=False)
    frozen = load(V5, "frozen_coordinates")
    historical = historical[historical.method.isin(("truth", "N_T"))].replace({"method": {"N_T": "N旧"}})
    result = defaultdict(list)
    times = load(out, "selfcheck_time").to_dict("records")
    if whole_done:
        features, new_times, whole_manifest, areas = whole_inputs(frames, contact, shape, net_frames,
                                                                  reference, tree, limit)
        times.extend(new_times)
        features = pd.concat([historical, features], ignore_index=True)
        write(out, "embryo_features", features)
    else:
        features = historical
    write(out, "time_metrics", times)
    rng = draws(limit)
    nearest, effects, effect_boot = paired_effect(two_contact, two_shape, limit, replay, rng[0])
    write(out, "pair_effects_by_coordinate", nearest)
    write(out, "pair_effects", effects)
    write(out, "pair_bootstrap", effect_boot)
    conserve = conserved(two_contact)
    write(out, "conserved_contacts", conserve)
    swap = swap_results(two_contact, two_shape, limit)
    write(out, "share_swap", swap)
    native = old_native_difference(two_contact, two_shape)
    write(out, "old_native_comparison", native)
    judgments = []
    for scope, families, stairs in (("两个时刻", TWO_FAMILIES, STAIR_TWO),
                                     ("整段", WHOLE_FAMILIES, STAIR_WHOLE)):
        if scope == "整段" and not whole_done:
            continue
        for family in families:
            for read in (("shared",) if family == "shape" else MODES):
                if scope == "两个时刻":
                    vectors = two_vectors(two_contact, two_shape, family, read)
                    coords = list(vectors["truth"].columns)
                else:
                    vectors, coords = whole_vectors(features, frozen, family, read, HELD)
                _, decision = distribute(vectors, coords, limit, stairs, dict(scope=scope, family=family,
                                                        readout=read, coordinates=len(coords)), result, rng)
                if not eligible:
                    decision = decision | dict(source="不可判", relation="不可判", cancellation=False)
                judgments.append(decision)
        for read in MODES:
            if scope == "两个时刻":
                v = {f: two_vectors(two_contact, two_shape, f, read) for f in ("occurrence", "conditional_area")}
            else:
                _, coords = whole_vectors(features, frozen, "contact", read, HELD)
                v = whole_contact_components(whole_manifest, areas, coords, read)
            result["component_scores"].extend(components(v, tuple(v), limit, dict(scope=scope, readout=read)))
        v = {}
        for field in ("sphericity", "elongation"):
            if scope == "两个时刻":
                v[field] = two_vectors(two_contact, two_shape, field, "normal")
            else:
                v[field] = {m: df.loc[:, df.columns.str.endswith(f"|{field}")]
                            for m, df in whole_vectors(features, frozen, "shape", "normal", HELD)[0].items()}
        result["component_scores"].extend(components(v, tuple(v), limit, dict(scope=scope, readout="shared")))
    result["judgments"] = judgments
    bootstrap = pd.DataFrame(result["resampling"]).query("kind == 'bootstrap'")
    for keys, g in bootstrap.groupby(["scope", "family", "readout", "method"], sort=False):
        result["bootstrap_intervals"].append(dict(zip(("scope", "family", "readout", "method"), keys, strict=True)) |
            {f"{metric}_{bound}": g[metric].quantile(q, interpolation="linear")
             for metric in ("D", "bias", "spread") for bound, q in (("low", .025), ("high", .975))})
    for name, values in result.items():
        if values:
            write(out, name, values)
    total = file_budget(out)
    return (result, frames, plan, eligible, whole_done, pd.DataFrame(effects), pd.DataFrame(conserve),
            pd.DataFrame(swap), pd.DataFrame(times), native, total)


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
                      *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)])


def number(x, places=4, signed=False):
    return format(x, ("+" if signed else "") + f".{places}f") if np.isfinite(x) else "—"


def interval(low, high, places=4):
    return f"[{number(low, places, True)}, {number(high, places, True)}]"


def title_frame(r):
    operation = METHOD_LABEL.get(r.method, r.method)
    return f"{operation} {r.embryo}, {r.frame}"


def write_report(out, summaries, proof):
    result, frames, budget, eligible, whole_done, effects, conserve, swap, times, native, size = summaries
    judgments = pd.DataFrame(result["judgments"])
    output = Path(os.path.relpath(out, Path.cwd()))
    link = lambda stem: f"[{stem}](../../{output}/{stem})"
    selfcheck = json.loads((out / "selfcheck.json").read_text())
    status = json.loads((out / "decode_status.json").read_text())
    intro = ["# 第二轮端到端诊断｜GPT-Sol", "",
             "## 起点证明", "",
             f"分支 `m2-level1`，HEAD `{proof['head']}`。派发 SHA-256 `{proof['dispatch_sha256']}`。"
             f"登记 SHA-256 `{proof['registration_sha256']}`。起始已有未跟踪文件，执行保留原样。"
             f" {link('opening_proof.json')} · {link('starting_status.txt')}", "",
             "## 文件清单", "",
             "新增诊断模块 [round2.py](../../src/embryo4d/mainline/round2.py)、入口 "
             "[run_round2.py](../../scripts/run_round2.py) 和 "
             "[test_mainline_round2.py](../../tests/test_mainline_round2.py)。本报告和压缩证据见下列各节。", "",
             "## 测试", "",
             "先运行新增测试，按预期因模块不存在失败。主线回归共 235 项通过，含原有 222 项与新增 13 项。"
             f" {link('test_red.txt')} · {link('tests_final.txt')} · {link('smoke_summary.txt')}", "",
             "## 登记", "",
             f"使用四折、Sample07–20 开发队列及冻结的 T、折内径向模板。E 和 B⁺ 的分析使用编号 "
             f"65–{budget['chosen_last_id']}。法向为主，正交为敏感性读法。 {link('preregistration.md')}", "",
             "## 自检", "",
             table(["参考", "闪断", "更替", "三帧保留", "非分裂变化", "分裂变化"],
                   [[label, *(number(v) for v in selfcheck["time"][m].values())]
                    for m, label in (("truth", "分割真值"), ("T", "T（真实骨架）"), ("shuffled", "真值打乱"))]), "",
             table(["法向整段", "坐标", "Y→Y", "N旧", "旧 Q"], [
                 [FAMILY_LABEL[row["family"]], row["coordinates"], number(row["D"]["truth"]),
                  number(row["D"]["N_T"]), number(row["D"]["Q_T"])] for row in selfcheck["distance"]]), "",
             f"E 与 B⁺ 的名册、帧时刻、份额及壳尺度逐位一致。骨架与 r1c 的最大逐点差 "
             f"{selfcheck['skeleton']['max_point_um']:.3g} µm。四折训练胚数为 12、13、13、13。"
             "r1c 逐一扰动留出胚后训练拟合逐位一致，r1 张量和年龄参数亦有相同的隔离证据。"
             f" {link('selfcheck.json')} · {link('skeleton_replay.csv.gz')} · {link('frame_alignment.csv.gz')}", "",
             "## 台阶", "",
             "折内按登记排除自身及同胚跨组项，四折等权。括号内为相邻 D 的差。"
             "整段 N旧→Q均 计为壳及流程合计。", ""]
    scores = pd.DataFrame(result["fold_scores"])
    increments = pd.DataFrame(result["increments"])
    for scope, methods in (("两个时刻", STAIR_TWO), ("整段", STAIR_WHOLE)):
        intro += [f"### {scope}", ""]
        if scope == "整段" and not whole_done:
            intro += ["整段比较不可判，预定整段解码未完成。", ""]
            continue
        rows = []
        for (f, read, k), g in scores[scores.scope.eq(scope)].groupby(["family", "readout", "fold"], sort=False):
            values = g.set_index("method").D
            step = increments[(increments.scope.eq(scope)) & increments.family.eq(f) &
                              increments.readout.eq(read) & increments.fold.eq(k)].set_index("to_arm").delta
            rows.append([FAMILY_LABEL[f], {"normal": "法向", "orthogonal": "正交", "shared": "共享"}[read],
                         k if k else "平均", *[number(values[m]) + (f" ({number(step[m], signed=True)})"
                         if m in step else "") for m in methods]])
        intro += [table(["族", "读法", "折", *[METHOD_LABEL.get(m, m) for m in methods]], rows), ""]
    intro += [f"{link('fold_scores.csv.gz')} · {link('increments.csv.gz')} · {link('increment_ranges.csv.gz')} · "
              f"{link('delete_one.csv.gz')} · {link('delete_one_increments.csv.gz')} · {link('resampling.csv.gz')}", "",
              "## 均值偏差与离散比", "",
              "每格为标准化均值偏差 / 离散比。分量表先在折内计算，然后四折等权。"
              "条件面积仅含接触存在的观察，保留双方各至少两胚有值的坐标。整段 N旧 的旧表提供"
              "逐对全帧均值，未保留逐帧出现率或条件面积。", ""]
    main_scores = scores[(scores.fold.eq(0)) & scores.readout.ne("orthogonal") &
                         scores.method.ne("truth")]
    intro += [table(["范围", "族", "臂", "均值偏差 / 离散比"], [
        [r.scope, FAMILY_LABEL[r.family], METHOD_LABEL.get(r.method, r.method),
         f"{number(r.bias, 3)} / {number(r.spread, 3)}"] for r in main_scores.itertuples()]), ""]
    boot = pd.DataFrame(result["bootstrap_intervals"])
    intro += ["生成侧折内有放回重抽的 95% 区间。", "",
              table(["范围", "族", "臂", "D", "均值偏差", "离散比"], [
                  [r.scope, FAMILY_LABEL[r.family], METHOD_LABEL.get(r.method, r.method),
                   interval(r.D_low, r.D_high), interval(r.bias_low, r.bias_high, 3),
                   interval(r.spread_low, r.spread_high, 3)]
                  for r in boot[boot.readout.ne("orthogonal")].itertuples()]), "",
              link("bootstrap_intervals.csv.gz"), ""]
    component = pd.DataFrame(result["component_scores"])
    comp = component[component.readout.ne("orthogonal") & component.method.ne("truth")].groupby(
        ["scope", "metric", "method"], sort=False)[["bias", "spread", "coordinates"]].mean().reset_index()
    comp_table = []
    for (scope, metric), group in comp.groupby(["scope", "metric"], sort=False):
        by_arm = {r.method: f"{number(r.bias, 3)} / {number(r.spread, 3)}"
                  for r in group.itertuples()}
        comp_table.append([scope, FAMILY_LABEL[metric], *[by_arm.get(m, "—") for m in
                           ("N折", "N旧", "Q帧", "Q均原", "Q均", "Q均换份额", "B+", "E")]])
    intro += [table(["范围", "分量", "N折", "N旧", "Q帧", "Q均原", "Q均", "换份额", "B⁺", "E"], comp_table), "",
              f"{link('component_scores.csv.gz')} · {link('two_contacts.csv.gz')} · {link('two_shapes.csv.gz')}" +
              (f" · {link('embryo_features.csv.gz')}" if whole_done else ""), "",
              "## B⁺ 对 E", "",
              "折内以该折训练真胚平均骨架的近邻对作名单，近邻阈值沿用 r1c 的 12 µm。"
              "近邻波动为模拟臂的折内 RMS 标准差相对留出真胚的比值。", "",
              table(["细胞", "折", "每臂序列", "近邻对", "B⁺ 波动比", "E 波动比"], [
                  [r.stage, r.fold, r.sample_count, r.pairs, number(r.spread_B, 3), number(r.spread_E, 3)]
                  for r in effects[effects.metric.eq("nearest")].itertuples()]), "",
              "下表先在折内对坐标求均值，再四折等权。δ = E − B⁺。接触方差单位为 µm⁴，球度无量纲。", ""]
    effect = effects[effects.metric.ne("nearest")].groupby(
        ["stage", "readout", "metric"], sort=False).mean(numeric_only=True).reset_index()
    boot_effect = load(out, "pair_bootstrap").groupby(["stage", "readout", "metric"]).rms_delta_over_truth_sd
    effect_ci = boot_effect.quantile([.025, .975]).unstack()
    intro += [table(["细胞", "分量", "读法", "RMS(δ) / 真胚 SD", "重抽 95%", "Var(δ)", "2Cov(B⁺, δ)", "方差差"], [
        [r.stage, FAMILY_LABEL[r.metric], r.readout, number(r.rms_delta_over_truth_sd, 3),
         interval(*effect_ci.loc[r.stage, r.readout, r.metric], 3), f"{r.delta_variance:.5g}", f"{r.twice_covariance:+.5g}", f"{r.variance_diff:+.5g}"]
        for r in effect.itertuples()]), "",
        f"{link('pair_effects.csv.gz')} · {link('pair_effects_by_coordinate.csv.gz')} · {link('pair_bootstrap.csv.gz')}", "",
        "## 换份额", "",
        "比值为换份额臂的四折平均离散比除以 Q均 的四折平均离散比。", "",
        table(["细胞", "分量", "读法", "Q均", "换份额", "比值"], [
            [r.stage, FAMILY_LABEL[r.metric], r.readout, number(r.Q, 3), number(r.swap, 3), number(r.ratio, 3)]
            for r in swap[swap.fold.eq(0)].itertuples()]), "",
        link("share_swap.csv.gz"), "",
        "## 时间指标", "",
        table(["臂", "胚数", "闪断", "更替", "三帧保留", "非分裂变化", "分裂变化"], [
            [METHOD_LABEL.get(m, m), len(g), *[number(g[f].mean()) for f in
                   ("flicker", "turnover", "retained3", "change_nodiv", "change_div")]]
            for m, g in times.groupby("method", sort=False)]), "",
        link("time_metrics.csv.gz"), "",
        "## 保守接触", "",
        "只用于发现明显异常。分母为可测帧中的折内训练名单机会数。", ""]
    details = []
    for (stage, arm), g in conserve.groupby(["stage", "method"]):
        observed = g[g.available]
        counts = observed[["missing", "always", "new", "never"]].sum().astype(int)
        details.append([stage, METHOD_LABEL.get(arm, arm), f"{counts.missing}/{counts.always}",
                        f"{counts['new']}/{counts.never}", len(g) - len(observed)])
    intro += [table(["细胞", "臂", "全有缺失", "全无出现", "无读数帧"], details), "",
              link("conserved_contacts.csv.gz"), "", "## 硬判与耗时", ""]
    hard = []
    for m, g in frames.groupby("method", sort=False):
        ok = g.corrected_ok.eq(True)
        outside = g.all_sites_inside.eq(False)
        hard.append([METHOD_LABEL.get(m, m), len(g), int((~ok).sum()), int(outside.sum()),
                     number(g.seconds.mean(), 2), number(g.seconds.quantile(.9), 2)])
    intro += [table(["臂", "已解码帧", "硬判失败", "形心在壳外", "均值 s/帧", "P90 s/帧"], hard), "",
              f"首批 268 帧用时 {budget['pilot_wall_seconds']/60:.1f} 分钟。仅据耗时推算的总墙钟为 "
              f"{budget['projected_total_seconds']/60:.1f} 分钟。总墙钟 {(time()-proof['epoch'])/60:.1f} 分钟。"
              f"三进程 RSS 峰值之和 {sum(status['peak_rss_by_pid'].values())/1e9:.2f} GB，"
              f"上限 {budget['memory_limit']/1e9:.2f} GB。", ""]
    selected_e = frames[frames.method.eq("E") & allowed(frames, budget["chosen_last_id"])]
    failures = int((~selected_e.corrected_ok.eq(True)).sum())
    intro += [f"入分析编号的 E 硬判失败 {failures}/{len(selected_e)} 帧（{failures/len(selected_e):.2%}）。", ""]
    if not eligible:
        intro += ["E 的硬判失败率超过登记上限，E 的分布比较不可判。", ""]
    intro += [f"{link('frame_status.csv.gz')} · {link('budget.json')} · {link('decode_status.json')}", "",
              "## 判定", "",
              "每族独立判定。骨架步区间为生成侧重抽 95% 区间，去一胚列为逐个去掉留出真胚的极值。"
              "抵消判定使用同一批噪声抽样得到的均值偏差增量上界。"
              "生成重抽按登记区分抽样位置。重复编号在组内形成零距离，区间可相对原始点估计上移。"
              "主要来源的判定以原始估计、去一胚和噪声底线为准。", "",
              table(["范围", "族", "读法", "主要来源", "Q均→E", "噪声底线 95%", "相对底线",
                     "去一胚范围", "生成重抽 95%", "抵消"], [
                  [r.scope, FAMILY_LABEL[r.family], r.readout, r.source, number(r.skeleton_delta, 5, signed=True),
                   interval(r.noise_low, r.noise_high, 5), r.relation, interval(r.delete_low, r.delete_high),
                   interval(r.boot_low, r.boot_high), "存在抵消" if r.cancellation else "—"]
                  for r in judgments.itertuples()]), "", link("judgments.csv.gz"), "",
              "## 展示", ""]
    if (out / "example_sections.png").exists():
        intro += [f"{link('example_E65.zip')} 含 {status['labels']} 帧的整数标签、名册、原点、网格和帧时间。"
                  f" {link('example_sections.png')} 展示标准姿态的折 1 E65 与 Sample08 Q均，以及原姿态的 Sample08 分割真值。", ""]
    else:
        intro += [f"已落盘 {status['labels']} 帧。 {link('example_E65.zip')}", ""]
    intro += ["## 已知局限", "",
              "- 全部为开发胚。编号 65–72 的骨架已在 r1c 计分，属于同一开发数据。",
              "- 每折只有 3–4 个评分真胚。噪声底线的无放回抽样在重复之间重叠，区间偏低。",
              "- r1c 中 E 的近邻波动为真实的 1.42／1.31 倍，且位置与份额的关联缺失。",
              "- 壳未过。",
              "- N旧 和 Q均 使用不同参数来源。以下用共 28 帧上的 N折 和 N旧 衡量这一差别。"
              "球度按逐帧对真值的细胞绝对误差中位数比较，沿用旧表可用的统计量。", "",
              table(["读法", "帧", "接触总面积差均值 µm²", "接触总面积差绝对值均值 µm²", "球度误差差均值"], [
                  [m, len(g), number(g.area_delta.mean(), 2, signed=True), number(g.area_delta.abs().mean(), 2),
                   number(g.sphericity_error_delta.mean(), signed=True)] for m, g in native.groupby("readout")]), "",
              link("old_native_comparison.csv.gz"), ""]
    if result["missing_coordinates"]:
        intro += [f"真值共同坐标的缺测逐项保留，相关距离如实记为缺失。 {link('missing_coordinates.csv.gz')}", ""]
    intro += ["## 磁盘和删除清单", "",
              f"round2 输出目录 {size:,} 字节。标签体集中在展示 ZIP。删除了三个用于写入脚本的"
              "临时片段 `/tmp/round2_decode_fragment.py`、`/private/tmp/round2_summary_fragment.py`、"
              "`/private/tmp/round2_report_fragment.py`。另删除本轮合成烟测脚本和两次烟测目录、pytest 夹具"
              "`pytest-6943` 至 `pytest-6945`。", "",
              "## 偏离", "",
              "1. 启动时误用了全仓测试入口，随后中断，并用 222 项原主线测试和本轮新增测试重新验证。"
              "已完成的额外 CMap 测试使用合成夹具。实验解码和评分使用 CShaper 开发胚。",
              "2. 打乱自检的三帧保留率按下降检查，方向与派发表给出的 0.957 一致。"]
    if budget["chosen_last_id"] == 70:
        intro += ["3. 首批写盘后，耗时预测超过 165 分钟，按登记把 E 与 B⁺ 的分析编号统一收窄至 65–70。"
                  "已完成的 71–72 两时刻原始记录仍保留在逐帧日志，排除于统计。生成重抽每折按六条等量重抽。"]
    if not whole_done:
        intro += ["- 整段未全部完成，整段比较不可判。"]
    with REPORT.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(intro) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfcheck", action="store_true", help="Stop after registered checks.")
    parser.add_argument("--summarize", action="store_true", help="Summarize written decoder evidence.")
    args = parser.parse_args()
    project = load_config()
    out = project.repo_root / OUT
    proof = json.loads((out / "opening_proof.json").read_text())
    assert digest(project.repo_root / proof["dispatch"]) == proof["dispatch_sha256"]
    assert digest(out / "preregistration.md") == proof["registration_sha256"]
    with within(proof["epoch"] + DEADLINE):
        if args.summarize:
            summaries = summarize(project, out)
            write_report(out, summaries, proof)
            return
        if (out / "selfcheck.json").exists():
            result = json.loads((out / "selfcheck.json").read_text())
            if args.selfcheck or not result["passed"]:
                print(json.dumps(result, ensure_ascii=False), flush=True)
                raise SystemExit(0 if result["passed"] else "Registered self-check failed.")
            reference = read_reference(project)
            replay, check = generation(project, reference, out, save=False)
            assert check == result["skeleton"]
        else:
            result, reference, _, _, replay = selfcheck(project, out)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if not result["passed"]:
            raise SystemExit("Registered self-check failed; no decoder jobs were started.")
        if not args.selfcheck:
            decode(project, out, proof["epoch"] + DEADLINE, reference, replay)
            summaries = summarize(project, out)
            write_report(out, summaries, proof)


if __name__ == "__main__":
    main()
