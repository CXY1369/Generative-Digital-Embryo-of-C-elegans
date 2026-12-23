#!/usr/bin/env python3
"""Execute the registered four-fold embryo skeleton experiment."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import json
import pickle
from time import perf_counter, time

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from embryo4d.mainline import level1 as l1
import run_recon_v4 as v4run
import run_recon_v5 as v5run
import run_recon_v2 as v2run
import run_recon_e5 as e5run
from embryo4d.geometry.power_formal import scaled_targets
from run_recon_ceiling import band, prepare, rc, read_frame, write_json
from embryo4d.mainline import recon_v4 as v4, recon_v5 as v5

OUT = Path("runs/mainline_dev/level1_r1")
COHORT = tuple(f"Sample{i:02d}" for i in range(4, 21))
FOLDS = tuple(COHORT[i::4] for i in range(4))
DEADLINE = 10800
CAP = 50_000_000


def assert_data(project, tasks):
    mothers = pd.read_csv(project.derived_dir / "cells.csv", usecols=["embryo", "cell", "mother"])
    trees, audit = {}, []
    for embryo in COHORT:
        plans, _, rosters, *_ = tasks[embryo]
        frames = sorted(plans)
        assert frames == list(range(frames[0], frames[-1] + 1)), f"{embryo}: noncontiguous window"
        parents = mothers[mothers.embryo.eq(embryo)].set_index("cell").mother.to_dict()
        try:
            tree = l1.Lineage.from_rosters([set(rosters[f]) for f in frames], parents)
        except AssertionError as problem:
            raise AssertionError(f"{embryo}: {problem}") from problem
        zero = next(f for f in frames if len(rosters[f]) >= 8)
        assert len(rosters[frames[0]]) == 4 and len(rosters[frames[-1]]) == 24, embryo
        trees[embryo] = tree
        audit.append(dict(embryo=embryo, fold=next(i for i, fold in enumerate(FOLDS, 1) if embryo in fold),
                          start=frames[0], zero=zero, stop=frames[-1], frames=len(frames),
                          cells=len(tree.names), splits=len(tree.events),
                          terminal=";".join(tree.names[i] for i in tree.tips)))
    reference = trees[COHORT[0]]
    assert all(tree == reference for tree in trees.values()), "cohort has inconsistent roster or lineage"
    return reference, audit


def read_shell(mask, center, axes, scale):
    # The normalized ray radius uses the same units as the v4 axis ratios.
    limit = np.linalg.norm(np.maximum(center, np.asarray(mask.shape) * rc.GRID - center)) / min(scale)
    radial_grid = np.arange(0, limit + rc.GRID / 2 / max(scale), rc.GRID / 2 / max(scale), dtype=np.float32)
    outer = np.empty(l1.DIRECTIONS.shape[:2])
    for row, directions in enumerate(l1.DIRECTIONS):
        unit_rays = ((directions * scale) @ axes.T / rc.GRID).astype(np.float32)
        sample = (center / rc.GRID).astype(np.float32) + unit_rays[:, None] * radial_grid[:, None]
        hit = map_coordinates(mask, np.moveaxis(sample, -1, 0), order=0, prefilter=False)
        outer[row] = np.max(np.where(hit, radial_grid, 0.), axis=-1)
    unsupported = outer == 0
    missing = int(unsupported.sum())
    if missing:
        if unsupported.all():
            raise ValueError("no supported radial directions in observed shell")
        _, neighbor = cKDTree(l1.DIRECTIONS[~unsupported]).query(l1.DIRECTIONS[unsupported])
        outer[unsupported] = outer[~unsupported][neighbor]
    return outer, missing


def read_embryo(embryo, task, tree, dt, due):
    start = perf_counter()
    plans, files, rosters, symbols, *_ = task
    names = tree.names
    ids = {name: i for i, name in enumerate(names)}
    frames = np.array(sorted(plans))
    zero = next(f for f in frames if plans[f]["n_cells"] >= 8)
    history = v5.seen_ages(rosters, dt)
    position = np.full((len(frames), len(names), 3), np.nan)
    weight = np.full(position.shape[:2], np.nan)
    radii = np.empty((len(frames), 4))
    shapes = defaultdict(list)
    tensor = []
    frames_base = {}
    previous = None
    for j, frame in enumerate(frames):
        if time() >= due:
            raise TimeoutError("registered deadline elapsed")
        raw, by_code, origin = read_frame(files[frame], rosters[frame], symbols)
        moments = v4run.v2.cell_moments(raw, by_code)
        center, axes, scale = v4run.v2.shell_axes(moments)
        axes = v4.right_axes(axes, previous)
        previous = axes
        shell, _ = rc.shell_and_core(raw)
        radii[j] = np.log(np.r_[shell.sum() * rc.GRID**3, scale])
        stage = plans[frame]["band"]
        profile, unsupported = read_shell(shell, center, axes, scale)
        if unsupported:
            print(f"{embryo}:{frame}: {unsupported} missing radial directions interpolated", flush=True)
        shapes[stage].append((float((frame - zero) * dt), profile))
        frames_base[int(frame)] = (center, axes, scale, origin)
        count = sum(row[0] for row in moments.values())
        for name, (size, point, cov) in moments.items():
            i = ids[name]
            position[j, i] = (point - center) @ axes
            weight[j, i] = size / count
            tensor.append(dict(embryo=embryo, frame=frame, band=stage, cell=name,
                               age=history[frame, name]) |
                          dict(zip(v4run.COORD, position[j, i] / scale, strict=True)) |
                          dict(zip(v5.LOG, v4.log_shape(axes.T @ cov @ axes)[v4run.TRIU], strict=True)))
    relative = frames - zero
    splits = np.array([relative[np.flatnonzero(np.isfinite(weight[:, tree.children[i][0]]))[0]]
                       for i in tree.events])
    tail = int(sum(plans[f]["n_cells"] == 24 for f in frames))
    stage_times = np.asarray([np.mean([t for t, _ in shapes[b]]) for b in l1.BANDS])
    radial = np.stack([np.mean([p for _, p in shapes[b]], axis=0) for b in l1.BANDS])
    data = l1.Skeleton(relative, position, weight, radii, splits, tail)
    print(f"{embryo}: {len(frames)} frames, extraction {perf_counter()-start:.1f}s", flush=True)
    return embryo, data, tensor, stage_times, radial, frames_base


def collect(project, tasks, tree, due, workers):
    args = [(e, tasks[e], tree, project.dt_min_group1, due) for e in COHORT]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(read_embryo, *row) for row in args]
        return {row[0]: row[1:] for row in (job.result() for job in jobs)}


def fit_fold(tree, measurements, train, dt):
    """Only explicitly named donors enter fitted quantities."""
    local = {e: measurements[e] for e in sorted(train)}
    tensor = pd.DataFrame(row for e in local for row in local[e][1])
    sign, _, mean, donors, reference = v5run.aligned_models(tensor, v5run.NEW, {})
    aligned = {e: align(local[e][0], sign[e]) for e in local}
    shape_time, radial = l1.fit_shell([reorient_radial(local[e][3], sign[e]) for e in local],
                                      [local[e][2] for e in local])
    model = l1.fit_model(tree, list(aligned.values()), shape_time, radial, dt)
    for e, axes_sign in sign.items():
        signs = np.asarray(axes_sign)
        tensor.loc[tensor.embryo.eq(e), list(v5.LOG)] *= np.outer(signs, signs)[v4run.TRIU]
    age = v5.fit_age(tensor)
    return model, aligned, sign, reference, mean, donors, age


def align(skeleton, sign):
    return l1.Skeleton(skeleton.frames, skeleton.position * np.asarray(sign), skeleton.share,
                       skeleton.shell, skeleton.events, skeleton.tail)


def aligned_held(measurement, reference):
    skeleton, rows, *_ = measurement
    mean = pd.DataFrame(rows).groupby(["band", "cell"])[list(v4run.COORD)].mean()
    points = dict(zip(mean.index, mean.to_numpy(), strict=True))
    sign = v4.RIGHT_SIGNS[int(v4.sign_scores(points, reference).argmin())]
    return align(skeleton, sign), sign


def reorient_radial(radial, sign):
    direction = l1.DIRECTIONS * np.asarray(sign)
    return np.stack([l1.radial_at(profile, direction) for profile in radial])


def measure_frame_rows(fold, arm, sample, data):
    """One row per visible cell, with the frame's shell encoded separately."""
    j, i = np.nonzero(data.active)
    return pd.DataFrame(dict(fold=fold, arm=arm, sample=sample, frame=data.frames[j], cell=i,
                             x=data.position[j, i, 0], y=data.position[j, i, 1],
                             z=data.position[j, i, 2], share=data.share[j, i]))


def shell_frame_rows(fold, arm, sample, data):
    table = pd.DataFrame(data.shell, columns=["log_volume", "log_axis0", "log_axis1", "log_axis2"])
    return table.assign(fold=fold, arm=arm, sample=sample, frame=data.frames)


def append_csv(out, stem, table, *, fmt=None):
    target = out / f"{stem}.csv.gz"
    if table.empty:
        return
    first = not target.exists()
    table.to_csv(target, mode="x" if first else "a", index=False, header=first, float_format=fmt)


def save_model(out, fold, model, sign, reference, tensors, donors, age, held_sign):
    layout, fac = model.layout, model.factors
    append_csv(out, "parameters", pd.DataFrame(dict(
        fold=fold, mark=layout.labels, module=layout.modules, branch=layout.branches,
        mean=fac.mean, loading_0=fac.loadings[:, 0], loading_1=fac.loadings[:, 1],
        residual_sd=fac.residual)))
    cycles, speed, sister = model.clock
    clock = [dict(fold=fold, kind="speed", event=i, sister=None, variance=speed) for i in cycles]
    clock += [dict(fold=fold, kind="sister", event=a, sister=b, variance=value) for a, b, value in sister]
    append_csv(out, "clock_parameters", pd.DataFrame(clock))
    bridge = [dict(fold=fold, mother=model.tree.names[i], x=x, y=y, z=z)
              for i, (x, y, z) in zip(model.tree.events, model.bridge, strict=True)]
    append_csv(out, "bridge", pd.DataFrame(bridge))
    points = [dict(fold=fold, band=b, cell=n, x=x, y=y, z=z) for (b, n), (x, y, z) in reference.items()]
    append_csv(out, "sign_reference", pd.DataFrame(points))
    append_csv(out, "signs", pd.DataFrame([dict(fold=fold, embryo=e, sign=v4run.sign_text(s),
                                               role="training" if e in sign else "held")
                                          for e, s in (sign | held_sign).items()]))
    shell = pd.DataFrame(model.radial.reshape(3, -1).T, columns=l1.BANDS).assign(fold=fold)
    append_csv(out, "radial", shell.assign(direction=np.arange(len(shell))))
    clock_path = pd.DataFrame([dict(fold=fold, band=b, time=t, start=model.start, dt=model.dt)
                               for b, t in zip(l1.BANDS, model.shape_time, strict=True)])
    append_csv(out, "window_parameters", clock_path)
    curve = pd.DataFrame(model.ratios_curve.T, columns=[model.tree.names[i] for i in model.tree.events])
    append_csv(out, "split_share_curves", curve.assign(fold=fold, age=l1.AGES))
    root = pd.DataFrame(model.root_curve, columns=[model.tree.names[i] for i in model.tree.roots[:-1]])
    append_csv(out, "root_share_curves", root.assign(fold=fold, age=l1.AGES))
    matrix = [dict(fold=fold, band=b, cell=n, donors=donors[b, n]) |
              dict(zip(v5.LOG, x[v4run.TRIU], strict=True)) for (b, n), x in tensors.items()]
    append_csv(out, "fold_tensors", pd.DataFrame(matrix))
    append_csv(out, "fold_age", age.assign(fold=fold))


def roster_order(data, tree):
    sequence = [tuple(np.flatnonzero(row)) for row in data.active]
    return "|".join(",".join(tree.names[i] for i in roster)
                    for j, roster in enumerate(sequence) if j == 0 or roster != sequence[j - 1])


def mark_size(model, references):
    fac = model.factors
    coordinates = fac.mean.size
    varied = np.count_nonzero(np.any(fac.loadings != 0, axis=1) | (fac.residual > 0))
    # Two loading columns in a rank-two covariance have one rotation redundancy.
    count = coordinates + varied * 3 - 1
    count += 1 + int(any(x[2] > 0 for x in model.clock[2]))
    count += model.bridge.size + 2 * (model.ratios_curve.shape[0] + model.root_curve.shape[1])
    return dict(marks=coordinates, variable_marks=int(varied), stochastic_and_bridge=int(count),
                radial_grid_entries=int(model.radial.size), shape_times=3, start=1,
                sign_reference_entries=3*len(references))


def fold_experiment(out, fold, tree, measurements, dt, due):
    held = FOLDS[fold - 1]
    train = tuple(e for e in COHORT if e not in held)
    model, truth, sign, reference, tensors, donors, age = fit_fold(tree, measurements, train, dt)
    held_signs = {}
    for e in held:
        truth[e], held_signs[e] = aligned_held(measurements[e], reference)
    save_model(out, fold, model, sign, reference, tensors, donors, age, held_signs)
    combined = {e: l1.features(tree, truth[e], dt) for e in (*train, *held)}
    stage_pairs = l1.branches_at_stages(tree)
    sister_pairs = l1.sister_events(tree)
    joint_truth = {e: l1.joint(tree, truth[e], dt, stage_pairs, sister_pairs) for e in (*train, *held)}
    # Only training-observable stage pair coordinates are evaluated.
    supported = np.any(np.isfinite([joint_truth[e]["branch_distance"] for e in train]), axis=0)
    stage_pairs = [pair for pair, keep in zip(stage_pairs, supported, strict=True) if keep]
    joint_truth = {e: d | dict(branch_distance=d["branch_distance"][supported]) for e, d in joint_truth.items()}
    near = min(l1.min_distance(truth[e]) for e in train) / 2
    label = l1.feature_labels(tree) | dict(
        branch_distance=[f"{s}/{tree.names[a]}/{tree.names[b]}" for s, a, b in stage_pairs],
        split_shell=[f"{tree.names[i]}/{k}" for i in tree.events for k in range(3)] +
                    ["axis0_over2", "axis1_over2"],
        sister_period=[f"{tree.names[a]}/{tree.names[b]}" for a, b in sister_pairs])
    raw = {part: {"truth": np.stack([(combined[e] | joint_truth[e])[part] for e in (*train, *held)])}
           for part in label}
    timing = [dict(fold=fold, arm="truth", sample=e, **l1.time_scores(tree, truth[e], dt))
              for e in (*train, *held)]
    stats, selected, skeletons, shells, events = [], {}, [], [], []
    for e in (*train, *held):
        skeletons.append(measure_frame_rows(fold, "truth", e, truth[e]))
        shells.append(shell_frame_rows(fold, "truth", e, truth[e]))
        events.append(np.r_[truth[e].events, truth[e].tail].tolist() + [fold, "truth", e])
    for arm in ("J", "B"):
        proposed = defaultdict(list)
        for number in range(1, l1.SAMPLES + 1):
            if time() >= due:
                raise TimeoutError("registered deadline elapsed")
            generated, shell, closure = model.generate(arm, l1.random_stream(fold, number))
            if number == 1:
                selected[arm] = generated, shell
            frame, reason, cell, close = l1.legality(tree, generated, shell, closure, near, dt)
            stats.append(dict(fold=fold, arm=arm, sample=number, legal=not reason,
                              failure_frame=frame, reason=reason, cell=cell, near=close,
                              near_threshold=near, roster_order=roster_order(generated, tree)))
            timing.append(dict(fold=fold, arm=arm, sample=number, **l1.time_scores(tree, generated, dt)))
            if arm == "J":
                order = l1.random_stream(fold, number, 3).permutation(len(generated.frames))
                shuffled = l1.time_scores(tree, generated, dt, order)
                timing.append(dict(fold=fold, arm="shuffle", sample=number, **shuffled))
            feat = l1.features(tree, generated, dt)
            feat |= l1.joint(tree, generated, dt, stage_pairs, sister_pairs)
            for part, value in feat.items():
                proposed[part].append(value)
            skeletons.append(measure_frame_rows(fold, arm, number, generated))
            shells.append(shell_frame_rows(fold, arm, number, generated))
            events.append(np.r_[generated.events, generated.tail].tolist() + [fold, arm, number])
        for part, value in proposed.items():
            raw[part][arm] = np.stack(value)
    append_csv(out, "skeletons", pd.concat(skeletons, ignore_index=True), fmt="%.9g")
    append_csv(out, "shell_frames", pd.concat(shells, ignore_index=True), fmt="%.9g")
    event_cols = [tree.names[i] for i in tree.events] + ["tail", "fold", "arm", "sample"]
    append_csv(out, "skeleton_events", pd.DataFrame(events, columns=event_cols))
    append_csv(out, "legality", pd.DataFrame(stats))
    append_csv(out, "time", pd.DataFrame(timing))
    result = score_fold(out, fold, train, held, raw, label)
    print(f"Fold {fold} completed", flush=True)
    return selected, (tensors, age), result, mark_size(model, reference)


def score_fold(out, fold, train, held, raw, labels):
    from scipy.spatial.distance import pdist

    m, n = len(held), len(train)
    groups = l1.train_groups(fold, n, m)
    ref_id = np.asarray(train)[groups]
    append_csv(out, "group_ids", pd.DataFrame(dict(
        fold=fold, draw=np.arange(1, len(groups) + 1),
        a=[";".join(x) for x in ref_id[:, 0]], b=[";".join(x) for x in ref_id[:, 1]])))
    vectors, records, missing, standards, summary, controls = {}, [], [], [], [], []
    names = (*train, *held)
    numbers = np.arange(1, l1.SAMPLES + 1)
    for part, data in raw.items():
        norm = l1.Standardization.fit(data["truth"][:n])
        standards.extend(dict(fold=fold, block=part, index=i, coordinate=label, mean=mean, sd=sd,
                              keep=bool(keep), donors=count)
                         for i, (label, mean, sd, keep, count) in enumerate(zip(
                             labels[part], norm.mean, norm.sd, norm.keep, norm.support, strict=True)))
        vectors[part] = {}
        for arm, value in data.items():
            sample_ids = names if arm == "truth" else numbers
            mapped = norm.apply(value)
            vectors[part][arm] = mapped
            missing.extend(dict(fold=fold, block=part, arm=arm, sample=i, missing=count)
                           for i, count in zip(sample_ids, np.sum(~np.isfinite(value[:, norm.keep]), axis=1),
                                               strict=True))
            table = pd.DataFrame(value, columns=labels[part])
            records.append(table.assign(fold=fold, block=part, arm=arm, sample=sample_ids))
    # Group dimensions remain fold-specific. Long blocks are stored in separate files so CSV headers agree.
    for part in labels:
        block = [r for r in records if r.block.iat[0] == part]
        for table in block:
            values = table[labels[part]].to_numpy()
            rid, cid = np.nonzero(np.isfinite(values))
            if part in l1.BLOCKS:
                append_csv(out, f"features_{part}", table)
            else:
                append_csv(out, "features_joint", pd.DataFrame(dict(
                    fold=fold, block=part, arm=table.arm.iat[0], sample=table["sample"].to_numpy()[rid],
                    index=cid, value=values[rid, cid])))
    append_csv(out, "standardization", pd.DataFrame(standards))
    append_csv(out, "missing_features", pd.DataFrame(missing))
    joint_names = ("branch_distance", "split_shell", "sister_period")
    vectors["joint"] = {arm: np.concatenate([vectors[part][arm] for part in joint_names], axis=1) /
                        np.sqrt(3) for arm in ("truth", "J", "B")}
    copies = {}
    for part in (*l1.BLOCKS, "joint"):
        vals = vectors[part]
        observed, evaluation = vals["truth"][:n], vals["truth"][n:]
        for arm in ("J", "B"):
            score, refs, proposals = l1.scores(observed, evaluation, vals[arm], groups)
            summary.append(dict(fold=fold, block=part, arm=arm, **score))
            if arm == "J":
                append_csv(out, "distribution_groups", pd.DataFrame(dict(
                    fold=fold, block=part, arm="reference", group=np.arange(1, len(refs) + 1), energy=refs)))
            append_csv(out, "distribution_groups", pd.DataFrame(dict(
                fold=fold, block=part, arm=arm, group=np.arange(1, len(proposals) + 1), energy=proposals)))
        if part != "joint":
            denominator = np.median(pdist(observed))
            center = observed.mean(axis=0)
            for control, k in (("template", 0.), ("narrow", .5), ("wide", 1.5)):
                scaled = center + k * (vals["J"] - center)
                controls.append(dict(fold=fold, block=part, arm=control,
                                     variation=l1.ratio(np.median(pdist(scaled)), denominator)))
    merged = {arm: np.concatenate([vectors[part][arm] for part in l1.BLOCKS], axis=1) / 2
              for arm in ("truth", "J", "B")}
    library = merged["truth"][:n]
    truth_near = l1.nearest(merged["truth"][n:], library)
    copy = library[(numbers - 1) % n]
    perturb = np.stack([l1.random_stream(fold, int(i), 2).normal(size=library.shape[1]) for i in numbers])
    noise = np.concatenate([np.full(vectors[p]["J"].shape[1], .05 / 2 / np.sqrt(vectors[p]["J"].shape[1]))
                            for p in l1.BLOCKS])
    for arm, values in (("J", merged["J"]), ("B", merged["B"]),
                        ("copy", copy), ("near_copy", copy + perturb * noise)):
        copies[arm] = l1.nearest(values, library)
    append_csv(out, "copy_distances", pd.concat([pd.DataFrame(dict(
        fold=fold, arm=arm, sample=held if arm == "truth" else numbers, nearest_training=values))
        for arm, values in ({"truth": truth_near} | copies).items()], ignore_index=True))
    append_csv(out, "score_folds", pd.DataFrame(summary))
    append_csv(out, "control_variation", pd.DataFrame(controls))
    return summary


def decisions(out):
    read = lambda stem: pd.read_csv(out / f"{stem}.csv.gz")
    score, legal, timing, copy, control = map(read, ("score_folds", "legality", "time", "copy_distances",
                                                    "control_variation"))
    truth = copy[copy.arm.eq("truth")]
    reference = truth.nearest_training.to_numpy()
    real = timing[timing.arm.eq("truth")]
    time_truth = pd.concat([real[(real.fold == i) & real["sample"].isin(held)]
                            for i, held in enumerate(FOLDS, 1)], ignore_index=True)
    intervals = {k: [time_truth[k].quantile(.1), time_truth[k].quantile(.9)] for k in l1.TIME_METRICS}

    def time_result(group):
        return {key: dict(median=float(group[key].median()), low=float(lo), high=float(hi),
                          observed=int(group[key].notna().sum()),
                          inside=bool(lo <= group[key].median() <= hi))
                for key, (lo, hi) in intervals.items()}

    times = {arm: time_result(timing[timing.arm.eq(arm)]) for arm in ("J", "B", "shuffle")}
    copies = {}
    for arm, group in copy.groupby("arm"):
        if arm == "truth":
            continue
        fraction, exact, passed = l1.copy_check(group.nearest_training.to_numpy(), reference)
        copies[arm] = dict(fraction=fraction, exact=exact, passed=passed)
    variation = control.groupby(["arm", "block"]).variation.median()
    var_controls = {b: dict(template=bool(variation["template", b] < .8),
                            narrow=bool(variation["narrow", b] < .8),
                            wide=bool(variation["wide", b] > 1.25))
                    for b in l1.BLOCKS}
    copy_controls = all(not copies[k]["passed"] for k in ("copy", "near_copy"))
    time_control = not all(times["shuffle"][k]["inside"] for k in l1.TIME_GATE)
    gates, joint, details = {}, [], {}
    for arm in ("J", "B"):
        quality = legal[legal.arm.eq(arm)].groupby("fold").legal.mean()
        sections = {}
        truth_order = legal[legal.arm.eq(arm)].groupby("fold").roster_order.nunique()
        for block in l1.BLOCKS:
            values = score[score.arm.eq(arm) & score.block.eq(block)].sort_values("fold")
            rho, var = values.rho.to_list(), values.variation.to_list()
            sections[block] = dict(rho=rho, median_rho=float(np.median(rho)), worst_rho=max(rho),
                                   variation=var, median_variation=float(np.median(var)),
                                   coverage=values.coverage.to_list(),
                                   distribution=bool(np.median(rho) <= 1 and max(rho) <= 1.5),
                                   dispersion=(bool(.8 <= np.median(var) <= 1.25)
                                               if all(var_controls[block].values()) else None))
        grades = dict(legality=bool(quality.median() >= .95),
                      distribution=all(v["distribution"] for v in sections.values()),
                      dispersion=(all(v["dispersion"] for v in sections.values())
                                  if all(all(v.values()) for v in var_controls.values()) else None),
                      copy=copies[arm]["passed"] if copy_controls else None,
                      time=all(times[arm][k]["inside"] for k in l1.TIME_GATE) if time_control else None)
        gates[arm] = all(grades.values())
        joint.append(score[score.arm.eq(arm) & score.block.eq("joint")].sort_values("fold").rho.to_list())
        details[arm] = dict(gates=grades, blocks=sections, legality=quality.to_list(),
                            roster_orders=truth_order.to_list())
    step, model = l1.selection(gates, joint)
    return dict(rule=step, model=model, arms=details, joint=dict(J=joint[0], B=joint[1]),
                time=times, copy=copies, copy_reference=float(reference.min()),
                controls=dict(variation=var_controls, copy=copy_controls, time=time_control))


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def check_size(out):
    size = sum(p.stat().st_size for p in out.iterdir() if p.is_file() and not p.name.startswith("."))
    if size > CAP:
        raise RuntimeError(f"output cap exceeded: {size} bytes")
    return size


def fit_fingerprint(fitted):
    model, _, sign, reference, matrices, donors, age = fitted
    return sha256(pickle.dumps((model, sign, reference, matrices, donors, age.to_csv(index=False)),
                               protocol=5)).hexdigest()


def verify_fold_isolation(out, tree, measurements, dt):
    rows = []
    for fold, held in enumerate(FOLDS, 1):
        train = tuple(e for e in COHORT if e not in held)
        original = fit_fingerprint(fit_fold(tree, measurements, train, dt))
        for embryo in held:
            data, moments, times, radial, bases = measurements[embryo]
            change = replace(data, position=data.position + 100., share=data.share * .5,
                             shell=data.shell + .5, events=data.events + 100)
            moments = [row | dict(age=-10., **{c: row[c] + 100 for c in (*v4run.COORD, *v5.LOG)})
                       for row in moments]
            mutated = measurements | {embryo: (change, moments, times + 100., radial * .5, bases)}
            actual = fit_fingerprint(fit_fold(tree, mutated, train, dt))
            rows.append(dict(fold=fold, held_embryo=embryo, original=original,
                             after_mutation=actual, equal=original == actual))
    append_csv(out, "fold_fit_isolation", pd.DataFrame(rows))
    assert all(row["equal"] for row in rows), "held embryo changed fitted parameters"


def run_skeletons(project, out, tree, measurements, due):
    if (out / "decision_skeleton.json").exists():
        raise FileExistsError("skeleton scores already exist")
    selected, parameters, free = {}, {}, []
    append_csv(out, "lineage", pd.DataFrame([
        dict(cell=i, name=name, mother=tree.names[tree.parents[i]] if i in tree.parents else None,
             root=tree.names[tree.branches[i]], terminal=i in tree.tips)
        for i, name in enumerate(tree.names)]))
    verify_fold_isolation(out, tree, measurements, project.dt_min_group1)
    for fold in range(1, len(FOLDS) + 1):
        selected[fold], parameters[fold], _, counts = fold_experiment(
            out, fold, tree, measurements, project.dt_min_group1, due)
        free.append(dict(fold=fold, training=len(COHORT) - len(FOLDS[fold - 1]), **counts))
        check_size(out)
    decision = decisions(out)
    write_json(out / "decision_skeleton.json", clean_json(decision))
    write_json(out / "parameter_counts.json", free)
    return selected, parameters


def honest_topology(grid, names, shell, core):
    named = np.ones(max(names) + 1, dtype=bool)
    named[0] = False
    boundary, _, _, a, b = v5._mechanism_faces(grid, shell, core, named)
    ca, cb = grid.ravel()[a], grid.ravel()[b]
    touch = np.bincount(ca, minlength=len(named)) + np.bincount(cb, minlength=len(named))
    topology = {}
    exterior = ~shell | core
    boxes = ndimage.find_objects(grid, max_label=len(names))
    for code, cell in names.items():
        box = boxes[code - 1]
        if box is None:
            topology[cell] = (False, False)
            continue
        mask = grid[box] == code
        cavity = np.any(ndimage.binary_fill_holes(mask) & ~mask & ~exterior[box])
        neighbor = np.unique(np.r_[cb[ca == code], ca[cb == code]])
        enclosed = boundary[code] > 0 and boundary[code] == touch[code] and len(neighbor) == 1
        topology[cell] = (enclosed, bool(cavity))
    return topology


def corrected_quality(grid, names, shell, core, quality, reference=None):
    predicted = honest_topology(grid, names, shell, core)
    if reference is None:
        reference = {}
    additions = {name: tuple(flag and not old for flag, old in zip(row, reference.get(name, (False, False))))
                 for name, row in predicted.items()}
    enclosed = [name for name, (flag, _) in additions.items() if flag]
    cavity = [name for name, (_, flag) in additions.items() if flag]
    failures = [flag for flag in v2run.PASS_FIELDS if not quality[flag]]
    if enclosed:
        failures.append("new_enclosed")
    if cavity:
        failures.append("new_cavity")
    return dict(corrected_ok=not failures, failures=";".join(failures),
                enclosed_cells=";".join(enclosed), cavity_cells=";".join(cavity))


def parametric_loo(measurements, held, donor_signs):
    train = [e for e in COHORT if e != held]
    p = [reorient_radial(measurements[e][3], donor_signs[e]) for e in train]
    shape_time, average = l1.fit_shell(p, [measurements[e][2] for e in train])
    one = measurements[held][0]
    mark = one.shell.mean(axis=0)
    return l1.Shell(shape_time, average, np.r_[mark[0], mark[1:3] - mark[3]])


def reconstruct_real(embryo, task, selected, payload, shell_model, frames_base, zero, dt,
                     arms, due, replay=None):
    tables = defaultdict(list)
    with e5run.within(due):
        for t in selected:
            plan, _, filled, names, origin, moments, _, shell, core, native = v4run.native_frame(task, t)
            roster = list(names.values())
            sites = np.asarray([moments[n][1] for n in roster])
            counts = [moments[n][0] for n in roster]
            readout = v4.face_readouts(filled, names, shell)
            true = rc.observe(filled, names, origin, shell, core, use_reads=())
            true.contacts["d050"] = readout["orthogonal"][0]
            true_topology = honest_topology(filled, names, shell, core)
            _, age, scale, *_ = v5run.frame_parameters(t, plan["band"], roster, payload, True)
            for decoding, replacement in arms:
                started = perf_counter()
                if replacement == "P":
                    center, _, _, _ = frames_base[t]
                    orientation = payload[3][t] * payload[4]
                    mask, low = shell_model.rasterize((t - zero) * dt, center, orientation, rc.GRID)
                    cavity = np.zeros_like(mask)
                    domain = mask
                    observation_origin = tuple(np.asarray(origin) + low)
                    xyz = sites - low * rc.GRID
                else:
                    mask = shell
                    cavity = core if replacement == "H" else np.zeros_like(shell)
                    observation_origin = origin
                    domain = native if replacement == "H" else shell
                    xyz = sites
                target = scaled_targets(counts, int(domain.sum()))
                metric = v5.scale_metric(age, scale) if decoding == "ST" else age
                _, _, labels, quality = v5run.partitions(domain, xyz, target, metric, names, mask, cavity)
                seconds = perf_counter() - started
                corrected = corrected_quality(labels, names, mask, cavity, quality, true_topology)
                method = f"{replacement}_{decoding}"
                key = v2run.frame_key(plan, method)
                tables["level2_quality"].append(key | quality | corrected | dict(seconds=seconds))
                obs = rc.observe(labels, names, observation_origin, mask, cavity, use_reads=())
                reads = v4.face_readouts(labels, names, mask)
                obs.contacts["d050"] = reads["orthogonal"][0]
                v4run.obs_records(tables, key, obs, reads, quality["hard_ok"])
                v4run.points_record(tables, key, true, obs, readout, reads, v4run.output_axes(filled, names),
                                    quality)
                if replay is not None:
                    points_ref, qual_ref = replay
                    q = qual_ref[embryo, t, decoding]
                    hard_ok, q_diff, q_max = e5run.parity(quality, q, e5run.QC_FIELDS)
                    for row in tables["frames"][-2:]:
                        mode = row["readout"]
                        old = points_ref[embryo, t, decoding, mode]
                        score_ok, missed, maximum = e5run.parity(
                            row, old, (*e5run.POINTS, "centroid_rms_um"))
                        tables["h_replay"].append(key | dict(readout=mode, quality_ok=hard_ok,
                            score_ok=score_ok, quality_diff=q_diff, score_diff=missed,
                            max_quality_delta=q_max, max_score_delta=maximum))
    return dict(tables)


def real_control(project, out, tasks, measurements, due, workers):
    source = project.repo_root / v5run.OUT
    points, quality = [v5run.load(source, table).query("method in ['T', 'ST']")
                       for table in ("frames", "quality")]
    manifest = v5run.load(source, "plan")
    assert len(manifest) == 511 and set(manifest.embryo) == set(v5run.HELD), "v5 frozen cohort mismatch"
    assert not manifest.duplicated(["embryo", "frame"]).any(), "duplicate v5 frame"
    payload, _, _ = v5run.parameters(project, source)
    donors = v5run.load(source, "donor_signs")
    missing = set(COHORT) - set(donors.donor)
    assert not missing, f"missing donor signs: {missing}"
    ref = (points.set_index(["embryo", "frame", "method", "readout"]).to_dict("index"),
           quality.set_index(["embryo", "frame", "method"]).to_dict("index"))
    dt = project.dt_min_group1
    embryos = sorted(v5run.HELD)
    frames = {e: sorted(manifest[manifest.embryo.eq(e)].frame) for e in embryos}
    zeros = {e: next(t for t in sorted(tasks[e][0]) if tasks[e][0][t]["n_cells"] >= 8) for e in embryos}
    models = {e: parametric_loo(measurements, e,
        {r.donor:v5run.numeric_sign(r.sign) for r in donors[donors.target.eq(e)].itertuples()}) for e in embryos}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replay_jobs = []
        for e in embryos:
            t = frames[e][(len(frames[e]) - 1) // 2]
            one = ({k:v for k,v in ref[0].items() if k[:2] == (e, t)},
                   {k:v for k,v in ref[1].items() if k[:2] == (e, t)})
            replay_jobs.append(pool.submit(reconstruct_real, e, tasks[e], [t], payload[e], models[e],
                measurements[e][4], zeros[e], dt, [("T", "H"), ("ST", "H")], due, one))
        replayed = [job.result() for job in replay_jobs]
        replay_table = pd.DataFrame(row for batch in replayed for row in batch["h_replay"])
        append_csv(out, "h_replay", replay_table)
        if len(replay_table) != 56 or not replay_table[["quality_ok", "score_ok"]].to_numpy().all():
            write_json(out / "real_control_status.json", dict(h_replay=False, hard_stop=True))
            return False
        replay_timing = pd.DataFrame(row for batch in replayed for row in batch["level2_quality"])
        estimate = replay_timing.seconds.quantile(.9) * 511 * 4 * 1.5 / workers
        remaining = due - time()
        modes = ("T", "ST") if estimate + 1200 < remaining else ("T",)
        write_json(out / "decoder_budget.json", dict(replay_p90=float(replay_timing.seconds.quantile(.9)),
                   estimated_seconds=float(estimate), remaining_seconds=remaining, decoders=modes,
                   reserve_seconds=1200))
        variants = [(mode, repl) for mode in modes for repl in ("N", "P")]
        pending = {pool.submit(reconstruct_real, e, tasks[e], frames[e], payload[e], models[e],
                               measurements[e][4], zeros[e], dt, variants, due):e for e in embryos}
        rows = defaultdict(list)
        for job in as_completed(pending):
            e = pending[job]
            for key, values in job.result().items():
                rows[key].extend(values)
            print(f"Section 5: {e}, {len(frames[e])} frames × {len(variants)} arms", flush=True)
    with e5run.within(due):
        summarize_real_control(project, out, manifest, rows, modes, quality)
        check_size(out)
    return True


def summarize_real_control(project, out, manifest, rows, modes, old_quality):
    q = pd.DataFrame(rows["level2_quality"])
    assert not q.duplicated(["embryo", "frame", "method"]).any()
    assert len(q) == 511 * len(modes) * 2, "missing N/P frames"
    append_csv(out, "level2_quality", q)
    # Keep original v5 score support for H. New corrected topology gates are reported separately.
    for table in ("observations", "contacts", "net_frames", "shapes"):
        new = pd.DataFrame(rows[table])
        new = new.merge(q[["embryo", "frame", "method", "corrected_ok"]],
                        on=["embryo", "frame", "method"], validate="many_to_one")
        rows[table] = new.assign(usable=new.corrected_ok)
    points = pd.DataFrame(rows["frames"])
    append_csv(out, "level2_points", points)
    cells = pd.read_csv(project.derived_dir / "cells.csv", usecols=["embryo", "cell", "mother"])
    shuffle = v5run.load(project.repo_root / v4run.OLD[1], "shuffle_order").set_index(
        ["embryo", "frame"]).source.to_dict()
    times, areas = v4run.temporal(out, manifest, cells, rows["observations"], rows["contacts"], shuffle)
    features = v4run.features(manifest, rows["net_frames"], rows["shapes"], times, areas)
    source = project.repo_root / v5run.OUT
    old_features = v5run.load(source, "features").query("method in ['truth', 'T', 'ST']")
    features = pd.concat([old_features, features[features.method.ne("shuffle")]], ignore_index=True)
    append_csv(out, "features_level2", features)
    groups, splits, coords, *_ = v4run.frozen(project)
    old_scores = v5run.load(source, "population_summary").query("method in ['T', 'ST']")
    score, draws = [], []
    for readout, stage, family in product(v4.MODES, v4run.BANDS, v4run.v3.FAMILIES):
        vectors = v4run.align_vectors(features, readout, stage, family, coords)
        a = vectors["truth"].to_numpy()
        info = dict(readout=readout, band=stage, family=family)
        for decoder in modes:
            baseline = old_scores[(old_scores.method == decoder) & (old_scores.readout == readout) &
                                  (old_scores.band == stage) & (old_scores.family == family)].iloc[0]
            score.append(info | dict(method=f"H_{decoder}", rho=baseline.rho, beta=baseline.beta,
                                     dispersion_ratio=baseline.dispersion_ratio, missing=baseline.missing))
            for arm in ("N", "P"):
                method = f"{arm}_{decoder}"
                b = vectors[method].to_numpy()
                missing = int(np.count_nonzero(~np.isfinite(a) | ~np.isfinite(b)))
                one = info | dict(method=method, missing=missing)
                if missing:
                    score.append(one | dict(rho=np.nan))
                    continue
                cache = v4run._distance_cache(a, b)
                score.append(one | v4run._value(cache, a, b, splits))
                left, right = v4run._split_weights(splits, len(a))
                d, e, f = cache
                draws.append(groups[["draw"]].assign(**one, reference=v4run._energy(d, d, d, left, right),
                                                      energy=v4run._energy(d, e, f, left, right)))
    results = pd.DataFrame(score)
    append_csv(out, "score_level2", results)
    append_csv(out, "groups_level2_ids", groups)
    append_csv(out, "groups_level2", pd.concat(draws, ignore_index=True))
    summarize_core_shell(out, results, q, modes, old_quality, times)


def summarize_core_shell(out, scores, quality, modes, old_quality, times):
    verdict = {}
    for decoder in modes:
        old = old_quality[old_quality.method.eq(decoder)].set_index(["embryo", "frame"])
        sub = quality[quality.method.str.endswith(f"_{decoder}")].copy()
        failed = {name: int((~sub[sub.method.eq(f"{name}_{decoder}")].corrected_ok).sum())
                  for name in ("N", "P")}
        hard_h = old.hard_ok & ~old.new_enclosed
        new_n = sub[sub.method.eq(f"N_{decoder}")].set_index(["embryo", "frame"]).corrected_ok
        added = int((hard_h & ~new_n).sum())
        readouts, delta = {}, {}
        for mode in v4.MODES:
            score = scores[(scores.readout == mode) & (scores.band == "all")]
            tab = score.pivot(index="family", columns="method", values="rho")
            delta[mode] = {f: dict(H=float(row[f"H_{decoder}"]), N=float(row[f"N_{decoder}"]),
                                    P=float(row[f"P_{decoder}"]))
                           for f, row in tab.iterrows()}
            core = tab[f"N_{decoder}"] - tab[f"H_{decoder}"]
            shell = tab[f"P_{decoder}"] - tab[f"N_{decoder}"]
            readouts[mode] = dict(core=bool(core.notna().all() and core.abs().le(.05).all() and not added),
                                  shell=bool(shell.notna().all() and shell.le(.10).all() and failed["P"]/511 <= .01))
        temporal = times[times.lag.eq(1) & times.method.isin([f"N_{decoder}", f"P_{decoder}"])]
        # Weighted Jaccard among adjacent frames, reported directly as a smoothing diagnostic.
        smooth = temporal.groupby(["readout", "method"]).weighted_jaccard.median().unstack()
        verdict[decoder] = dict(hard_failures={"H": int((~hard_h).sum()), **failed}, new_n=added,
                                pass_by_readout=readouts, rho=delta,
                                temporal_jaccard=smooth.to_dict() if not smooth.empty else {})
    write_json(out / "real_control_status.json", dict(h_replay=True, modes=modes, results=clean_json(verdict)))


def integer_targets(shares, total):
    # Binary floating-point shares have commensurable denominators.
    ratios = [float(s).as_integer_ratio() for s in shares]
    common = max(denominator for _, denominator in ratios)
    counts = [numerator * (common // denominator) for numerator, denominator in ratios]
    return scaled_targets(counts, total)


def trial_fold(fold, arm, tree, generated, shell, tensor, age_prior, dt, due):
    rows, panels = [], {}
    ages = {}
    active = generated.active
    stages = {stage: int(np.flatnonzero(active.sum(axis=1) == stage)[0])
              for stage in l1.STAGES if np.any(active.sum(axis=1) == stage)}
    prior = age_prior.set_index(["band", "cell"]).to_dict("index")
    with e5run.within(due):
        for j, t in enumerate(generated.frames):
            start = perf_counter()
            cells = np.flatnonzero(active[j])
            names = dict(enumerate([tree.names[i] for i in cells], 1))
            observed = list(names.values())
            for i, name in zip(cells, observed, strict=True):
                ages[t, name] = (t - ages.setdefault(name, t)) * dt if i not in tree.roots else np.nan
            stage = band(len(cells))
            base = {int(t): np.eye(3)}
            payload = tensor, {}, prior, base, np.ones(3), ages
            row = dict(fold=fold, arm=arm, sample=1, frame=t, minutes=t * dt, n_cells=len(cells))
            try:
                shell_mask, low = shell.rasterize(t * dt, np.zeros(3), np.eye(3), rc.GRID)
                core = np.zeros_like(shell_mask)
                sites = generated.position[j, cells] - low * rc.GRID
                shares = generated.share[j, cells]
                targets = integer_targets(shares, int(shell_mask.sum()))
                _, metric, *_ = v5run.frame_parameters(t, stage, observed, payload, True)
                _, _, labels, q = v5run.partitions(shell_mask, sites, targets, metric, names, shell_mask, core)
                row |= q | corrected_quality(labels, names, shell_mask, core, q)
                if j in stages.values():
                    stage_id = next(k for k, index in stages.items() if index == j)
                    panels[stage_id] = (labels[:, :, -low[2]].T.copy(), low[:2])
            except (ValueError, FloatingPointError) as exc:
                row |= dict(corrected_ok=False, failures=f"{type(exc).__name__}: {exc}")
            rows.append(row | dict(seconds=perf_counter() - start))
    return rows, panels


def render_trial(path, panels, tree):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.colors import ListedColormap

    possible_fonts = (Path("/System/Library/Fonts/PingFang.ttc"),
                      Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                      Path("/System/Library/Fonts/Supplemental/Songti.ttc"))
    font = next((font_manager.FontProperties(fname=p) for p in possible_fonts if p.exists()), None)
    fig, axes = plt.subplots(4, 4, figsize=(10, 7.4), layout="constrained")
    bounds = [np.r_[low - .5, low - .5 + np.array(image.shape[::-1])] * rc.GRID
              for group in panels.values() for image, low in group.values()]
    if bounds:
        extent = np.array(bounds)
        lower, upper = extent[:, :2].min(axis=0), extent[:, 2:].max(axis=0)
    else:
        lower, upper = np.full(2, -1.), np.ones(2)
    colors = ListedColormap([(1, 1, 1, 1), *plt.colormaps["turbo"](np.linspace(.05, .95, len(tree.tips)))])
    for f, row in enumerate(axes, 1):
        for stage, ax in zip(l1.STAGES, row, strict=True):
            one = panels[f].get(stage)
            ax.set(xticks=[], yticks=[], xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal")
            if one is None:
                ax.text(.5, .5, "无该阶段", transform=ax.transAxes, ha="center", va="center", fontproperties=font)
            else:
                data, low = one
                left, bottom = (low - .5) * rc.GRID
                dy, dx = np.asarray(data.shape) * rc.GRID
                ax.imshow(data, origin="lower", extent=(left, left + dx, bottom, bottom + dy),
                          cmap=colors, vmin=0, vmax=len(tree.tips), interpolation="nearest")
            if f == 1:
                ax.set_title(f"{stage} 细胞", fontproperties=font)
            if stage == l1.STAGES[0]:
                ax.set_ylabel(f"折 {f}", fontproperties=font)
    ax = axes[-1, 0]
    start = lower + (upper - lower) * .06
    ax.plot([start[0], start[0] + 10], [start[1], start[1]], color="#222222", lw=2)
    ax.text(start[0] + 5, start[1] + .7, "10 μm", ha="center", fontsize=8)
    fig.suptitle("流程检查，不是结果", fontproperties=font, fontsize=16)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if path.stat().st_size > 2_000_000:
        raise RuntimeError("trial PNG exceeds the registered 2 MB cap")


def trial_decode(out, tree, selected, parameters, dt, due, workers):
    skeleton = json.loads((out / "decision_skeleton.json").read_text())
    arm = skeleton["model"] or "B"
    real = pd.read_csv(out / "level2_quality.csv.gz")
    observations = sum(len(selected[f][arm][0].frames) for f in selected)
    p90 = real.loc[real.method.eq("P_T"), "seconds"].quantile(.9)
    estimated = 1.5 * observations * p90 / min(workers, len(FOLDS))
    remaining = due - time()
    allowed = bool(estimated + 300 < remaining)
    write_json(out / "trial_budget.json", dict(run=allowed, seconds_left=remaining,
                                               estimated_seconds=float(estimated), reserve_seconds=300))
    if not allowed:
        return
    panels = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(FOLDS))) as pool:
        jobs = {pool.submit(trial_fold, fold, arm, tree, *selected[fold][arm], *parameters[fold], dt, due):fold
                for fold in selected}
        for job in as_completed(jobs):
            fold = jobs[job]
            rows, panels[fold] = job.result()
            common = ["fold", "arm", "sample", "frame", "minutes", "n_cells", "corrected_ok", "failures",
                      "enclosed_cells", "cavity_cells", "hard_ok", *v2run.PASS_FIELDS, "solver_max",
                      "solver_evals", "max_target_error", "seconds"]
            append_csv(out, "trial_frames", pd.DataFrame(rows).reindex(columns=common))
            print(f"Section 6: fold {fold}, {len(rows)} frames", flush=True)
    render_trial(out / "trial_sections.png", panels, tree)
    check_size(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--skeleton-only", action="store_true")
    parser.add_argument("--real-control-only", action="store_true")
    parser.add_argument("--trial-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--scratch", type=Path, help="Directory for staging files when using split phases")
    args = parser.parse_args()
    project = v4run.load_config()
    out = project.repo_root / OUT
    scratch = args.scratch or out
    proof = json.loads((out / "opening_proof.json").read_text())
    assert v5run.digest(out / "preregistration.md") == proof["preregistration"], "registration was changed"
    assert time() < proof["epoch"] + DEADLINE, "registered deadline elapsed"
    assert project.embryos == COHORT, "wrong cohort"
    tasks = prepare(project)
    try:
        tree, audit = assert_data(project, tasks)
    except AssertionError as problem:
        write_json(out / "audit_failure.json", dict(error=str(problem), epoch=time()))
        raise
    pd.DataFrame(audit).to_csv(out / "data_audit.csv.gz", index=False)
    print(f"Data audit passed for {len(audit)} embryos and {sum(r['frames'] for r in audit)} frames", flush=True)
    if args.audit_only:
        return
    if args.collect_only:
        collected = collect(project, tasks, tree, proof["epoch"] + DEADLINE, args.workers)
        with (scratch / ".measurements.pkl").open("xb") as stream:
            pickle.dump(collected, stream)
        return
    if args.skeleton_only:
        with (scratch / ".measurements.pkl").open("rb") as stream:
            measurements = pickle.load(stream)
        selected, parameters = run_skeletons(project, out, tree, measurements, proof["epoch"] + DEADLINE)
        with (scratch / ".selected.pkl").open("xb") as stream:
            pickle.dump((selected, parameters), stream)
        return
    if args.real_control_only:
        with (scratch / ".measurements.pkl").open("rb") as stream:
            measurements = pickle.load(stream)
        real_control(project, out, tasks, measurements, proof["epoch"] + DEADLINE, args.workers)
        return
    if args.trial_only:
        status = json.loads((out / "real_control_status.json").read_text())
        if status["h_replay"]:
            with (scratch / ".selected.pkl").open("rb") as stream:
                selected, parameters = pickle.load(stream)
            trial_decode(out, tree, selected, parameters, project.dt_min_group1,
                         proof["epoch"] + DEADLINE, args.workers)
        return
    due = proof["epoch"] + DEADLINE
    measurements = collect(project, tasks, tree, due, args.workers)
    selected, parameters = run_skeletons(project, out, tree, measurements, due)
    if real_control(project, out, tasks, measurements, due, args.workers):
        trial_decode(out, tree, selected, parameters, project.dt_min_group1, due, args.workers)
    check_size(out)


if __name__ == "__main__":
    main()
