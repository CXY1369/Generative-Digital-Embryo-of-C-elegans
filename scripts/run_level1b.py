#!/usr/bin/env python3
"""Run the registered level 1b experiment and honor its pre-model gate."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import pickle
import os
import sys
from itertools import product
from pathlib import Path
from time import perf_counter, time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from embryo4d.mainline import level1 as prior, level1b as model
import run_level1 as r1
from run_recon_ceiling import digest, write_json

OUT = Path("runs/mainline_dev/level1_r1b")
PRIOR = Path("runs/mainline_dev/level1_r1")
DEADLINE = 9000
PLAN = Path("docs/plans/2026-12-22-level1-r1b-dispatch-GPT-Sol-claude.md")


def load(root, name, **kwargs):
    return pd.read_csv(root / f"{name}.csv.gz", **kwargs)


def truth_only(root, name):
    return pd.concat([part[part.arm.eq("truth")] for part in pd.read_csv(
        root / f"{name}.csv.gz", chunksize=100_000, dtype={"sample": str})], ignore_index=True)


def read_truth(root):
    points = truth_only(root, "skeletons")
    shells = truth_only(root, "shell_frames")
    events = truth_only(root, "skeleton_events").set_index(["fold", "sample"])
    roster = load(root, "lineage").sort_values("cell")
    names = roster.name.to_numpy()
    mothers = dict(roster.dropna(subset=["mother"])[["name", "mother"]].itertuples(index=False, name=None))
    fp = load(root, "radial")
    timing = load(root, "window_parameters")
    folds, templates, lineage = {}, {}, None
    for fold, group in points.groupby("fold"):
        observations = {}
        for name, rows in group.groupby("sample"):
            frame_shell = shells[(shells.fold == fold) & shells["sample"].eq(name)].sort_values("frame")
            frames = frame_shell.frame.to_numpy()
            assert np.array_equal(frames, np.arange(frames[0], frames[-1] + 1)), (fold, name)
            xy = np.full((len(frames), len(names), 3), np.nan)
            v = np.full(xy.shape[:2], np.nan)
            j, i = rows.frame - frames[0], rows.cell
            xy[j, i] = rows[["x", "y", "z"]]
            v[j, i] = rows.share
            tree = prior.Lineage.from_rosters([set(names[row]) for row in np.isfinite(v)], mothers)
            if lineage is None:
                lineage = tree
            assert tree == lineage, (fold, name)
            actual = events.loc[fold, name]
            ev = np.array([actual[names[i]] for i in tree.events], dtype=int)
            begin, end = tree.bounds(ev, frames[0], frames[-1] + 1)
            assert np.array_equal(np.isfinite(v), (frames[:, None] >= begin) & (frames[:, None] < end))
            data = prior.Skeleton(frames, xy, v, frame_shell[["log_volume", "log_axis0", "log_axis1",
                                                             "log_axis2"]].to_numpy(), ev, int(actual["tail"]))
            # r1 exported nine significant digits. Recover the per-frame unit-sum shares.
            v /= np.nansum(v, axis=1, keepdims=True)
            observations[name] = data
        assert set(observations) == set(r1.COHORT)
        bands = timing[timing.fold.eq(fold)].set_index("band").loc[list(prior.BANDS)]
        radii = fp[fp.fold.eq(fold)].sort_values("direction")[list(prior.BANDS)].to_numpy().T
        templates[fold] = (bands.time.to_numpy(), radii.reshape((3, *prior.DIRECTIONS.shape[:2])),
                           int(bands.start.iat[0]))
        folds[fold] = observations
    return lineage, folds, templates


def time_evidence(rows):
    statistics = pd.DataFrame(rows)
    observed = statistics[statistics.kind.eq("original")]
    checks = []
    for field in prior.TIME_METRICS:
        low, high = observed[field].quantile([.1, .9])
        reconstructed = statistics.loc[statistics.kind.eq("reconstructed"), field].median()
        shuffled = statistics.loc[statistics.kind.eq("shuffle"), field].median()
        checks.append(dict(metric=field, gate=field in prior.TIME_GATE, low=low, high=high,
                           original=observed[field].median(), reconstructed=reconstructed,
                           shuffled=shuffled, inside=bool(low <= reconstructed <= high),
                           shuffled_inside=bool(low <= shuffled <= high)))
    return statistics, pd.DataFrame(checks)


def truth_check(out, tree, folds, templates, dt):
    legality, timing, controls, copy, clipping = [], [], [], [], []
    for fold, held in enumerate(r1.FOLDS, 1):
        train = tuple(e for e in r1.COHORT if e not in held)
        data = folds[fold]
        times, patterns, _ = templates[fold]
        near_limit = min(prior.min_distance(data[e]) for e in train) / 2
        for i, name in enumerate(held, 1):
            truth = data[name]
            shell = prior.Shell(times, patterns, model.shell_marks(truth))
            reconstructed, clips = model.reconstruct_truth(truth, shell, dt)
            # Compression changes only coordinates. The split mass and actual
            # recorded frame shares are carried over from the original skeleton.
            closure = np.zeros((len(tree.events), 1))
            frame, failure, cell, near = prior.legality(tree, reconstructed, shell, closure, near_limit, dt)
            legality.append(dict(fold=fold, embryo=name, legal=not failure, frame=frame, reason=failure,
                                 cell=cell, near=near, clipped=len(clips)))
            clipping.extend(dict(fold=fold, embryo=name, frame=t, cell=tree.names[c], rho=r)
                            for t, c, r in clips)
            order = prior.random_stream(fold, i, 3).permutation(len(truth.frames))
            for kind, body, perm in (("original", truth, None), ("reconstructed", reconstructed, None),
                                     ("shuffle", reconstructed, order)):
                timing.append(dict(fold=fold, embryo=name, kind=kind) | prior.time_scores(tree, body, dt, perm))
        features = [prior.features(tree, data[e], dt) for e in (*train, *held)]
        blocks = []
        for name in prior.BLOCKS:
            raw = np.stack([f[name] for f in features])
            weights = prior.Standardization.fit(raw[:len(train)])
            scaled = weights.apply(raw)
            blocks.append(scaled)
            expected = {0.: "small", .5: "small", 1.: "pass", 1.5: "large"}
            for mult, value in model.dispersion_controls(scaled[:len(train)]).items():
                actual = model.variation_grade(value)
                controls.append(dict(fold=fold, block=name, multiplier=mult, ratio=value, grade=actual,
                                     expected=expected[mult], ok=actual == expected[mult]))
        complete = np.concatenate(blocks, axis=1) / 2
        library = complete[:len(train)]
        reference = complete[len(train):]
        numbers = np.arange(1, prior.SAMPLES + 1)
        original = library[(numbers - 1) % len(train)]
        perturb = np.stack([prior.random_stream(fold, int(i), 2).normal(size=library.shape[1])
                            for i in numbers])
        noise = np.concatenate([np.full(b.shape[1], .05 / 2 / np.sqrt(b.shape[1])) for b in blocks])
        for label, values, ids in (("truth", reference, held), ("copy", original, numbers),
                                   ("near_copy", original + perturb * noise, numbers)):
            copy.extend(dict(fold=fold, arm=label, sample=i, nearest_training=d)
                        for i, d in zip(ids, prior.nearest(values, library), strict=True))
    time_rows, metrics = time_evidence(timing)
    legal, control, distances = map(pd.DataFrame, (legality, controls, copy))
    gate = metrics[metrics.gate]
    reference = distances.loc[distances.arm.eq("truth"), "nearest_training"].to_numpy()
    copy_checked = {}
    for label in ("copy", "near_copy"):
        values = distances.loc[distances.arm.eq(label), "nearest_training"].to_numpy()
        fraction, exact, passed = prior.copy_check(values, reference)
        copy_checked[label] = dict(fraction=fraction, exact=exact, detected=not passed)
    for name, table in (("selfcheck_legality", legal), ("selfcheck_time", time_rows),
                        ("selfcheck_time_gates", metrics), ("selfcheck_variation", control),
                        ("selfcheck_copy", distances),
                        ("selfcheck_clipping", pd.DataFrame(clipping, columns=["fold","embryo","frame","cell","rho"]))):
        table.to_csv(out / f"{name}.csv.gz", index=False)
    status = dict(legal=int(legal.legal.sum()), total=len(legal),
                  time=bool(gate.inside.all()), time_failed=gate.loc[~gate.inside, "metric"].to_list(),
                  variation=bool(control.ok.all()), copy=copy_checked,
                  shuffle=bool(not gate.shuffled_inside.all()), clipped=len(clipping),
                  nearest_reference_min=float(reference.min()))
    status["passed"] = (status["legal"] == status["total"] and status["time"] and status["variation"]
                        and status["shuffle"] and all(v["detected"] for v in copy_checked.values()))
    return status


def fit_fold(tree, all_eyes, held, template, dt):
    return model.fit(tree, [all_eyes[e] for e in r1.COHORT if e not in held], template, dt)


def save_parameters(out, fold, fitted):
    tree = fitted.tree
    labels = [f"position/{n}/{a}/{k}" for n in tree.names for a in model.AGES for k in range(3)]
    labels += [f"clock/{tree.names[i]}" for i in tree.events]
    labels += prior.feature_labels(tree)["share"][-3:] + prior.feature_labels(tree)["share"][:-3]
    labels += ["volume", "axis0_over2", "axis1_over2"]
    f = fitted.factors
    r1.append_csv(out, "parameters", pd.DataFrame(dict(fold=fold, coordinate=labels, mean=f.mean,
        loading0=f.loadings[:, 0], loading1=f.loadings[:, 1],
        sd_J=np.r_[fitted.noise["J"].path_sd.ravel(), fitted.noise["J"].mark_sd],
        sd_B=np.r_[fitted.noise["B"].path_sd.ravel(), fitted.noise["B"].mark_sd])))
    for arm, noise in fitted.noise.items():
        r1.append_csv(out, "path_corr", pd.DataFrame(noise.path_corr).assign(fold=fold, arm=arm, age=model.AGES))
        cols = ["midpoint_sd", "separation_sd", "midpoint_separation_corr", "parent_corr_effective",
                "parent_corr_at_fit"]
        info = [dict(mother=tree.names[i], axis=k, share=fitted.fraction[j])
                | dict(zip(cols, noise.bridge[j, :, k], strict=True))
                for j, i in enumerate(tree.events) for k in range(3)]
        r1.append_csv(out, "split_parameters", pd.DataFrame(info).assign(fold=fold, arm=arm))
    r1.append_csv(out, "clock_parameters", pd.DataFrame([
        dict(fold=fold, arm=arm, corr=n.clock_corr, tail_mean=fitted.tail[0], tail_sd=fitted.tail[1],
             start=fitted.start, dt=fitted.dt)
        for arm, n in fitted.noise.items()]))
    r1.append_csv(out, "radial", pd.DataFrame(fitted.radial.reshape(3, -1).T, columns=prior.BANDS)
                  .assign(fold=fold, direction=np.arange(fitted.radial.size // 3)))
    r1.append_csv(out, "shell_times", pd.DataFrame(dict(fold=fold, band=prior.BANDS, time=fitted.shape_times)))
    r1.append_csv(out, "root_share_curves", pd.DataFrame(fitted.balance, columns=[tree.names[i]
        for i in tree.roots[:-1]]).assign(fold=fold, age=prior.AGES))
    r1.append_csv(out, "split_share_curves", pd.DataFrame(fitted.splits.T, columns=[tree.names[i]
        for i in tree.events]).assign(fold=fold, age=prior.AGES))


def geometry_diagnostics(tree, skeleton):
    nearest, jump = [], []
    for frame in skeleton.position:
        xyz = frame[np.isfinite(frame[:, 0])]
        if len(xyz) > 1:
            nearest.extend(np.min(np.where(np.eye(len(xyz), dtype=bool), np.inf, cdist(xyz, xyz)), axis=1))
    for i in tree.events:
        a, b = tree.children[i]
        if all(skeleton.visible(c).size for c in (i, a, b)):
            j = skeleton.visible(a)[0]
            if skeleton.active[j, b]:
                midpoint = np.average(skeleton.position[j, [a, b]], weights=skeleton.share[j, [a, b]], axis=0)
                jump.append(np.linalg.norm(midpoint - skeleton.sites(i)[-1]))
    return dict(nearest_p10=np.quantile(nearest, .1) if nearest else np.nan,
                nearest_median=np.median(nearest) if nearest else np.nan,
                nearest_p90=np.quantile(nearest, .9) if nearest else np.nan,
                bridge_median=np.median(jump) if jump else np.nan)


def evaluate_fold(out, fold, tree, fitted, truth, held, dt, due):
    train = tuple(e for e in r1.COHORT if e not in held)
    animals = (*train, *held)
    stage_pairs, sisters = prior.branches_at_stages(tree), prior.sister_events(tree)
    check = [prior.joint(tree, truth[e], dt, stage_pairs, sisters)["branch_distance"] for e in train]
    supported = np.any(np.isfinite(check), axis=0)
    stage_pairs = [pair for pair, keep in zip(stage_pairs, supported, strict=True) if keep]
    joint_labels = dict(branch_distance=[f"{s}/{tree.names[a]}/{tree.names[b]}" for s, a, b in stage_pairs],
                        split_shell=[f"{tree.names[i]}/{j}" for i in tree.events for j in range(3)] +
                                    ["axis0_over2", "axis1_over2"],
                        sister_period=[f"{tree.names[a]}/{tree.names[b]}" for a, b in sisters])
    labels = prior.feature_labels(tree) | joint_labels
    near = min(prior.min_distance(truth[e]) for e in train) / 2
    features = {label: defaultdict(list) for label in labels}
    skeletons, shells, events, timing, legality, distances, selected = [], [], [], [], [], [], {}
    for arm, ids in (("truth", animals), ("J", range(1, 257)), ("B", range(1, 257))):
        for sample in ids:
            if time() >= due:
                raise TimeoutError("registered deadline")
            if arm == "truth":
                data = truth[sample]
            else:
                data, shell, closure = fitted.generate(arm, prior.random_stream(fold, sample))
                if sample == 1:
                    selected[arm] = data, shell
                frame, reason, cell, close = prior.legality(tree, data, shell, closure, near, dt)
                legality.append(dict(fold=fold, arm=arm, sample=sample, legal=not reason, failure_frame=frame,
                                     reason=reason, cell=cell, near=close, roster_order=r1.roster_order(data, tree)))
                if arm == "J":
                    order = prior.random_stream(fold, sample, 3).permutation(len(data.frames))
                    timing.append(dict(fold=fold, arm="shuffle", sample=sample) | prior.time_scores(tree, data, dt, order))
            combined = prior.features(tree, data, dt) | prior.joint(tree, data, dt, stage_pairs, sisters)
            for part, value in combined.items():
                features[part][arm].append(value)
            key = dict(fold=fold, arm=arm, sample=sample)
            timing.append(key | prior.time_scores(tree, data, dt))
            distances.append(key | geometry_diagnostics(tree, data))
            skeletons.append(r1.measure_frame_rows(fold, arm, sample, data))
            shells.append(r1.shell_frame_rows(fold, arm, sample, data))
            events.append(np.r_[data.events, data.tail].tolist() + [fold, arm, sample])
    r1.append_csv(out, "skeletons", pd.concat(skeletons, ignore_index=True), fmt="%.8g")
    r1.append_csv(out, "shell_frames", pd.concat(shells, ignore_index=True), fmt="%.8g")
    cols = [tree.names[i] for i in tree.events] + ["tail", "fold", "arm", "sample"]
    r1.append_csv(out, "skeleton_events", pd.DataFrame(events, columns=cols))
    for stem, rows in (("legality", legality), ("time", timing), ("geometry_diagnostics", distances)):
        r1.append_csv(out, stem, pd.DataFrame(rows))
    raw = {part: {arm: np.stack(values) for arm, values in rows.items()} for part, rows in features.items()}
    r1.score_fold(out, fold, train, held, raw, labels)
    for block, rows in raw.items():
        if block not in joint_labels and block != "centroid":
            continue
        std = prior.Standardization.fit(rows["truth"][:len(train)])
        real = std.apply(rows["truth"])
        for arm in ("J", "B"):
            if block in joint_labels:
                score, _, _ = prior.scores(real[:len(train)], real[len(train):], std.apply(rows[arm]),
                                           prior.train_groups(fold, len(train), len(held)))
                r1.append_csv(out, "joint_blocks", pd.DataFrame([dict(fold=fold, block=block, arm=arm) | score]))
            else:
                by_gen = generation_sd(tree, rows["truth"][:len(train)], rows[arm])
                r1.append_csv(out, "generation_sd", by_gen.assign(fold=fold, arm=arm))
    return selected


def generation_sd(tree, observed, generated):
    gen = []
    for i in range(len(tree.names)):
        current, depth = i, 0
        while current in tree.parents:
            current = tree.parents[current]
            depth += 1
        gen.append(depth)
    by = []
    for name, rows in (("truth", observed), ("generated", generated)):
        sd = np.nanstd(rows.reshape(len(rows), len(tree.names), 3, 3), axis=0, ddof=1)
        for depth in sorted(set(gen)):
            for i in range(3):
                by.append(dict(kind=name, generation=depth, axis=i,
                               sd_median=np.nanmedian(sd[np.asarray(gen) == depth, :, i])))
    return pd.DataFrame(by)


def select(skeleton):
    good = {a: all(v["gates"].values()) for a, v in skeleton["arms"].items()}
    j, b = np.asarray(skeleton["joint"]["J"]), np.asarray(skeleton["joint"]["B"])
    advantage = prior.ratio(np.median(b) - np.median(j), np.median(b))
    if good["J"] and (j < b).sum() >= 3 and advantage >= .05:
        return 2, "J"
    if good["B"]:
        return 3, "B"
    if good["J"]:
        return 4, "J"
    return 5, None


def run_skeletons(out, tree, folds, templates, dt, due):
    chosen = {}
    isolation = []
    r1.append_csv(out, "lineage", pd.DataFrame([dict(name=name, cell=i, branch=tree.branches[i],
        mother=tree.names[tree.parents[i]] if i in tree.parents else None) for i, name in enumerate(tree.names)]))
    for fold, held in enumerate(r1.FOLDS, 1):
        actual = fit_fold(tree, folds[fold], held, templates[fold], dt)
        expected = pickle.dumps(actual, protocol=5)
        for name in held:
            eye = folds[fold][name]
            mutation = replace(eye, position=eye.position + 10., shell=eye.shell - 6., events=eye.events + 40,
                               share=eye.share / 2, tail=100)
            moved = fit_fold(tree, folds[fold] | {name: mutation}, held, templates[fold], dt)
            equal = expected == pickle.dumps(moved, protocol=5)
            isolation.append(dict(embryo=name, fold=fold, identical=equal))
            assert equal, f"parameter leakage {fold}:{name}"
        save_parameters(out, fold, actual)
        chosen[fold] = evaluate_fold(out, fold, tree, actual, folds[fold], held, dt, due)
        print(f"Completed skeleton fold {fold}", flush=True)
        r1.check_size(out)
    r1.append_csv(out, "fold_fit_isolation", pd.DataFrame(isolation))
    # The shared r1 scorer emits its r1 controls too. The registered r1b
    # decisions exclusively use the already-validated real controls.
    actual_control = load(out, "selfcheck_variation")
    actual_control["arm"] = actual_control.multiplier.map({0.: "template", .5: "narrow", 1.: "identity", 1.5: "wide"})
    actual_control.rename(columns={"ratio": "variation"}).to_csv(out / "control_variation.csv.gz", index=False)
    results = r1.decisions(out)
    results["rule"], results["model"] = select(results)
    write_json(out / "decision_skeleton.json", r1.clean_json(results))
    return chosen


def exposure(grid, mask):
    """Orthogonal shell surface and tissue surface in physical units."""
    area = np.zeros(2)
    for axis in range(3):
        first = [slice(None)] * 3
        second = first.copy()
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        face = mask[first] ^ mask[second]
        occupied = np.where(mask[first], grid[first] != 0, grid[second] != 0)
        area += np.array([np.sum(face), np.sum(face & occupied)])
        for edge in (0, -1):
            boundary = mask.take(edge, axis=axis)
            area += np.array([boundary.sum(), np.sum(boundary & (grid.take(edge, axis=axis) != 0))])
    return area * r1.rc.GRID**2


def shell_iou(q, q_origin, native, native_origin):
    a, b = np.asarray(q_origin), np.asarray(native_origin)
    lo, hi = np.maximum(a, b), np.minimum(a + q.shape, b + native.shape)
    overlap = 0
    if (hi > lo).all():
        box = lambda offset: tuple(slice(x, y) for x, y in zip(lo - offset, hi - offset, strict=True))
        overlap = (q[box(a)] & native[box(b)]).sum()
    return overlap / (q.sum() + native.sum() - overlap)


def n_replay(embryo, task, frame, payload, points, quality, due):
    result = r1.reconstruct_real(embryo, task, [frame], payload, None, {}, 0, 0.,
                                 [("T", "N")], due)
    actual_q = result["level2_quality"][0]
    base_fields = r1.e5run.QC_FIELDS + ("corrected_ok",)
    q_ok, q_diff, q_max = r1.e5run.parity(actual_q, quality, base_fields)
    topology = (str(actual_q["failures"] or "") == str(quality["failures"] if pd.notna(quality["failures"]) else ""))
    rows = []
    for actual in result["frames"]:
        read = actual["readout"]
        ok, mismatch, maximum = r1.e5run.parity(actual, points[read],
            (*r1.e5run.POINTS, "centroid_rms_um"))
        rows.append(dict(embryo=embryo, frame=frame, readout=read, hard_ok=q_ok and topology, score_ok=ok,
                         quality_diff=q_diff, score_diff=mismatch, quality_delta=q_max, score_delta=maximum))
    return rows


def q_reconstruct(embryo, task, frames, param, payload, zero, dt, n_points, due):
    tables = defaultdict(list)
    with r1.e5run.within(due):
        for frame in frames:
            started = perf_counter()
            plan, _, filled, names, origin, moments, _, native, native_core, _ = r1.v4run.native_frame(task, frame)
            center, _, axes_scale = r1.v4run.v2.shell_axes(moments)
            orientation = payload[3][frame] * payload[4]
            names_list = list(names.values())
            sites = np.array([moments[n][1] for n in names_list])
            counts = np.array([moments[n][0] for n in names_list])
            volume = native.sum() * r1.rc.GRID**3
            mark = np.r_[np.log(volume), prior_ratios(axes_scale)]
            base = prior.Shell(param.times, param.radial, mark)
            _, metric, *_ = r1.v5run.frame_parameters(frame, plan["band"], names_list, payload, True)
            domain, low, adjusted = model.q_shell(base, (frame-zero)*dt, center, orientation, sites,
                                                   counts.astype(float), metric, r1.rc.GRID, volume)
            new_origin = tuple(np.asarray(origin) + low)
            core = np.zeros_like(domain)
            capacities = r1.scaled_targets(counts, int(domain.sum()))
            _, _, labels, q = r1.v5run.partitions(domain, sites - low*r1.rc.GRID, capacities, metric,
                                                  names, domain, core)
            true_topology = r1.honest_topology(filled, names, native, native_core)
            fixed = r1.corrected_quality(labels, names, domain, core, q, true_topology)
            key = r1.v2run.frame_key(plan, "Q_T")
            surface, wall = exposure(labels, domain)
            surface_n, _ = exposure(native, native)
            iou = shell_iou(domain, new_origin, native, origin)
            tables["level2_quality"].append(key | q | fixed | dict(seconds=perf_counter() - started,
                adjusted_voxels=adjusted, shell_voxels=int(domain.sum()), shell_iou=iou,
                surface_ratio=surface/surface_n, wall_area_ratio=wall/surface_n))
            reads = r1.v4.face_readouts(labels, names, domain)
            for read, (areas, wall_fraction) in [(read, reads[read]) for read in r1.v4.MODES]:
                n_total = n_points[frame, read]["pred_total"]
                tables["shell_ratios"].append(key | dict(readout=read, iou=iou, surface_ratio=surface/surface_n,
                    wall_area_ratio=wall/surface_n, contact_area_ratio=prior.ratio(sum(areas.values()), n_total),
                    near_contact_area=wall_fraction*sum(areas.values())))
            seen = r1.rc.observe(labels, names, new_origin, domain, core, use_reads=())
            r1.v4run.obs_records(tables, key, seen, reads, fixed["corrected_ok"])
    return dict(tables), rss_bytes()


def prior_ratios(axes_scale):
    return np.log(axes_scale[:2] / axes_scale[2])


def rss_bytes():
    from resource import RUSAGE_SELF, getrusage
    return getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def memory_limit():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def score_q(project, out, manifest, rows):
    q = pd.DataFrame(rows["level2_quality"])
    assert len(q) == 511 and not q.duplicated(["embryo", "frame"]).any(), "Q cohort"
    r1.append_csv(out, "level2_quality", q)
    r1.append_csv(out, "shell_ratios", pd.DataFrame(rows["shell_ratios"]))
    contacts, observations, net, shapes = [pd.DataFrame(rows[x]) for x in
                                           ("contacts", "observations", "net_frames", "shapes")]
    cells = pd.read_csv(project.derived_dir/"cells.csv", usecols=["embryo", "cell", "mother"])
    shuffle = r1.v5run.load(project.repo_root/r1.v4run.OLD[1], "shuffle_order").set_index(
        ["embryo", "frame"]).source.to_dict()
    temporal, areas = r1.v4run.temporal(out, manifest, cells, observations, contacts, shuffle)
    new = r1.v4run.features(manifest, net, shapes, temporal, areas).query("method == 'Q_T'")
    old = load(project.repo_root / PRIOR, "features_level2").query("method in ['truth', 'N_T', 'P_T']")
    features = pd.concat([old, new], ignore_index=True)
    r1.append_csv(out, "features_level2", features)
    groups, split, coords, *_ = r1.v4run.frozen(project)
    r1.append_csv(out, "groups_level2_ids", groups)
    score, draws = [], []
    old_scores = load(project.repo_root / PRIOR, "score_level2").query("method in ['N_T', 'P_T']")
    for read, band, family in product(r1.v4.MODES, r1.v4run.BANDS, r1.v4run.v3.FAMILIES):
        matrices = r1.v4run.align_vectors(features, read, band, family, coords)
        a, b = (matrices[m].to_numpy() for m in ("truth", "Q_T"))
        missing = np.count_nonzero(~np.isfinite(a) | ~np.isfinite(b))
        one = dict(readout=read, band=band, family=family, method="Q_T", missing=int(missing))
        if missing:
            score.append(one | dict(rho=np.nan))
            continue
        cache = r1.v4run._distance_cache(a, b)
        score.append(one | r1.v4run._value(cache, a, b, split))
        left, right = r1.v4run._split_weights(split, len(a))
        x, y, xy = cache
        draws.append(groups[["draw"]].assign(**one, reference=r1.v4run._energy(x, x, x, left, right),
                                             energy=r1.v4run._energy(x, y, xy, left, right)))
    output = pd.concat([old_scores, pd.DataFrame(score)], ignore_index=True)
    r1.append_csv(out, "score_level2", output)
    r1.append_csv(out, "groups_level2", pd.concat(draws, ignore_index=True), fmt="%.12g")
    comparative = output[output.band.eq("all")].pivot(index=["readout", "family"], columns="method", values="rho")
    comparative["delta_Q_N"] = comparative.Q_T - comparative.N_T
    failed = int((~q.corrected_ok).sum())
    passes = bool(comparative.delta_Q_N.notna().all() and comparative.delta_Q_N.le(.10).all() and failed / 511 <= .01)
    r1.append_csv(out, "q_comparison", comparative.reset_index())
    return dict(passed=passes, frames=len(q), failed=failed)


def trial_fold(fold, arm, tree, data, base, tensor, ages, dt, due):
    age_prior = ages.set_index(["band","cell"]).to_dict("index")
    rows, panels = [], {}
    counts = data.active.sum(axis=1)
    targets = {int(np.flatnonzero(counts == s)[0]):s for s in prior.STAGES if (counts == s).any()}
    born = {}
    with r1.e5run.within(due):
        for j,t in enumerate(data.frames):
            began = perf_counter()
            ids = np.flatnonzero(data.active[j])
            names = dict(enumerate([tree.names[i] for i in ids], 1))
            history = {(t, n): (t - born.setdefault(n, t))*dt if i not in tree.roots else np.nan
                       for i,n in zip(ids,names.values(),strict=True)}
            pack = tensor, {}, age_prior, {t: np.eye(3)}, np.ones(3), history
            key = dict(fold=fold, arm=arm, frame=t, sample=1, n_cells=len(names))
            _, metric, *_ = r1.v5run.frame_parameters(t, r1.band(len(names)), list(names.values()), pack, True)
            try:
                sites = data.position[j, ids]
                weights = data.share[j, ids]
                shell, low, adj = model.q_shell(base, t*dt, np.zeros(3), np.eye(3), sites, weights,
                                                metric, r1.rc.GRID)
                xyz = sites - low*r1.rc.GRID
                indices = np.rint(xyz / r1.rc.GRID).astype(int)
                in_box = ((indices >= 0) & (indices < np.asarray(shell.shape))).all(axis=1)
                inside = np.zeros(len(indices), dtype=bool)
                inside[in_box] = shell[tuple(indices[in_box].T)]
                core = np.zeros_like(shell)
                goals = r1.integer_targets(weights,int(shell.sum()))
                _, _, labels, q = r1.v5run.partitions(shell, xyz, goals, metric, names, shell, core)
                key |= q | r1.corrected_quality(labels, names, shell, core, q)
                key |= dict(all_sites_inside=inside.all(), sites_outside=";".join(np.asarray(list(names.values()))[~inside]),
                            adjusted_voxels=adj)
                if j in targets:
                    panels[targets[j]] = labels[:, :, -low[2]].T.copy(), low[:2]
            except (ValueError, FloatingPointError) as problem:
                key |= dict(corrected_ok=False, failures=str(problem), all_sites_inside=False)
            rows.append(key | dict(seconds=perf_counter()-began))
    return rows,panels,rss_bytes()


def run_decoding(project, out, tree, scratch, due):
    old = project.repo_root / PRIOR
    proof = json.loads((old / "opening_proof.json").read_text())
    assert proof["head"] == json.loads((out / "opening_proof.json").read_text())["head"], "r1 fold lineage changed"
    tasks = r1.prepare(project)
    checked, audit = r1.assert_data(project, tasks)
    assert checked == tree
    r1.append_csv(out, "data_audit", pd.DataFrame(audit))
    manifest = r1.v5run.load(project.repo_root/r1.v5run.OUT, "plan")
    payload, _, _ = r1.v5run.parameters(project, project.repo_root/r1.v5run.OUT)
    points = load(old, "level2_points").query("method=='N_T'").set_index(
        ["embryo", "frame", "readout"]).to_dict("index")
    quality = load(old, "level2_quality").query("method=='N_T'").set_index(["embryo", "frame"]).to_dict("index")
    embryos = sorted(r1.v5run.HELD)
    frames = {e: sorted(manifest[manifest.embryo.eq(e)].frame) for e in embryos}
    dt = project.dt_min_group1
    capacity = memory_limit()
    workers = max(1, min(6, int((capacity // 2 - 512_000_000) // 1_500_000_000)))
    write_json(out/"worker_budget.json", dict(machine=capacity, ceiling=capacity//2, workers=workers,
                                              provisional_bytes_each=1_500_000_000))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for e in embryos:
            replay = frames[e][(len(frames[e])-1)//2]
            p = {mode: points[e,replay,mode] for mode in r1.v4.MODES}
            jobs.append(pool.submit(n_replay,e,tasks[e],replay,payload[e],p,quality[e,replay],due))
        replayed = pd.DataFrame(row for j in jobs for row in j.result())
    r1.append_csv(out,"n_replay",replayed)
    if len(replayed) != 28 or not replayed[["hard_ok","score_ok"]].to_numpy().all():
        write_json(out/"decision.json", dict(rule=1, model=None, stage="n_replay"))
        return
    print("N replay passed, collecting donor shells", flush=True)
    measurements = r1.collect(project,tasks,tree,due,workers)
    donors = r1.v5run.load(project.repo_root/r1.v5run.OUT,"donor_signs")
    maps = {e:{row.donor:r1.v5run.numeric_sign(row.sign)
               for row in donors[donors.target.eq(e)].itertuples()} for e in embryos}
    q_tables, peak = defaultdict(list), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for e in embryos:
            zero = next(i for i in sorted(tasks[e][0]) if tasks[e][0][i]["n_cells"] >= 8)
            shape = r1.parametric_loo(measurements,e,maps[e])
            jobs[pool.submit(q_reconstruct,e,tasks[e],frames[e],shape,payload[e],zero,dt,
                             {(t,m):points[e,t,m] for t in frames[e] for m in r1.v4.MODES},due)] = e
        for job in as_completed(jobs):
            table, mem = job.result()
            peak = max(peak,mem)
            for key, rows in table.items():
                q_tables[key].extend(rows)
            print(f"Completed Q reconstruction {jobs[job]}",flush=True)
    assert workers*peak+rss_bytes() <= capacity//2, "Q worker memory exceeded half machine capacity"
    q = score_q(project,out,manifest,q_tables)
    q |= dict(peak_worker_bytes=peak, workers=workers, runner_peak_bytes=rss_bytes())
    write_json(out/"q_status.json",q)
    print(json.dumps(q),flush=True)
    decision = json.loads((out/"decision_skeleton.json").read_text())
    arm = decision["model"] or "B"
    with (scratch/"selected.pkl").open("rb") as stream:
        selected = pickle.load(stream)
    tensor, age = [load(old,name) for name in ("fold_tensors","fold_age")]
    panels, trial = {}, []
    with ProcessPoolExecutor(max_workers=min(workers,4)) as pool:
        pending = {}
        for fold in selected:
            t = tensor[tensor.fold.eq(fold)]
            tensors = {(b,n):r1.v4run.symmetric(entries) for b,n,*entries in
                       t[["band","cell",*r1.v5.LOG]].itertuples(index=False,name=None)}
            a = age[age.fold.eq(fold)]
            pending[pool.submit(trial_fold,fold,arm,tree,*selected[fold][arm],tensors,a,dt,due)] = fold
        for job in as_completed(pending):
            rows, panels[pending[job]], mem = job.result()
            peak = max(peak,mem)
            trial.extend(rows)
            print(f"Completed trial fold {pending[job]}",flush=True)
    assert workers*peak+rss_bytes() <= capacity//2, "trial worker memory exceeded half machine capacity"
    r1.append_csv(out,"trial_frames",pd.DataFrame(trial).sort_values(["fold","frame"]))
    r1.render_trial(out/"trial_sections.png",panels,tree)
    write_json(out/"decision.json",dict(rule=decision["rule"],model=decision["model"],
        shell_usable=q["passed"],round2=bool(decision["model"] and q["passed"])))
    r1.check_size(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selfcheck", "skeleton", "decode"))
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    project = r1.v4run.load_config()
    out = project.repo_root / OUT
    root = project.repo_root / PRIOR
    proof = json.loads((out / "opening_proof.json").read_text())
    due = proof["epoch"] + DEADLINE
    assert digest(out / "preregistration.md") == proof["registration"], "registration changed"
    assert digest(project.repo_root / PLAN) == proof["dispatch"], "dispatch changed"
    with r1.e5run.within(due):
        tree, folds, templates = read_truth(root)
        if args.stage == "selfcheck":
            status = truth_check(out, tree, folds, templates, project.dt_min_group1)
            write_json(out / "selfcheck.json", status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
        else:
            status = json.loads((out / "selfcheck.json").read_text())
        if not status["passed"]:
            write_json(out / "decision.json", dict(rule=1, model=None, stage="selfcheck"))
            return
        if args.stage == "skeleton":
            selected = run_skeletons(out, tree, folds, templates, project.dt_min_group1, due)
            with (args.scratch / "selected.pkl").open("xb") as stream:
                pickle.dump(selected, stream)
        elif args.stage == "decode":
            run_decoding(project, out, tree, args.scratch, due)


if __name__ == "__main__":
    main()
