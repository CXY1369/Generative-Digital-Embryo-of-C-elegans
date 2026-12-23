"""Replay the existing Exam A scorer and five predictors on seamless labels."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.io import cshaper
from embryo4d.models import shape_feedback, three_arm

from . import exam_a_arms as arms, exam_a_denoise as denoise, exam_a_metrics as metrics
from . import exam_a_denoise_forecast as forecast, exam_a_summary as v2
from .cpm_eval import MEASURES, tissue_domain
from .exam_a_arms_summary import REFERENCE
from .exam_a_arms_trial import EVIDENCE, fit_fold
from .exam_a_collection import DT
from .exam_a_denoise_study import score_window

PRIMARY_WIDTH = 5
MIN_REFERENCE_EMBRYOS = 12
SHIFT = {"shift_minus": -1, "shift_plus": 1}
CONTACT_MEASURES = MEASURES[:2]


def select_scales(rows):
    """Take the largest of all applicable embryo-balanced perturbation medians."""
    components = []
    rows = rows.loc[rows.metric.isin(MEASURES)]
    for metric in MEASURES:
        for period in REFERENCE.get(metric, tuple(SHIFT)):
            values = rows[(rows.metric == metric) & (rows.series == period)].dropna(subset=["value"])
            if not np.isfinite(values.value).all() or (values.value < 0).any():
                raise ValueError(f"Invalid nonnegative perturbation values for {metric}/{period}")
            embryos = values.groupby("embryo").value.median()
            components.append(dict(metric=metric, perturbation=period, value=embryos.median(),
                                   n_embryos=len(embryos), n_windows=len(values)))
    detail = pd.DataFrame(components)
    inadequate = detail[detail.n_embryos.lt(MIN_REFERENCE_EMBRYOS)]
    if not inadequate.empty:
        raise ValueError(f"Insufficient perturbation coverage: {inadequate[['metric', 'perturbation']].values.tolist()}")
    selection = detail.loc[detail.groupby("metric").value.idxmax()].sort_values("metric")
    if selection.value.le(0).any():
        raise ValueError("A maximum reference scale is not positive")
    return selection.reset_index(drop=True), detail


def _relative_volumes(before, after, names):
    return {name: after[name]["volume"] / before[name]["volume"] - 1. for name in sorted(names)}


def compare_observations(active, divisions, roots_at, pre, post, representations):
    """Read the same available cells/lineage roots for both measurement representations."""
    if any(pre not in values or post not in values for values in representations.values()):
        return []
    roots = active[roots_at]
    gp = metrics.root_groups(roots, active[pre], divisions, pre)
    gq = metrics.root_groups(roots, active[post], divisions, post)
    nodes = set(roots)
    names = roots & active[pre] & active[post]
    for values in representations.values():
        a, b = values[pre], values[post]
        nodes &= metrics.covered_roots(gp, a.present) & metrics.covered_roots(gq, b.present)
        names &= a.geometry.keys() & b.geometry.keys()
    comparable = {key: {name for name in names if all(
        values[t].geometry[name][key] is not None for values in representations.values() for t in (pre, post))}
                  for key in ("sphericity", "elongation")}
    rows = []
    for label, values in representations.items():
        a, b = values[pre], values[post]
        before = metrics.mapped_areas(a.areas, gp, nodes, arms.THRESHOLD)[0]
        after = metrics.mapped_areas(b.areas, gq, nodes, arms.THRESHOLD)[0]
        contact = metrics.network_metrics(before, after, nodes)
        for m in CONTACT_MEASURES:
            rows.append(dict(representation=label, metric=m, n_units=len(nodes), value=contact[m], signed=None))
        shape = {key: [b.geometry[name][key] - a.geometry[name][key] for name in sorted(eligible)]
                 for key, eligible in comparable.items()}
        shape["volume_relative"] = list(_relative_volumes(a.geometry, b.geometry, names).values())
        for m, differences in shape.items():
            rows.append(dict(representation=label, metric=m, n_units=len(differences),
                             value=mean(map(abs, differences)) if differences else None,
                             signed=mean(differences) if differences else None))
    return rows


def window_metadata(embryo, window, active):
    return dict(embryo=embryo, duration_min=10, width=PRIMARY_WIDTH, window=window.index,
                pre=window.pre, post=window.post, actual_min=DT * (window.post - window.pre),
                pre_cells=len(active[window.pre]), post_cells=len(active[window.post]))


def _normalized_observation(raw, symbols, depth_shell, distance_um):
    # The local import keeps pure analysis tests independent of the voxel transform.
    from .seamless import fill_labels

    roi = arms.crop(raw)
    raw = raw[roi]
    wall = tissue_domain(raw)
    filled = fill_labels(raw, symbols, wall, distance_um)
    if np.any(filled[~wall]):
        raise ValueError("Seamless observation occupied the exterior")
    read = arms.read_prediction(filled, symbols, depth_shell[roi])
    offset = np.array([s.start for s in roi]) * arms.GRID
    global_geometry = {name: shape | {key: shape[key] + shift for key, shift in zip("xyz", offset, strict=True)}
                       for name, shape in read.geometry.items()}
    return arms.Prediction(read.present, read.areas, global_geometry)


def _median_observations(active, reads):
    smooth, evidence = {}, []
    for frame, names in active.items():
        selected = denoise.endpoint_frames(active, frame, PRIMARY_WIDTH)
        reduced, info = denoise.median_read(reads, selected, names, geometry=True, width=PRIMARY_WIDTH)
        if reduced is not None:
            smooth[frame] = reduced
        evidence.append(dict(frame=frame, **info))
    return smooth, evidence


def load_schedule(repo, embryo, clock):
    plans, active, divisions, snapshots, _, geometry = v2.load_evidence(repo / EVIDENCE / embryo)
    start, finish = clock
    active = {t: active[t] for t in range(start, finish + 1)}
    windows = denoise.fixed_windows(start, finish, 10)
    previous = plans[plans.family.eq("10min")][["pre", "post"]].itertuples(index=False, name=None)
    if [(w.pre, w.post) for w in windows] != list(previous):
        raise ValueError(f"{embryo}: 10-minute window roster changed")
    return active, divisions, windows, snapshots, geometry


def read_observation_block(repo, source, symbols, embryo, clock, distance_um):
    started = perf_counter()
    active, divisions, windows, snapshots, geometry = load_schedule(repo, embryo, clock)
    start, finish = clock
    files = cshaper.list_segcell_files(source, embryo)
    initial = cshaper.read_segcell_labels(files[start])
    depth = metrics.initial_shells(initial, (arms.GRID,))[arms.GRID]
    original, seamless = {}, {}
    for frame in active:
        if frame not in files:
            continue
        raw = initial if frame == start else cshaper.read_segcell_labels(files[frame])
        seamless[frame] = _normalized_observation(raw, symbols, depth, distance_um)
        cached = snapshots.get((frame, arms.GRID, arms.GAP))
        original[frame] = (arms.Prediction(*cached, geometry[frame, arms.GRID]) if cached is not None
                           else arms.read_prediction(raw, symbols, depth))

    smooth_orig, _ = _median_observations(active, original)
    smooth_seamless, observed_rows = _median_observations(active, seamless)
    smooth = {"original": smooth_orig, "seamless": smooth_seamless}

    reference, edge_units, shape_units, diagnostics = [], [], [], []
    for window in windows:
        pre, post = window.pre, window.post
        base = window_metadata(embryo, window, active)
        rows, units, edges, _ = score_window(window, active, divisions, smooth_seamless,
                                              {}, start, finish, set())
        reference.extend(base | r for r in rows if r["kind"] == "reference")
        edge_units.extend(base | r for r in edges if r["kind"] == "reference")
        shape_units.extend(base | r for r in units if r["kind"] == "reference")
        diagnostics.extend(base | dict(kind="signal") | r for r in
                           compare_observations(active, divisions, pre, pre, post, smooth))
        if pre not in smooth_seamless or post not in smooth_seamless:
            continue
        baseline = smooth_seamless[post].geometry
        for tag, direction in SHIFT.items():
            changed = post + direction
            if changed not in smooth_seamless:
                continue
            after = smooth_seamless[changed].geometry
            survivors = active[pre] & active[post] & active[changed] & baseline.keys() & after.keys()
            values = _relative_volumes(baseline, after, survivors)
            reference.append(base | dict(metric="volume_relative", series=tag, kind="reference",
                                         value=mean(map(abs, values.values())) if values else None,
                                         n_units=len(values), n_observed_units=len(survivors),
                                         status="ok" if values else "empty"))
            shape_units.extend(base | dict(metric="volume_relative", series=tag, kind="reference", unit=name,
                                           value_a=baseline[name]["volume"], value_b=after[name]["volume"])
                               for name in values)
    for pre, post in pairwise(sorted(active)):
        diagnostics.extend(dict(embryo=embryo, pre=pre, post=post, kind="jitter", width=PRIMARY_WIDTH) | r
                           for r in compare_observations(active, divisions, pre, pre, post, smooth))
        diagnostics.extend(dict(embryo=embryo, pre=pre, post=post, kind="jitter_raw", width=1) | r for r in
                           compare_observations(active, divisions, pre, pre, post,
                                                {"original": original, "seamless": seamless}))
    return dict(embryo=embryo, raw_reads=seamless, smooth_reads=smooth_seamless,
                observed_rows=[dict(embryo=embryo, width=PRIMARY_WIDTH, **r) for r in observed_rows],
                reference=reference, edge_units=edge_units, shape_units=shape_units, diagnostics=diagnostics,
                seconds=perf_counter()-started)


def rebuild_training(study, observed):
    """Keep LOEO and the same training-frame support; update image-derived values."""
    frames = []
    for old in study.frames:
        read = observed[old.embryo]["raw_reads"].get(old.frame)
        if read is None:
            continue
        sites = {name: arms.in_body([read.geometry[name][k] for k in "xyz"], study.transforms[old.embryo])
                 for name in old.sites.keys() & read.geometry.keys()}
        frames.append(replace(old, present=read.present & old.present, areas=read.areas, sites=sites))
    counts = pd.DataFrame([
        dict(embryo=e, frame=t, cell=cell, seamless_voxels=round(shape["volume"] / arms.GRID**3))
        for e, data in observed.items() for t, read in data["raw_reads"].items()
        for cell, shape in read.geometry.items()
    ])
    keys = ["embryo", "frame", "cell"]
    merged = study.volumes.merge(counts, how="left", on=keys, validate="one_to_one")
    merged["n_voxels"] = merged.seamless_voxels.fillna(merged.n_voxels)
    return replace(study, frames=tuple(frames), volumes=merged.drop(columns="seamless_voxels"))


def geometry_forecasts(embryo, pre, frames, stage_start, active, events, raw, depth_shell,
                       transform, codes, training_frames, fit, shares, distance_um):
    """Reuse the existing power/R1 calculations with single-filled starts and the original wall."""
    from .seamless import fill_labels

    roi = arms.crop(raw)
    raw = raw[roi]
    depth_shell = depth_shell[roi]
    transform = transform | {"origin_um": np.asarray(transform["origin_um"])
                             - np.array([s.start * arms.GRID for s in roi])}
    dictionary = {code: name for name, code in codes.items()}
    start = fill_labels(raw, dictionary, tissue_domain(raw), distance_um)
    names = sorted(active[pre])
    sites, initial_counts = arms.raw_sites(start, codes, names)
    schedule = arms.start_schedule(embryo, metrics.Window("forecast", 0, pre, max(frames)),
                                   active, events, arms.in_body(sites, transform))
    targets, fallbacks = shape_feedback.propagate_counts(initial_counts, schedule.batches,
                                                         pre, schedule.f50, shares)
    outputs = {key: {} for key in arms.ARMS if key != "frequency"}
    diagnostics = []
    for frame in sorted(frames):
        started = perf_counter()
        truncated = replace(schedule, f50=frame, batches={f: b for f, b in schedule.batches.items() if f < frame})
        grid = arms.hold_grid(start, truncated, fit, shares, transform, codes)
        outputs["hold"][frame] = arms.read_prediction(grid, dictionary, depth_shell)
        diagnostics.append(dict(arm="hold", frame=frame, status="ok", seconds=perf_counter()-started))

    shell = arms.PowerGeometry(raw, transform)

    def partition(arm, frame, positions, started, **extra):
        roster = schedule.names_by_frame[frame]
        grid, info = shell.partition(roster, positions, targets[frame], codes)
        if grid is not None:
            outputs[arm][frame] = arms.read_prediction(grid, dictionary, depth_shell)
        diagnostics.append(dict(arm=arm, frame=frame, seconds=perf_counter()-started, **info, **extra))

    anchor, _ = arms.position_lookup(training_frames, embryo, names, len(names), pre - stage_start)
    offsets = [schedule.t0_pos[i] - anchor[name] for i, name in enumerate(names) if name in anchor]
    for frame in sorted(frames):
        started = perf_counter()
        roster = schedule.names_by_frame[frame]
        lookup, coverage = arms.position_lookup(training_frames, embryo, roster, len(roster), frame - stage_start)
        missing = set(roster) - lookup.keys()
        if missing or not offsets:
            diagnostics.append(dict(arm="lookup_power", frame=frame, status="missing_lookup",
                                    seconds=perf_counter()-started, missing_names=";".join(sorted(missing))))
        else:
            translated = np.array([lookup[name] for name in roster]) + np.mean(offsets, axis=0)
            partition("lookup_power", frame, translated, started, min_lookup_support=min(coverage.values()))

    for arm, enabled in (("force_on", True), ("force_off", False)):
        started = perf_counter()
        positions = {}
        try:
            for frame, state in forecast.replay_frames(
                arms.ShellPropagator(fit, shell.projector, enabled), schedule, stage_start, frames,
            ):
                positions[frame] = state
        except three_arm.Divergence as exc:
            diagnostics.append(dict(arm=arm, status="diverged", reason=str(exc), seconds=perf_counter()-started))
        diagnostics.append(dict(arm=arm, status="replayed", seconds=perf_counter()-started,
                                n_requested_frames=len(frames), n_predicted_frames=len(positions),
                                n_equal_share=fallbacks))
        for frame, points in positions.items():
            partition(arm, frame, points, perf_counter())
    return outputs, diagnostics


def remeasure_fold(study, repo, embryo, observation, distance_um):
    started = perf_counter()
    active, divisions, windows, _, _ = load_schedule(repo, embryo, study.clocks[embryo])
    start, finish = study.clocks[embryo]
    files = cshaper.list_segcell_files(study.source, embryo)
    initial = cshaper.read_segcell_labels(files[start])
    depth_shell = metrics.initial_shells(initial, (arms.GRID,))[arms.GRID]
    codes = {name: code for code, name in study.symbols.items()}
    observed = observation["smooth_reads"]
    raw_reads = observation["raw_reads"]
    frames = {window.post: denoise.endpoint_frames(active, window.post, PRIMARY_WIDTH) for window in windows}
    wanted = set().union(*(fs for fs in frames.values() if len(fs) >= 2))
    frequency = forecast.frequency_frames(study, embryo, active, start, wanted)
    fit_started = perf_counter()
    fitted, shares = fit_fold(study, embryo)
    events = sorted(tuple(row) for row in study.events.loc[study.events.embryo.eq(embryo),
                    ["birth_frame", "mother", "daughter_1", "daughter_2", "letter_axis"]].itertuples(index=False))
    fit_seconds = perf_counter() - fit_started
    tables = defaultdict(list)
    for window in windows:
        pre, post = window.pre, window.post
        base = window_metadata(embryo, window, active)
        missing = active[pre] - (raw_reads[pre].present if pre in raw_reads else set())
        available = {"frequency": frequency}
        if not missing and len(frames[post]) >= 2 and pre in observed and post in observed:
            raw = initial if pre == start else cshaper.read_segcell_labels(files[pre])
            predicted, diagnostics = geometry_forecasts(
                embryo, pre, set(frames[post]), start, active, events, raw, depth_shell,
                study.transforms[embryo], codes, study.frames, fitted, shares, distance_um,
            )
            available.update(predicted)
            tables["forecast_frames"].extend(base | r for r in diagnostics)
        predictions = {}
        for arm in arms.ARMS:
            prediction, info = denoise.median_read(available.get(arm, {}), frames[post], active[post],
                                                  geometry=arm != "frequency", width=PRIMARY_WIDTH)
            if missing and arm != "frequency":
                info["status"] = "missing_raw_start_roster"
            tables["prediction_reads"].append(base | dict(arm=arm) | info)
            if prediction is not None:
                predictions[arm] = prediction
        scores, units, edges, coverage = score_window(window, active, divisions, observed, predictions,
                                                      start, finish, missing)
        for name, rows in (("window_scores", scores), ("geometry_units", units), ("mapped_edges", edges)):
            tables[name].extend(base | row for row in rows)
        tables["coverage"].append(base | coverage | dict(observed_start=pre in observed,
                                                        observed_end=post in observed,
                                                        n_missing_raw_start=len(missing),
                                                        missing_raw_start=";".join(sorted(missing)),
                                                        arms=";".join(predictions)))
    tables["folds"].append(dict(embryo=embryo, train_embryos=";".join(fitted.train_embryos),
                                k_rep=fitted.k_rep, k_adh=fitted.k_adh, fit_seconds=fit_seconds,
                                seconds=perf_counter()-started, stage_start=start, stage_finish=finish))
    return tables
