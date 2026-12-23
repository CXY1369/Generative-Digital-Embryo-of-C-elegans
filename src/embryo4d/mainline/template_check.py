"""Development-only contact template comparisons on matched lineage-root graphs."""

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import file_digest
from itertools import combinations
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.io import cshaper
from embryo4d.models import shape_feedback

from . import exam_a_arms as arms, exam_a_denoise as denoise, exam_a_metrics as metrics
from . import exam_a_denoise_forecast as forecast
from .contact_study import EMBRYOS
from .cpm_seamless_exam import load_schedule
from .cpm_eval import tissue_domain
from .exam_a_arms_summary import REFERENCE, cluster_summary, distinguished
from .exam_a_arms_trial import fit_fold
from .seamless import fill_labels

DISTANCES = {"original": None, "d025": .25, "d050": .50, "d075": .75}
PRIMARY = ("d050", "original")
LAYERS = ("persistent", "division", "total")
CONTACT = ("jaccard", "neighbor_tv")
SHAPE = ("sphericity", "elongation")
CONDITIONS = {"conditional_05": .5, "conditional_10": 1.}
PAIR_EVIDENCE_COLUMNS = [
    "embryo", "window", "representation", "metric", "candidate_edges", "value_a", "value_b", "value",
    "layer", "arm_a", "arm_b",
]


def partition_edges(active, divisions, pre, post, roots):
    """Partition all inter-root pairs, including zeros, by intra-window lineage events."""
    all_pairs = set(combinations(sorted(roots), 2))
    mothers = {event.mother for event in divisions if pre < event.frame <= post}
    persistent = roots.intersection(*(active[t] for t in range(pre, post + 1))) - mothers
    stable = set(combinations(sorted(persistent), 2))
    return {"persistent": stable, "division": all_pairs - stable, "total": all_pairs}


def add_individual_offset(template, own, initial_template, weight):
    updated = {}
    for pair in sorted(template.keys() | own.keys() | initial_template.keys()):
        area = max(0., template.get(pair, 0.) + weight * (own.get(pair, 0.) -
                                                         initial_template.get(pair, 0.)))
        if area >= arms.THRESHOLD:
            updated[pair] = area
    return updated


def same_stage_start(names, age, onset, active, raw_reads):
    candidates = [t for t, roster in active.items() if roster == names]
    if not candidates:
        return None, "missing_stage_roster"
    for t in sorted(candidates, key=lambda t: (abs(t - onset - age), t)):
        if all(t in reads and names <= reads[t].present for reads in raw_reads):
            return t, "ok"
    return None, "missing_start_labels"


def summarize_pair(rows, scale, reference_n, cohort):
    stats = cluster_summary(rows)
    gap = stats["median"]
    direction = stats["n_positive"] if gap > 0 else stats["n_negative"] if gap < 0 else 0
    return stats | dict(scale=scale, scale_n_embryos=reference_n, n_direction=direction,
                        ratio=abs(gap) / scale,
                        distinguished=distinguished(
                            gap, n_positive=stats["n_positive"], n_negative=stats["n_negative"],
                            cohort=cohort, reference_n=reference_n, scale=scale))


def contact_read(grid, symbols):
    present, areas = arms.measure_grid(grid, arms.GRID, symbols, resolution_um=arms.GRID, gaps_um=(arms.GAP,))
    return arms.Prediction(present, {edge: values[0] for edge, values in areas[arms.GAP].items()}, None)


@dataclass
class Observation:
    embryo: str
    active: dict
    divisions: tuple
    windows: list
    files: dict
    raw: dict
    smooth: dict
    volume_rows: list
    raw_hashes: list
    seconds: float


def observe(repo, source, symbols, embryo, clock):
    """Read all representations from the same dev frames; discard label grids in memory."""
    started = perf_counter()
    active, divisions, windows, snapshots, geometry = load_schedule(repo, embryo, clock)
    files = cshaper.list_segcell_files(source, embryo)
    reverse = {cell: code for code, cell in symbols.items()}
    raw_reads = {name: {} for name in DISTANCES}
    counts, hashes = [], []
    depth = None
    for frame in active:
        if frame not in files:
            continue
        path = files[frame]
        with path.open("rb") as handle:
            hashes.append(dict(embryo=embryo, frame=frame, file=path.name,
                               sha256=file_digest(handle, "sha256").hexdigest()))
        raw = cshaper.read_segcell_labels(path)
        if frame == clock[0]:
            depth = metrics.initial_shells(raw, (arms.GRID,))[arms.GRID]
        original = snapshots.get((frame, arms.GRID, arms.GAP))
        raw_reads["original"][frame] = (
            arms.Prediction(*original, geometry[frame, arms.GRID]) if original is not None
            else arms.read_prediction(raw, symbols, depth)
        )
        cropped = raw[arms.crop(raw)]
        wall = tissue_domain(cropped)
        for name, distance in DISTANCES.items():
            if distance is None:
                continue
            filled = fill_labels(cropped, symbols, wall, distance)
            read = raw_reads[name][frame] = contact_read(filled, symbols)
            voxels = np.bincount(filled.ravel())
            counts.extend(dict(representation=name, embryo=embryo, frame=frame, cell=cell,
                               new_voxels=int(voxels[reverse[cell]])) for cell in sorted(read.present))
    smooth = {}
    for name, reads in raw_reads.items():
        smooth[name] = {
            t: read for t, roster in active.items()
            if (read := denoise.median_read(reads, denoise.endpoint_frames(active, t, 5), roster,
                                          geometry=name == "original", width=5)[0]) is not None
        }
    return Observation(embryo, active, divisions, windows, files, raw_reads, smooth,
                       counts, hashes, perf_counter() - started)


def representation_training(study, observations):
    """Rebuild the contact table and the volume basis used by the existing hold arm."""
    result = {"original": study}
    counts = pd.DataFrame([row for block in observations.values() for row in block.volume_rows])
    for name in DISTANCES.keys() - {"original"}:
        frames = []
        for old in study.frames:
            read = observations[old.embryo].raw[name].get(old.frame)
            if read is not None:
                frames.append(replace(old, present=old.present & read.present, areas=read.areas))
        volume = study.volumes.merge(
            counts.loc[counts.representation.eq(name)].drop(columns="representation"),
            on=["embryo", "frame", "cell"], how="left", validate="one_to_one",
        )
        volume["n_voxels"] = volume.new_voxels.fillna(volume.n_voxels)
        result[name] = replace(study, frames=tuple(frames), volumes=volume.drop(columns="new_voxels"))
    return result


def reference_windows(observations):
    for embryo, block in observations.items():
        active, divisions = block.active, block.divisions
        for window in block.windows:
            pre, post = window.pre, window.post
            roots = active[pre]
            start_groups = {root: {root} for root in roots}
            end_groups = metrics.root_groups(roots, active[post], divisions, post)
            base = dict(embryo=embryo, window=window.index, pre=pre, post=post)
            for name, obs in block.smooth.items():
                if pre not in obs or post not in obs:
                    continue
                end = obs[post]
                nodes = (metrics.covered_roots(start_groups, obs[pre].present)
                         & metrics.covered_roots(end_groups, end.present))
                for tag in REFERENCE["jaccard"]:
                    groups, matched = end_groups, nodes
                    threshold, changed = arms.THRESHOLD, end
                    if tag.startswith("shift"):
                        t = post + (-1 if tag == "shift_minus" else 1)
                        if t not in obs:
                            continue
                        changed = obs[t]
                        groups = metrics.root_groups(roots, active[t], divisions, t)
                        matched = nodes & metrics.covered_roots(groups, changed.present)
                    else:
                        threshold = float(tag.split("_")[1])
                    before = metrics.mapped_areas(end.areas, end_groups, matched, arms.THRESHOLD)[0]
                    after = metrics.mapped_areas(changed.areas, groups, matched, threshold)[0]
                    score = metrics.network_metrics(before, after, matched)
                    for metric in CONTACT:
                        yield base | dict(representation=name, perturbation=tag, metric=metric,
                                          value=score[metric], n_roots=len(matched))


def select_contact_scales(rows):
    details = []
    for name in DISTANCES:
        for metric in CONTACT:
            for tag in REFERENCE[metric]:
                values = rows.loc[(rows.representation == name) & (rows.metric == metric)
                                  & (rows.perturbation == tag)]
                medians = values.groupby("embryo").value.median().dropna()
                if len(medians) < 12 or not np.isfinite(medians).all() or (medians < 0).any():
                    raise ValueError(f"invalid measurement reference for {name}/{metric}/{tag}")
                details.append(dict(representation=name, metric=metric, perturbation=tag,
                                    scale=medians.median(), n_embryos=len(medians),
                                    n_windows=int(values.value.notna().sum())))
    detail = pd.DataFrame(details)
    chosen = detail.loc[detail.groupby(["representation", "metric"]).scale.idxmax()]
    if chosen.scale.le(0).any():
        raise ValueError("a measurement scale is not positive")
    return chosen, detail


def mapping(read, groups, roots, threshold=arms.THRESHOLD):
    return metrics.mapped_areas(read.areas, groups, roots, threshold)[0]


def graph_score(areas, observed, edges):
    targets = {cell for pair in edges for cell in pair}
    return metrics.network_metrics(
        {pair: area for pair, area in areas.items() if pair in edges},
        {pair: area for pair, area in observed.items() if pair in edges},
        targets,
    )


def fold_fit(training, embryo):
    fitted, original_shares = fit_fold(training["original"], embryo)
    expected = tuple(name for name in EMBRYOS if name != embryo)
    if fitted.train_embryos != expected:
        raise ValueError(f"invalid LOEO fold for {embryo}")
    shares = {"original": original_shares}
    for name in DISTANCES.keys() - {"original"}:
        table = training[name]
        shares[name] = shape_feedback.share_table(
            table.volumes.loc[table.volumes.embryo.isin(expected)],
            table.events.loc[table.events.embryo.isin(expected)], embryo,
        )
    return fitted, shares


def lineage_events(study, embryo):
    return sorted(study.events.loc[study.events.embryo.eq(embryo),
                  ["birth_frame", "mother", "daughter_1", "daughter_2", "letter_axis"]].itertuples(
                      index=False, name=None))


def hold_start(path):
    raw = cshaper.read_segcell_labels(path)
    return raw[arms.crop(raw)].copy()


def hold_read(grid, schedule, fitted, shares, transform, codes, symbols):
    # All selected endpoint frames share a contiguous roster and therefore the same cuts.
    held = arms.hold_grid(grid, schedule, fitted, shares, transform, codes)
    return contact_read(held, symbols)


@dataclass
class CommonWindow:
    window: metrics.Window
    roots: set
    end_groups: dict
    layers: dict
    graphs: dict


def assess_fold(training, observation):
    """Find the common support and score frequency versus the original hold rule."""
    started = perf_counter()
    embryo, active = observation.embryo, observation.active
    study = training["original"]
    start, _ = study.clocks[embryo]
    fitted, shares = fold_fit(training, embryo)
    events = lineage_events(study, embryo)
    codes = {name: code for code, name in study.symbols.items()}
    endings = {w.post: denoise.endpoint_frames(active, w.post, 5) for w in observation.windows}
    wanted = {t for fs in endings.values() if len(fs) >= 2 for t in fs}
    frequencies = {rep: forecast.frequency_frames(table, embryo, active, start, wanted)
                   for rep, table in training.items()}
    reads, windows, edges, scores = [], {}, [], []
    for w in observation.windows:
        pre, post = w.pre, w.post
        roots = active[pre]
        gp = {root: {root} for root in roots}
        gq = metrics.root_groups(roots, active[post], observation.divisions, post)
        eligible = set(roots)
        endpoint_reads = {}
        check = dict(embryo=embryo, window=w.index, pre=pre, post=post, n_planned_roots=len(roots))
        for rep in DISTANCES:
            raw = observation.raw[rep].get(pre)
            obs = observation.smooth[rep]
            p, q = obs.get(pre), obs.get(post)
            check[f"{rep}_start"] = p is not None
            check[f"{rep}_end"] = q is not None
            check[f"{rep}_missing_raw_names"] = len(roots - (raw.present if raw else set()))
            if p is None or q is None or check[f"{rep}_missing_raw_names"]:
                check[f"{rep}_observed_roots"] = 0
                continue
            frequency = denoise.median_read(frequencies[rep], endings[post], active[post],
                                           geometry=False, width=5)[0]
            if frequency is None:
                continue
            endpoint_reads[rep] = p, q, frequency
            visible = metrics.covered_roots(gp, p.present) & metrics.covered_roots(gq, q.present)
            check[f"{rep}_observed_roots"] = len(visible)
            eligible &= visible & metrics.covered_roots(gq, frequency.present)
        check.update(n_common_roots=0, n_persistent_pairs=0, n_division_pairs=0,
                     status="missing_representation")
        reads.append(check)
        if len(endpoint_reads) != len(DISTANCES):
            continue
        grid = hold_start(observation.files[pre])
        wall = tissue_domain(grid)
        schedule = arms.start_schedule(embryo, w, active, events, None)
        held = {}
        for rep, distance in DISTANCES.items():
            start_grid = grid if distance is None else fill_labels(grid, study.symbols, wall, distance)
            held[rep] = hold_read(start_grid, schedule, fitted, shares[rep],
                                  study.transforms[embryo], codes, study.symbols)
            eligible &= metrics.covered_roots(gq, held[rep].present)
        check["n_common_roots"] = len(eligible)
        check["common_roots"] = ";".join(sorted(eligible))
        if len(eligible) < 2:
            check["status"] = "insufficient_common_roots"
            continue
        layers = partition_edges(active, observation.divisions, pre, post, eligible)
        graphs, window_scores = {}, []
        for rep, (p, q, frequency) in endpoint_reads.items():
            maps = {"start": mapping(p, gp, eligible), "observed": mapping(q, gq, eligible),
                    "frequency": mapping(frequency, gq, eligible, 0.),
                    "hold": mapping(held[rep], gq, eligible)}
            graphs[rep] = maps
            for layer, pairs in layers.items():
                for arm in ("frequency", "hold"):
                    loss = graph_score(maps[arm], maps["observed"], pairs)
                    window_scores.extend(
                        score_row(w, embryo, rep, layer, arm, metric, loss[metric], len(pairs))
                        for metric in CONTACT
                    )
        if any(row["value"] is None for row in window_scores if row["layer"] == "total"):
            check["status"] = "undefined_total"
            continue
        check.update(status="ok", n_persistent_pairs=len(layers["persistent"]),
                     n_division_pairs=len(layers["division"]))
        windows[w.index] = CommonWindow(w, eligible, gq, layers, graphs)
        scores.extend(window_scores)
        for rep, maps in graphs.items():
            for a, b in sorted(layers["total"]):
                layer = "persistent" if (a, b) in layers["persistent"] else "division"
                edges.append(dict(embryo=embryo, window=w.index, representation=rep, layer=layer,
                                  root_a=a, root_b=b) | {key: m.get((a, b), 0.) for key, m in maps.items()})
    info = dict(embryo=embryo, train_embryos=";".join(fitted.train_embryos), seconds=perf_counter()-started)
    return reads, windows, edges, scores, (fitted, shares), info


def score_row(w, embryo, rep, layer, arm, metric, value, n_pairs, **extra):
    return dict(embryo=embryo, window=w.index, representation=rep, layer=layer,
                arm=arm, metric=metric, value=value, candidate_edges=n_pairs, **extra)


def donor_start_rows(study, observations, embryo, windows):
    active = observations[embryo].active
    for group in windows.values():
        w = group.window
        age = w.pre - study.clocks[embryo][0]
        for donor, block in observations.items():
            if donor == embryo:
                continue
            frame, status = same_stage_start(active[w.pre], age, study.clocks[donor][0],
                                             block.active, [block.raw[rep] for rep in PRIMARY])
            yield dict(embryo=embryo, window=w.index, donor=donor, donor_frame=frame, status=status)


def individual_fold(training, observations, embryo, windows, fit_and_shares, rep, donors):
    study = training[rep]
    active = observations[embryo].active
    start = study.clocks[embryo][0]
    fitted, shares = fit_and_shares
    codes = {name: code for code, name in study.symbols.items()}
    events = lineage_events(study, embryo)
    distance = DISTANCES[rep]
    start_frames = {g.window.pre: denoise.endpoint_frames(active, g.window.pre, 5) for g in windows.values()}
    wanted = {t for ts in start_frames.values() for t in ts}
    frequency = forecast.frequency_frames(study, embryo, active, start, wanted)
    scores, offsets, donor_scores, donor_status = [], [], [], []
    by_window = defaultdict(list)
    for row in donors:
        by_window[row["window"]].append(row)
    for index, group in windows.items():
        w, nodes, gq = group.window, group.roots, group.end_groups
        maps = group.graphs[rep]
        anchor = denoise.median_read(frequency, start_frames[w.pre], active[w.pre],
                                    geometry=False, width=5)[0]
        if anchor is None or not nodes <= anchor.present:
            raise ValueError("common window has no readable start template")
        gp = {root: {root} for root in nodes}
        initial = mapping(anchor, gp, nodes, 0.)
        conditioned = {arm: add_individual_offset(maps["frequency"], maps["start"], initial, weight)
                       for arm, weight in CONDITIONS.items()}
        schedule = arms.start_schedule(embryo, w, active, events, None)
        donor_values = defaultdict(list)
        count = 0
        for row in by_window[index]:
            if row["status"] != "ok":
                continue
            donor, frame = row["donor"], row["donor_frame"]
            grid = hold_start(observations[donor].files[frame])
            if distance is not None:
                grid = fill_labels(grid, study.symbols, tissue_domain(grid), distance)
            held = hold_read(grid, schedule, fitted, shares[rep], study.transforms[donor], codes, study.symbols)
            covered = metrics.covered_roots(gq, held.present)
            donor_status.append(row | dict(representation=rep, n_missing_roots=len(nodes - covered),
                                           status="ok" if nodes <= covered else "missing_end_roots"))
            if not nodes <= covered:
                continue
            count += 1
            areas = mapping(held, gq, nodes)
            for layer, pairs in group.layers.items():
                loss = graph_score(areas, maps["observed"], pairs)
                for metric in CONTACT:
                    value = loss[metric]
                    if value is not None:
                        donor_values[layer, metric].append(value)
                    donor_scores.append(
                        score_row(w, embryo, rep, layer, "mismatch", metric, value, len(pairs),
                                  donor=donor, donor_frame=frame)
                    )
        for layer, pairs in group.layers.items():
            for arm, areas in conditioned.items():
                loss = graph_score(areas, maps["observed"], pairs)
                scores.extend(score_row(w, embryo, rep, layer, arm, m, loss[m], len(pairs)) for m in CONTACT)
            for metric in CONTACT:
                values = donor_values[layer, metric]
                # Use all readable donors. Empty unions in any such donor make a
                # layer unscorable rather than silently select donors by outcome.
                value = mean(values) if count and len(values) == count else None
                scores.append(score_row(w, embryo, rep, layer, "mismatch", metric, value, len(pairs),
                                        n_donors=count, n_donors_scored=len(values)))
        for a, b in sorted(group.layers["total"]):
            pair = a, b
            offsets.append(dict(embryo=embryo, window=index, representation=rep, root_a=a, root_b=b,
                                template_start=initial.get(pair, 0.)) |
                           {arm: areas.get(pair, 0.) for arm, areas in conditioned.items()})
    return scores, offsets, donor_scores, donor_status


def pair_tables(scores, scales, comparisons, representations, *, require_all=False):
    summary, evidence = [], []
    for layer in LAYERS:
        for metric in CONTACT:
            selected = scores.loc[(scores.layer == layer) & (scores.metric == metric)]
            for a, b in comparisons:
                left = selected.loc[selected.arm.eq(a)]
                right = selected.loc[selected.arm.eq(b)]
                keys = ["embryo", "window", "representation", "metric", "candidate_edges"]
                paired = left[keys + ["value"]].merge(right[keys + ["value"]], on=keys,
                                                     suffixes=("_a", "_b"), validate="one_to_one")
                paired = paired.dropna(subset=["value_a", "value_b"])
                if require_all:
                    complete = paired.groupby(["embryo", "window"]).representation.transform("nunique")
                    paired = paired.loc[complete.eq(len(representations))]
                paired = paired.assign(value=paired.value_a - paired.value_b, layer=layer, arm_a=a, arm_b=b)
                evidence.extend(paired.to_dict("records"))
                for rep in representations:
                    reference = scales.loc[(scales.representation == rep) & (scales.metric == metric)].iloc[0]
                    stats = summarize_pair(paired.loc[paired.representation.eq(rep)], reference.scale,
                                           int(reference.n_embryos), len(EMBRYOS))
                    summary.append(dict(representation=rep, layer=layer, metric=metric, arm_a=a, arm_b=b,
                                        scale_source=reference.perturbation, **stats))
    return summary, evidence


def embryo_errors(rows):
    keys = ["representation", "layer", "metric", "arm", "embryo"]
    values = rows.groupby(keys, sort=True).value.agg(value="median", n_windows="count").reset_index()
    return values.sort_values(keys)


def shape_descriptions(study, observations, common, donors):
    """Use same donor frame and paired, readable survivors on original labels."""
    donor_by_window = defaultdict(list)
    for row in donors:
        if row["status"] == "ok":
            donor_by_window[row["embryo"], row["window"]].append(row)
    geometry_cache = {}

    def start_geometry(embryo, t):
        key = embryo, t
        if key not in geometry_cache:
            block = observations[embryo]
            grid = hold_start(block.files[t])
            geometry_cache[key] = metrics.cell_geometry(grid, study.symbols, arms.GRID, None)
        return geometry_cache[key]

    scores, details = [], []
    for embryo, windows in common.items():
        obs = observations[embryo]
        for index, group in windows.items():
            w = group.window
            survivors = group.roots & obs.active[w.post]
            own = start_geometry(embryo, w.pre)
            final = obs.smooth["original"][w.post].geometry
            raw_errors = defaultdict(list)
            for row in donor_by_window[embryo, index]:
                other = start_geometry(row["donor"], row["donor_frame"])
                cells = survivors & own.keys() & final.keys() & other.keys()
                for metric in SHAPE:
                    names = [cell for cell in sorted(cells)
                             if all(g[cell][metric] is not None for g in (own, final, other))]
                    if not names:
                        continue
                    a = mean(abs(own[cell][metric] - final[cell][metric]) for cell in names)
                    b = mean(abs(other[cell][metric] - final[cell][metric]) for cell in names)
                    raw_errors[metric].append((a, b))
                    details.append(row | dict(metric=metric, n_cells=len(names), hold=a, mismatch=b))
            for metric in SHAPE:
                values = raw_errors[metric]
                for i, arm in enumerate(("hold", "mismatch")):
                    value = mean(v[i] for v in values) if values else None
                    scores.append(dict(embryo=embryo, window=index, representation="original", layer="persistent",
                                       arm=arm, metric=metric, value=value, n_donors=len(values)))
    return scores, details
