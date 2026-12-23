"""Causal-start, equally processed contact forecasts for CShaper development windows."""

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import file_digest
from itertools import combinations, product
from math import ceil
from statistics import mean, median
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.io import cshaper
from embryo4d.models import shape_feedback

from . import exam_a_arms as arms, exam_a_denoise as denoise, exam_a_metrics as metrics
from . import exam_a_denoise_forecast as forecast
from . import template_check as previous
from .contact_study import EMBRYOS
from .cpm_eval import tissue_domain
from .cpm_seamless_exam import load_schedule
from .exam_a_arms_trial import fit_fold
from .seamless import fill_labels, measure_gaps

PRIMARY_WEIGHT = "05"
PRIMARY_METRIC = "jaccard"
ALIGN = "own_gap_d"
LAYERS = (*previous.LAYERS, "daughters", "sisters", "new_edges")
WEIGHTS = {"05": .5, "10": 1.}
ARMS = ("template", "hold", "mismatch", *(
    f"{arm}_{weight}" for arm in ("conditional", "shrink", "mismatch_residual") for weight in WEIGHTS
))
COMPARISONS = (("hold", "mismatch"), *(
    (f"conditional_{weight}", base) for weight in WEIGHTS
    for base in ("template", "hold", f"mismatch_residual_{weight}", f"shrink_{weight}")
), *((f"shrink_{weight}", "template") for weight in WEIGHTS))
COVERAGE_COMPARISONS = (("hold", "mismatch"), ("conditional_05", "template"),
                        ("conditional_10", "template"))


def start_frames(active, reads, anchor, mode):
    """Only the anchor and its immediately preceding same-roster segment."""
    if anchor not in reads:
        return ()
    earlier = []
    if mode == "B":
        for frame in range(anchor - 1, anchor - 5, -1):
            if active.get(frame) != active[anchor]:
                break
            if frame in reads:
                earlier.append(frame)
    return (*reversed(earlier), anchor)


def reduce_start(reads, frames, names):
    minimum = len(frames) // 2 + 1
    samples = [reads[frame] for frame in frames]
    support = {cell: {i for i, read in enumerate(samples) if cell in read.present}
               for cell in names}
    covered = {cell for cell, indices in support.items() if len(indices) >= minimum}
    areas, incomplete = {}, set()
    for pair in combinations(sorted(covered), 2):
        indices = support[pair[0]] & support[pair[1]]
        if len(indices) < minimum:
            incomplete.update(pair)
            continue
        area = median(samples[i].areas.get(pair, 0.) for i in indices)
        if area > 0:
            areas[pair] = area
    present = covered - incomplete
    return arms.Prediction(present, {p: a for p, a in areas.items() if present.issuperset(p)}, None)


def threshold(areas):
    return {pair: area for pair, area in areas.items() if area >= arms.THRESHOLD}


def map_areas(read, groups, roots):
    return threshold(previous.mapping(read, groups, roots, threshold=0.))


def predict_graphs(template, start, anchor, held, *, donor=None):
    """Use the same threshold at the output of every formula, including w=0."""
    output = {"template": previous.add_individual_offset(template, start, anchor, 0.),
              "hold": threshold(held)}
    for suffix, weight in WEIGHTS.items():
        output[f"conditional_{suffix}"] = previous.add_individual_offset(template, start, anchor, weight)
        output[f"shrink_{suffix}"] = threshold({
            p: (1 - weight) * template.get(p, 0.) + weight * start.get(p, 0.)
            for p in template.keys() | start.keys()
        })
    if donor is not None:
        output.update(donor_graphs(template, anchor, *donor))
    return output


def donor_graphs(template, anchor, start, held):
    return {"mismatch": threshold(held)} | {
        f"mismatch_residual_{suffix}": previous.add_individual_offset(template, start, anchor, weight)
        for suffix, weight in WEIGHTS.items()
    }


def lift_roots(start, end_template, groups):
    lifted = {}
    for (a, b), area in start.items():
        edges = [tuple(sorted(pair)) for pair in product(sorted(groups[a]), sorted(groups[b]))]
        shares = [end_template.get(edge, 0.) for edge in edges]
        total = sum(shares)
        for edge, share in zip(edges, shares, strict=True):
            value = area * (share / total if total else 1 / len(edges))
            if value > 0:
                lifted[edge] = value
    return lifted


def named_layers(groups, divisions, pre, post, start, observed):
    aliases = {leaf: root for root, leaves in groups.items() for leaf in leaves}
    daughters = {child for e in divisions if pre < e.frame <= post for child in e.daughters}
    daughters &= aliases.keys()
    sisters = {tuple(sorted(e.daughters)) for e in divisions if pre < e.frame <= post
               and aliases.keys() >= set(e.daughters)}
    other = {p for p in combinations(sorted(aliases), 2) if daughters.intersection(p)} - sisters
    new = {p for p in observed if aliases[p[0]] != aliases[p[1]]
           and tuple(sorted((aliases[p[0]], aliases[p[1]]))) not in start}
    return {"daughters": other, "sisters": sisters, "new_edges": new}


def gap_calibration(raw, domain):
    histogram, qc = measure_gaps(raw, domain)
    positive = {r["gap_voxels"]: r["noncavity_faces"] for r in histogram if r["gap_voxels"] > 0}
    count = sum(positive.values())

    def quantile(q):
        cumulative = 0
        for width, n in sorted(positive.items()):
            cumulative += n
            if cumulative >= ceil(q * count):
                return width
        return 0

    p50, p95 = (quantile(q) if count else 0 for q in (.5, .95))
    return histogram, qc | dict(n_positive_faces=count, median_um=p50 * arms.GRID,
                                p95_um=p95 * arms.GRID, d_um=min(.75, ceil(p95 / 2) * arms.GRID))


def observe(repo, source, symbols, embryo, clock):
    """Rebuild the primary filled representation and the calibration input manifest."""
    started = perf_counter()
    active, divisions, windows, snapshots, _ = load_schedule(repo, embryo, clock)
    files = {t: p for t, p in cshaper.list_segcell_files(source, embryo).items() if t in active}
    raw_reads = {rep: {} for rep in previous.PRIMARY}
    volumes, hashes = [], []
    for frame, path in sorted(files.items()):
        with path.open("rb") as handle:
            hashes.append(dict(embryo=embryo, frame=frame, file=path.name,
                               sha256=file_digest(handle, "sha256").hexdigest()))
        grid = previous.hold_start(path)
        existing = snapshots.get((frame, arms.GRID, arms.GAP))
        raw_reads["original"][frame] = (arms.Prediction(*existing, None) if existing is not None
                                        else previous.contact_read(grid, symbols))
        filled = fill_labels(grid, symbols, tissue_domain(grid), previous.DISTANCES["d050"])
        raw_reads["d050"][frame] = previous.contact_read(filled, symbols)
        voxels = np.bincount(filled.ravel())
        volumes.extend(dict(embryo=embryo, frame=frame, cell=symbols[code], filled_voxels=int(voxels[code]))
                       for code in np.flatnonzero(voxels) if code)
    smooth = {rep: endpoint_reads(reads, active, {w.post for w in windows})
              for rep, reads in raw_reads.items()}
    return previous.Observation(embryo, active, divisions, windows, files, raw_reads, smooth,
                                volumes, hashes, perf_counter() - started)


def endpoint_reads(reads, active, centers):
    return {center: denoise.median_read(reads, denoise.endpoint_frames(active, center, 5),
                                       active[center], geometry=False, width=5)[0]
            for center in centers}


def training_representations(study, observations):
    frames = []
    for old in study.frames:
        read = observations[old.embryo].raw["d050"].get(old.frame)
        if read is not None:
            frames.append(replace(old, present=old.present & read.present, areas=read.areas))
    counts = pd.DataFrame([r for obs in observations.values() for r in obs.volume_rows])
    volumes = study.volumes.merge(counts, on=["embryo", "frame", "cell"], how="left", validate="one_to_one")
    volumes["n_voxels"] = volumes.filled_voxels.fillna(volumes.n_voxels)
    return {"original": study, "d050": replace(study, frames=tuple(frames),
                  volumes=volumes.drop(columns="filled_voxels"))}


def gap_observe(symbols, obs):
    onset = min(obs.active)
    grid = previous.hold_start(obs.files[onset])
    histogram, calibration = gap_calibration(grid, tissue_domain(grid))
    calibration.update(embryo=obs.embryo, frame=onset)
    distance = calibration["d_um"]
    if distance == previous.DISTANCES["d050"]:
        reads = obs.raw["d050"]
    elif distance == 0:
        reads = obs.raw["original"]
    else:
        wanted = {w.pre for w in obs.windows}
        wanted.update(t for w in obs.windows for t in denoise.endpoint_frames(obs.active, w.post, 5))
        # Donor anchors may lie between the target's planned windows.
        wanted.update(obs.active)
        reads = {}
        for t in sorted(wanted.intersection(obs.files)):
            grid = previous.hold_start(obs.files[t])
            reads[t] = previous.contact_read(fill_labels(grid, symbols, tissue_domain(grid), distance), symbols)
    return (replace(obs, raw=obs.raw | {ALIGN: reads}, smooth=obs.smooth | {
                ALIGN: endpoint_reads(reads, obs.active, {w.post for w in obs.windows})}),
            [dict(embryo=obs.embryo, frame=onset) | row for row in histogram], calibration)


def coverage_rows(observations, previous_coverage):
    for rec in previous_coverage.to_dict("records"):
        obs = observations[rec["embryo"]]
        pre, post = rec["pre"], rec["post"]
        n = len(obs.active[pre])
        band = next((label for top, label in ((8, "04–08"), (16, "09–16"), (32, "17–32"),
                                               (50, "33–50")) if n <= top), ">50")
        reasons = []
        for rep in previous.DISTANCES:
            if not rec[f"{rep}_start"]:
                reasons.append(f"{rep}:centered_start_unreadable")
            if not rec[f"{rep}_end"]:
                reasons.append(f"{rep}:centered_end_unreadable")
            if rec[f"{rep}_missing_raw_names"]:
                reasons.append(f"{rep}:single_start_missing_names")
        if rec["status"] != "ok" and not reasons:
            reasons.append(rec["status"])
        yield rec | dict(cell_band=band, n_divisions=sum(pre < e.frame <= post for e in obs.divisions),
                         exclusion_reasons=";".join(reasons))


def root_graphs(read, groups, roots):
    selected = {root: groups[root] for root in roots}
    leaves = {leaf for names in selected.values() for leaf in names}
    named = {p: a for p, a in read.areas.items() if leaves.issuperset(p) and a > 0}
    return {"root": map_areas(read, selected, roots), "named": named}


def score_graphs(graphs, observed, layers):
    for space, predictions in graphs.items():
        for layer, pairs in layers[space].items():
            for arm, graph in predictions.items():
                loss = previous.graph_score(graph, observed[space], pairs)
                for metric in previous.CONTACT:
                    yield layer, arm, metric, loss[metric], len(pairs)


def summarize(scores, scales, comparisons):
    paired_rows, summary = [], []
    for (rep, layer, metric), group in scores.groupby(["representation", "layer", "metric"]):
        reference_rep = "original" if rep == ALIGN else rep
        ref = scales.loc[scales.representation.eq(reference_rep) & scales.metric.eq(metric)].iloc[0]
        wide = group.pivot(index=["embryo", "window", "candidate_edges"], columns="arm", values="value")
        for left, right in comparisons:
            if left not in wide or right not in wide:
                continue
            complete = wide[[left, right]].dropna().reset_index()
            shared = dict(representation=rep, layer=layer, metric=metric, arm_a=left, arm_b=right)
            pairs = complete.rename(columns={left: "value_a", right: "value_b"}).assign(**shared)
            pairs["value"] = pairs.value_a - pairs.value_b
            paired_rows.extend(pairs.to_dict("records"))
            summary.append(shared | dict(scale_source=ref.perturbation,
                           **previous.summarize_pair(pairs, ref.scale, int(ref.n_embryos), len(EMBRYOS))))
    return summary, paired_rows


def score_fold(training, observations, embryo, mode, scope, common, distances=None):
    """Score one held-out embryo, keeping grids in memory only during static replay."""
    study = training["original"]
    obs = observations[embryo]
    active = obs.active
    fitted, shares = fit_fold(study, embryo)
    train = tuple(e for e in EMBRYOS if e != embryo)
    if fitted.train_embryos != train:
        raise ValueError(f"{embryo}: wrong LOEO training fold")
    if scope != "gap":
        filled = training["d050"]
        shares = {"original": shares, "d050": shape_feedback.share_table(
            filled.volumes.loc[filled.volumes.embryo.isin(train)],
            filled.events.loc[filled.events.embryo.isin(train)], embryo)}
    else:
        shares = {ALIGN: shares}
    codes = {name: code for code, name in study.symbols.items()}
    events = previous.lineage_events(study, embryo)
    onset = study.clocks[embryo][0]
    reps = (ALIGN,) if scope == "gap" else previous.PRIMARY
    windows = [w for w in obs.windows if scope == "individual" or w.index in common]
    scores, donor_scores, input_rows, window_rows = [], [], [], []
    for w in windows:
        pre, post = w.pre, w.post
        names = active[pre]
        end_names = active[post]
        end_frames = denoise.endpoint_frames(active, post, 5)
        groups = metrics.root_groups(names, end_names, obs.divisions, post)
        roots = common[w.index] if scope != "individual" else names
        gp = {name: {name} for name in roots}
        schedule = arms.start_schedule(embryo, w, active, events, None)
        read_cache = {}

        def static_read(source, frame, rep):
            key = source, frame, rep
            if key not in read_cache:
                grid = previous.hold_start(observations[source].files[frame])
                distance = distances[source] if rep == ALIGN else previous.DISTANCES[rep]
                if distance:
                    grid = fill_labels(grid, study.symbols, tissue_domain(grid), distance)
                read_cache[key] = previous.hold_read(
                    grid, schedule, fitted, shares[rep], study.transforms[source], codes, study.symbols)
            return read_cache[key]

        for rep in reps:
            reads = obs.raw[rep]
            own_frames = start_frames(active, reads, pre, mode)
            observed = obs.smooth[rep].get(post)
            observed_frames = tuple(t for t in end_frames if t in reads)
            slot = dict(embryo=embryo, window=w.index, pre=pre, post=post, representation=rep)
            window = slot | dict(n_planned_roots=len(names), n_roots=0,
                                 own_anchor=pre, own_input_frames=frame_text(own_frames),
                                 anchor_template_frames=frame_text(own_frames) if scope != "gap" else "",
                                 end_observation_frames=frame_text(observed_frames),
                                 end_template_frames=frame_text(end_frames) if scope != "gap" else "")
            window_rows.append(window)
            if not own_frames or observed is None:
                window.update(status="missing_start_frame" if not own_frames else "missing_end_observation")
                continue
            own = reduce_start(reads, own_frames, names)
            held = reduce_start({t: static_read(embryo, t, rep) for t in own_frames}, own_frames, end_names)
            paired_roots = roots & own.present & metrics.covered_roots(groups, observed.present) & (
                metrics.covered_roots(groups, held.present))
            if scope != "gap":
                frequency = forecast.frequency_frames(training[rep], embryo, active, onset,
                                                      set(own_frames) | set(end_frames))
                anchor = reduce_start(frequency, own_frames, names)
                end_template = denoise.median_read(frequency, end_frames, end_names, geometry=False, width=5)[0]
                if end_template is None:
                    window.update(status="missing_end_template")
                    continue
                paired_roots &= anchor.present & metrics.covered_roots(groups, end_template.present)
            window.update(n_roots=len(paired_roots), scored_roots=";".join(sorted(paired_roots)))
            if len(paired_roots) < 2 or (scope != "individual" and paired_roots != roots):
                window.update(status="insufficient_roots")
                continue
            selected = {k: groups[k] for k in paired_roots}
            own_root = map_areas(own, gp, paired_roots)
            obs_graph = root_graphs(observed, selected, paired_roots)
            obs_graph["named"] = threshold(obs_graph["named"])
            hold_graph = root_graphs(held, selected, paired_roots)
            layers = {"root": previous.partition_edges(active, obs.divisions, pre, post, paired_roots)}
            if scope == "gap":
                predictions = {"root": {"hold": hold_graph["root"]}}
            else:
                template_graph = root_graphs(end_template, selected, paired_roots)
                anchor_root = map_areas(anchor, gp, paired_roots)
                predictions = {"root": predict_graphs(template_graph["root"], own_root, anchor_root,
                                                       hold_graph["root"])}
                if scope == "common":
                    # Ratios use the unthresholded template; scored edges share the output threshold.
                    ratios = template_graph["named"]
                    named_template = threshold(ratios)
                    named_anchor = threshold(lift_roots(anchor_root, ratios, selected))
                    named_start = threshold(lift_roots(own_root, ratios, selected))
                    predictions["named"] = predict_graphs(named_template, named_start, named_anchor,
                                                          hold_graph["named"])
                    layers["named"] = named_layers(selected, obs.divisions, pre, post,
                                                  own_root, obs_graph["named"])
                if scope == "individual":
                    predictions["root"] = {k: v for k, v in predictions["root"].items()
                                           if k in ("template", "hold", "conditional_05", "conditional_10")}
                    total = layers["root"]["total"]
                    if any(previous.graph_score(predictions["root"][arm], obs_graph["root"], total)["jaccard"]
                           is None for arm in ("template", "hold")):
                        window.update(status="undefined_total")
                        continue
            window.update(status="ok")
            scores.extend(slot | dict(layer=l, arm=a, metric=m, value=v, candidate_edges=n)
                          for l, a, m, v, n in score_graphs(predictions, obs_graph, layers))

            values = defaultdict(list)
            count = 0
            for donor, other in observations.items():
                if donor == embryo:
                    continue
                # The gap sensitivity keeps the original common-window matching rule.
                matching = (rep,) if scope == "individual" else previous.PRIMARY
                frame, status = previous.same_stage_start(names, pre - onset, study.clocks[donor][0],
                                                          other.active, [other.raw[r] for r in matching])
                donor_slot = slot | dict(donor=donor, donor_anchor=frame, donor_input_frames="", status=status)
                input_rows.append(donor_slot)
                if frame is None:
                    continue
                other_reads = other.raw[rep]
                frames = start_frames(other.active, other_reads, frame, mode)
                donor_slot["donor_input_frames"] = frame_text(frames)
                if not frames:
                    donor_slot.update(status="missing_start_frame")
                    continue
                source_start = reduce_start(other_reads, frames, names)
                if not paired_roots <= source_start.present:
                    donor_slot.update(status="missing_start_roots")
                    continue
                donor_held = reduce_start({t: static_read(donor, t, rep) for t in frames}, frames, end_names)
                if not paired_roots <= metrics.covered_roots(groups, donor_held.present):
                    donor_slot.update(status="missing_end_roots")
                    continue
                count += 1
                h = root_graphs(donor_held, selected, paired_roots)
                if scope == "gap" or scope == "individual":
                    mismatch = {"root": {"mismatch": h["root"]}}
                else:
                    source_root = map_areas(source_start, gp, paired_roots)
                    mismatch = {"root": donor_graphs(template_graph["root"], anchor_root, source_root, h["root"]),
                                "named": donor_graphs(named_template, named_anchor,
                                    threshold(lift_roots(source_root, ratios, selected)), h["named"])}
                for layer, arm, metric, value, n in score_graphs(mismatch, obs_graph, layers):
                    values[layer, arm, metric, n].append(value)
                    donor_scores.append(slot | dict(donor=donor, donor_frame=frame, layer=layer, arm=arm,
                                                    metric=metric, value=value, candidate_edges=n))
            for space, space_layers in layers.items():
                donor_arms = ("mismatch",) if scope != "common" else (
                    "mismatch", "mismatch_residual_05", "mismatch_residual_10")
                for layer, pairs in space_layers.items():
                    for arm, metric in product(donor_arms, previous.CONTACT):
                        evidence = values[layer, arm, metric, len(pairs)]
                        finite = [v for v in evidence if v is not None]
                        value = mean(finite) if count and len(finite) == count else None
                        scores.append(slot | dict(arm=arm, layer=layer, metric=metric, value=value,
                                           candidate_edges=len(pairs), n_donors=count, n_donors_scored=len(finite)))
    return scores, donor_scores, input_rows, window_rows, dict(embryo=embryo, train_embryos=";".join(train))


def frame_text(frames):
    return ";".join(map(str, frames))


def match_gap(original, original_donors, aligned, aligned_donors):
    """Use the intersection of readable donor IDs in both representations per window."""
    keys = ["embryo", "window", "layer", "metric", "candidate_edges"]
    donor_keys = [*keys, "donor", "donor_frame"]
    old_donors = original_donors.loc[
        original_donors.representation.eq("original") & original_donors.arm.eq("mismatch")]
    donor_union = old_donors[donor_keys + ["value"]].merge(
        aligned_donors[donor_keys + ["value"]], on=donor_keys, suffixes=("_original", "_aligned"),
        validate="one_to_one")
    donor_union["valid_pair"] = donor_union[["value_original", "value_aligned"]].notna().all(axis=1)
    mean_rows = donor_union.groupby(keys, as_index=False).agg(
        n_donors=("donor", "size"), n_valid=("valid_pair", "sum"),
        value_original=("value_original", "mean"), value_aligned=("value_aligned", "mean"))
    mean_rows = mean_rows.loc[mean_rows.n_donors.eq(mean_rows.n_valid)]
    left = original.loc[original.representation.eq("original") & original.arm.eq("hold")]
    right = aligned.loc[aligned.arm.eq("hold")]
    matched = left[keys + ["value"]].merge(right[keys + ["value"]], on=keys, validate="one_to_one",
                                          suffixes=("_hold_original", "_hold_aligned"))
    matched = matched.merge(mean_rows, on=keys, validate="one_to_one").dropna()
    score_tables = []
    for suffix, rep in (("original", "original"), ("aligned", ALIGN)):
        for arm, column in (("hold", f"value_hold_{suffix}"), ("mismatch", f"value_{suffix}")):
            score_tables.append(matched[keys + ["n_donors", column]].rename(columns={column: "value"})
                                .assign(representation=rep, arm=arm))
    return pd.concat(score_tables, ignore_index=True), donor_union
