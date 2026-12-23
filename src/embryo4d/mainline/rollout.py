"""Causal graph rollouts on fixed CShaper windows with descriptive endpoint scores."""

from dataclasses import replace
from itertools import combinations, islice

import numpy as np

from . import dev_diagnostics as dev
from . import exam_a_arms as arms, exam_a_denoise as denoise, exam_a_metrics as metrics
from . import fair_check as fair, template_check as previous
from .cpm_eval import tissue_domain
from .exam_a_collection import DT
from .seamless import fill_labels

STEPS = 3
WEIGHT = .5
ARMS = ("decay", "constant", "template", "hold", "mismatch")
COMPARISONS = (("decay", "template"), ("decay", "hold"), ("decay", "mismatch"),
               ("constant", "template"))


def plan_steps(windows, selected):
    """Preserve planned horizons even where the frozen sequence has missing reads."""
    first = next((i for i, window in enumerate(windows) if window.post in selected), None)
    if first is None:
        return []
    planned = list(islice(windows, first, first + STEPS))
    if any(a.post != b.pre for a, b in zip(planned, planned[1:])):
        raise ValueError("nonconsecutive rollout clock")
    return [(w, w.post in selected) for w in planned]


def initial_residual(start, template, present):
    own, anchor = fair.threshold(start), fair.threshold(template)
    return {pair: own.get(pair, 0.) - anchor.get(pair, 0.)
            for pair in sorted(own.keys() | anchor.keys()) if present.issuperset(pair)}


def lift_signed(offset, template, groups):
    """Split positive and negative root deviations using the same template ratios."""
    positive = {p: v for p, v in offset.items() if v > 0 and groups.keys() >= set(p)}
    negative = {p: -v for p, v in offset.items() if v < 0 and groups.keys() >= set(p)}
    pos = fair.lift_roots(positive, template, groups)
    neg = fair.lift_roots(negative, template, groups)
    return {p: pos.get(p, 0.) - neg.get(p, 0.) for p in sorted(pos.keys() | neg.keys())}


def roll_predictions(start, initial_template, steps, *, present=None):
    """Predict every future graph with no endpoint observation in the interface."""
    if present is None:
        present = {cell for edge in start.keys() | initial_template.keys() for cell in edge}
    decay = initial_residual(start, initial_template, present)
    constant = {pair: WEIGHT * value for pair, value in decay.items()}
    output = []
    for template, groups in steps:
        # Carry the signed state before applying the observation-domain cutoff.
        decay = lift_signed({p: WEIGHT * v for p, v in decay.items()}, template, groups)
        constant = lift_signed(constant, template, groups)
        graphs = {"template": template}
        for name, delta in (("decay", decay), ("constant", constant)):
            graphs[name] = {p: template.get(p, 0.) + delta.get(p, 0.)
                            for p in sorted(template.keys() | delta.keys())}
        output.append(graphs)
    return output


def root_areas(graph, groups, roots):
    """Apply the area cutoff after aggregation, including signed predictions."""
    positive = {p: v for p, v in graph.items() if v > 0}
    negative = {p: -v for p, v in graph.items() if v < 0}
    pos = metrics.mapped_areas(positive, groups, roots, threshold=0.)[0]
    neg = metrics.mapped_areas(negative, groups, roots, threshold=0.)[0]
    return fair.threshold({p: pos.get(p, 0.) - neg.get(p, 0.) for p in sorted(pos.keys() | neg.keys())})


def replay_grid(grid, schedule, fitted, shares, transform, codes):
    """Use the original static operator, retaining the readable branches on failure."""
    try:
        return arms.hold_grid(grid, schedule, fitted, shares, transform, codes)
    except ValueError as exc:
        if str(exc) != "a splittable region has fewer than two voxels":
            raise
    for frame, batch in sorted(schedule.batches.items()):
        for event in batch:
            if np.count_nonzero(grid == codes[event[0]]) < 2:
                continue
            single = replace(schedule, batches={frame: [event]})
            grid = arms.hold_grid(grid, single, fitted, shares, transform, codes)
    return grid


def hold_predictions(data, embryo, rep, plan, frames, fitted, shares):
    """Continue each step's static grid from the previous predicted grid only."""
    study, block = data.study, data.observations[embryo]
    events = previous.lineage_events(study, embryo)
    codes = {name: code for code, name in study.symbols.items()}
    grids = {}
    for frame in frames:
        grid = previous.hold_start(block.files[frame])
        distance = previous.DISTANCES[rep]
        if distance:
            grid = fill_labels(grid, study.symbols, tissue_domain(grid), distance)
        grids[frame] = grid
    output = []
    for w, _ in plan:
        schedule = arms.start_schedule(embryo, w, block.active, events, None)
        for frame, grid in grids.items():
            grids[frame] = replay_grid(grid, schedule, fitted, shares[rep], study.transforms[embryo], codes)
        reads = {frame: previous.contact_read(grid, study.symbols) for frame, grid in grids.items()}
        output.append(fair.reduce_start(reads, frames, block.active[w.post]))
    return output


def donor_inputs(data, embryo, rep, anchor, names, own_support):
    for donor, block in data.observations.items():
        if donor == embryo:
            continue
        age = anchor - data.study.clocks[embryo][0]
        center, status = previous.same_stage_start(names, age, data.study.clocks[donor][0],
                                                   block.active, [block.raw[r] for r in previous.PRIMARY])
        if center is None:
            yield donor, center, (), status, None
            continue
        frames = fair.start_frames(block.active, block.raw[rep], center, "B")
        start = fair.reduce_start(block.raw[rep], frames, names)
        status = "ok" if own_support <= start.present else "missing_start_roots"
        yield donor, center, frames, status, start


def read_frozen_endpoint(block, rep, window, evidence):
    allowed = denoise.endpoint_frames(block.active, window.post, 5)
    observed, info = denoise.median_read(block.raw[rep], allowed, block.active[window.post],
                                        geometry=False, width=5)
    if info["used_frames"] != evidence.frames:
        raise ValueError(f"{block.embryo}/{rep}/{window.index}: prior read frame list has changed")
    return observed


def result_row(key, arm, score, status):
    return [key | dict(arm=arm, metric=metric, value=score.get(metric), status=status)
            for metric in previous.CONTACT]


def score_rollout(data, embryo, coverage):
    """Fit once, run all predicted states, then read and score held-out endpoints."""
    block = data.observations[embryo]
    fitted, shares = dev.static_fold(data, embryo)
    scores, donor_scores, graph_evidence, schedule_rows, start_rows = [], [], [], [], []
    for rep in previous.PRIMARY:
        clock = {r.post: r for r in coverage if r.representation == rep}
        if set(clock) != {w.post for w in block.windows}:
            raise ValueError(f"{embryo}/{rep}: prior window schedule has changed")
        plan = plan_steps(block.windows, {post for post, item in clock.items() if item.selected})
        if not plan:
            for step in range(1, STEPS + 1):
                key = dict(embryo=embryo, representation=rep, step=step)
                schedule_rows.append(key | dict(status="no_initial_window"))
                for arm in ARMS:
                    scores.extend(result_row(key, arm, {}, "no_initial_window"))
            continue

        anchor = plan[0][0].pre
        names = block.active[anchor]
        frames = fair.start_frames(block.active, block.raw[rep], anchor, "B")
        own = fair.reduce_start(block.raw[rep], frames, names) if frames else None
        initial_key = dict(embryo=embryo, representation=rep, anchor=anchor)
        good_start = own is not None and len(own.present) >= 2
        start_rows.append(initial_key | dict(source=embryo, source_anchor=anchor, frames=fair.frame_text(frames),
                         status="ok" if good_start else "missing_start_roots",
                         readable_roots=";".join(sorted(own.present)) if own else ""))
        templates, template_frames, groups_by_step = [], [], []
        own_predictions, held, others = [], [], {}
        if good_start:
            anchor_template = fair.reduce_start({t: data.frequency(embryo, rep, t) for t in frames}, frames, names)
            for w, _ in plan:
                roster = block.active[w.post]
                groups = metrics.root_groups(block.active[w.pre], roster, block.divisions, w.post)
                settle = denoise.endpoint_frames(block.active, w.post, 5)
                ref = data.template(embryo, rep, w.post, settle, 1 if len(settle) == 1 else 5)
                templates.append((ref.areas, groups))
                template_frames.append(settle)
                groups_by_step.append(groups)
            own_predictions = roll_predictions(own.areas, anchor_template.areas, templates, present=own.present)
            held = hold_predictions(data, embryo, rep, plan, frames, fitted, shares)
            for donor, center, inputs, status, start in donor_inputs(data, embryo, rep, anchor, names, own.present):
                start_rows.append(initial_key | dict(source=donor, source_anchor=center,
                    frames=fair.frame_text(inputs), status=status,
                    readable_roots=";".join(sorted(start.present)) if start else ""))
                if status == "ok":
                    others[donor] = roll_predictions(start.areas, anchor_template.areas, templates,
                                                     present=own.present)

        # Neither the graph recurrence nor the static replay takes these reads as inputs.
        for index in range(STEPS):
            step = index + 1
            key = dict(embryo=embryo, representation=rep, step=step, anchor=anchor)
            status = "outside_planned_clock"
            roots = set()
            count = 0
            if index < len(plan):
                w, readable = plan[index]
                item = clock[w.post]
                key.update(window=w.index, pre=w.pre, post=w.post, elapsed_min=(w.post - anchor) * DT,
                           observed_frames=item.frames, frozen_selected=bool(readable),
                           template_frames=fair.frame_text(template_frames[index]) if good_start else "")
                if w.index != item.window:
                    raise ValueError(f"{embryo}: prior window index has changed")
                status = "missing_start_roots"
                if good_start:
                    status = "endpoint_not_selected"
                    if readable:
                        observed = read_frozen_endpoint(block, rep, w, item)
                        status = "missing_endpoint" if observed is None else "insufficient_common_roots"
                        if observed is not None:
                            groups = groups_by_step[index]
                            initial_lineage = metrics.root_groups(own.present, block.active[w.pre],
                                                                  block.divisions, w.pre)
                            descendants = set().union(*initial_lineage.values())
                            roots = (descendants & metrics.covered_roots(groups, observed.present)
                                     & metrics.covered_roots(groups, held[index].present))
                            if len(roots) >= 2:
                                status = "ok"
                                count = len(others)
                                obs_graph = dev.area_read(observed, groups, roots)
                                arms_to_score = own_predictions[index] | {"hold": held[index].areas}
                                edges = list(combinations(sorted(roots), 2))
                                graph_slot = key | dict(roots=";".join(sorted(roots)), edges=dev.encode_edges(edges))
                                def score_one(arm, source, graph):
                                    root_graph = root_areas(graph, groups, roots)
                                    graph_evidence.append(graph_slot | dict(arm=arm, source=source,
                                                          areas=dev.encode_vector(dev.vector(root_graph, edges))))
                                    return metrics.network_metrics(root_graph, obs_graph, roots)

                                graph_evidence.append(graph_slot | dict(arm="observation", source=embryo,
                                                      areas=dev.encode_vector(dev.vector(obs_graph, edges))))
                                for arm, graph in arms_to_score.items():
                                    stat = score_one(arm, embryo, graph)
                                    scores.extend(result_row(key, arm, stat, status))
                                mismatches = {m: [] for m in previous.CONTACT}
                                for donor, prediction in others.items():
                                    stat = score_one("mismatch", donor, prediction[index]["decay"])
                                    for metric in previous.CONTACT:
                                        mismatches[metric].append(stat[metric])
                                        donor_scores.append(key | dict(donor=donor, metric=metric, value=stat[metric]))
                                mismatch = {m: float(np.mean(v)) if v and None not in v else None
                                            for m, v in mismatches.items()}
                                scores.extend(result_row(key, "mismatch", mismatch,
                                                         status if count else "no_eligible_donors"))
            schedule_rows.append(key | dict(status=status, n_roots=len(roots), n_donors=count,
                                           prediction_advanced=bool(good_start and index < len(plan))))
            if status != "ok":
                for arm in ARMS:
                    scores.extend(result_row(key, arm, {}, status))
    return scores, donor_scores, graph_evidence, schedule_rows, start_rows
