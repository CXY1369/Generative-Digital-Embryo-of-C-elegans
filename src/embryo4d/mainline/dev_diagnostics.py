"""Development-only diagnostics on the fair-check window and lineage conventions."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, pairwise
from math import ceil
from statistics import median

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

from embryo4d.mainline import exam_a_arms as arms, exam_a_denoise as denoise
from embryo4d.mainline import exam_a_denoise_forecast as forecast, exam_a_metrics as metrics
from embryo4d.mainline import fair_check as fair, template_check as previous
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.mainline.cpm_eval import tissue_domain
from embryo4d.mainline.exam_a_arms_summary import cluster_summary
from embryo4d.mainline.exam_a_arms_trial import fit_fold
from embryo4d.mainline.exam_a_collection import DT
from embryo4d.mainline.seamless import fill_labels
from embryo4d.models import shape_feedback


def nonoverlap_centers(frames_by_center):
    selected = []
    for center, frames in sorted(frames_by_center.items()):
        if not frames:
            continue
        if selected:
            earlier = frames_by_center[selected[-1]]
            if max(earlier) >= min(frames):
                continue
            if (len(earlier) == len(frames) == 1) and (frames[0] - earlier[0]) * DT < 10:
                continue
        selected.append(center)
    return selected


def directional_summary(rows, direction):
    result = cluster_summary(rows)
    sign_count = result["n_negative" if direction < 0 else "n_positive"]
    boundary = result["ci_high" if direction < 0 else "ci_low"]
    passed = bool(sign_count >= 12 and direction * result["median"] > 0 and direction * boundary > 0)
    return result | dict(passed=passed)


def vector(areas, edges):
    return np.array([areas.get(edge, 0.) for edge in edges], dtype=float)


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(np.dot(x, y) / scale, -1., 1.)) if scale > 0 else np.nan


def area_read(read, groups, roots):
    return fair.map_areas(read, groups, roots)


def stage_graph(block, onset, representation, groups, *, count, age, cached_read=None):
    """Match a complete graph without mixing edges or silently changing lineages."""
    all_names = set().union(*groups.values())
    reads = block.raw[representation]
    candidates = [frame for frame, roster in block.active.items()
                  if all_names <= roster and frame in reads]
    for center in sorted(candidates, key=lambda t: (abs(len(block.active[t]) - count),
                                                    abs(t - onset - age), t)):
        projected = metrics.root_groups(groups.keys(), block.active[center], block.divisions, center)
        if projected != groups:
            continue
        frames = tuple(t for t in denoise.endpoint_frames(block.active, center, 5) if t in reads)
        if cached_read is None:
            read, _ = denoise.median_read(reads, frames, block.active[center], geometry=False, width=5)
        else:
            read = cached_read(block.embryo, representation, center)
        if read is not None and all_names <= read.present:
            return area_read(read, groups, groups.keys()), center, frames
    return None, None, ()


@dataclass
class DiagnosticData:
    study: object
    training: dict
    observations: dict

    def __post_init__(self):
        self.endpoint = lru_cache(maxsize=None)(self.endpoint)
        self.frequency = lru_cache(maxsize=None)(self.frequency)

    def endpoint(self, embryo, rep, center):
        block = self.observations[embryo]
        frames = denoise.endpoint_frames(block.active, center, 5)
        return denoise.median_read(block.raw[rep], frames, block.active[center],
                                   geometry=False, width=5)[0]

    def frequency(self, embryo, rep, frame):
        return forecast.frequency_frames(self.training[rep], embryo, self.observations[embryo].active,
                                         self.study.clocks[embryo][0], [frame])[frame]

    def template(self, embryo, rep, center, frames, width):
        names = self.observations[embryo].active[center]
        reads = {t: self.frequency(embryo, rep, t) for t in frames}
        return denoise.median_read(reads, frames, names, geometry=False, width=width)[0]

    def donor_graphs(self, embryo, rep, post, groups):
        target = self.observations[embryo]
        for donor, other in self.observations.items():
            if donor != embryo:
                graph, frame, frames = stage_graph(
                    other, self.study.clocks[donor][0], rep, groups,
                    count=len(target.active[post]), age=post - self.study.clocks[embryo][0],
                    cached_read=self.endpoint)
                yield donor, graph, frame, frames


def temporal(data):
    """Compare same-embryo residuals with equal-weight stage-matched donors."""
    windows, evidence, coverage = [], [], []
    for embryo, block in data.observations.items():
        for rep in previous.PRIMARY:
            frames = {w.post: tuple(t for t in denoise.endpoint_frames(block.active, w.post, 5)
                                   if t in block.raw[rep]) for w in block.windows}
            sequence = nonoverlap_centers({t: ts for t, ts in frames.items()
                                           if data.endpoint(embryo, rep, t) is not None})
            by_time = {w.post: w.index for w in block.windows}
            for t, used in frames.items():
                coverage.append(dict(embryo=embryo, representation=rep, post=t, window=by_time[t],
                                     frames=fair.frame_text(used), selected=t in sequence))
            for lag in (1, 2):
                for left, right in zip(sequence, sequence[lag:]):
                    key = dict(embryo=embryo, representation=rep, lag=lag, window=by_time[right],
                               earlier_window=by_time[left], earlier=left, later=right,
                               earlier_frames=fair.frame_text(frames[left]),
                               later_frames=fair.frame_text(frames[right]))
                    a_read = data.endpoint(embryo, rep, left)
                    b_read = data.endpoint(embryo, rep, right)
                    a_groups = {name: {name} for name in a_read.present}
                    b_groups = metrics.root_groups(a_groups.keys(), block.active[right], block.divisions, right)
                    roots = metrics.covered_roots(b_groups, b_read.present)
                    edges = sorted(combinations(sorted(roots), 2))
                    if len(edges) < 2:
                        windows.append(key | dict(status="insufficient_roots", n_edges=len(edges)))
                        continue
                    b_groups = {root: b_groups[root] for root in roots}
                    a_ref = data.template(embryo, rep, left, denoise.endpoint_frames(block.active, left, 5), 5)
                    b_ref = data.template(embryo, rep, right, denoise.endpoint_frames(block.active, right, 5), 5)
                    a = vector(area_read(a_read, a_groups, roots), edges)
                    b = vector(area_read(b_read, b_groups, roots), edges)
                    ref_a = vector(area_read(a_ref, a_groups, roots), edges)
                    ref_b = vector(area_read(b_ref, b_groups, roots), edges)
                    own = pearson(a - ref_a, b - ref_b)
                    donor_values = []
                    for donor, graph, center, used in data.donor_graphs(embryo, rep, right, b_groups):
                        if graph is None:
                            evidence.append(key | dict(donor=donor, status="unavailable"))
                            continue
                        donor_area = vector(graph, edges)
                        corr = pearson(a - ref_a, donor_area - ref_b)
                        donor_values.append(corr)
                        evidence.append(key | dict(donor=donor, status="ok" if np.isfinite(corr) else "constant",
                            donor_center=center, donor_frames=fair.frame_text(used), correlation=corr,
                            residuals=encode_vector(donor_area - ref_b)))
                    donors = [value for value in donor_values if np.isfinite(value)]
                    null = float(np.mean(donors)) if donors else np.nan
                    windows.append(key | dict(status="ok" if np.isfinite(own - null) else "undefined",
                        n_edges=len(edges), n_donors=len(donors), own=own, null=null, value=own - null,
                        edges=encode_edges(edges), earlier_residual=encode_vector(a - ref_a),
                        later_residual=encode_vector(b - ref_b)))
    return windows, evidence, coverage


def encode_vector(values):
    return ";".join(map(str, values))


def encode_edges(edges):
    return ";".join(f"{a}|{b}" for a, b in edges)


def nuclear_distances(frame, active):
    coords = frame.loc[frame.cell.isin(active)].dropna(subset=["cd_x", "cd_y", "cd_z"]).sort_values("cell")
    if coords.cell.duplicated().any():
        raise ValueError("duplicate nuclear cell in one frame")
    cells = coords.cell.tolist()
    xyz = coords[["cd_x", "cd_y", "cd_z"]].to_numpy()
    i, j = np.triu_indices(len(cells), 1)
    distances = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    if not len(distances) or not (scale := np.median(distances)) > 0:
        return {}
    return dict(zip(combinations(cells, 2), distances / scale, strict=True))


class NuclearTemplates:
    def __init__(self, data, trajectories):
        self.data = data
        self.raw = {(e, t): nuclear_distances(table, data.observations[e].active[t])
                    for (e, t), table in trajectories.groupby(["embryo", "frame"])
                    if t in data.observations[e].active}
        self.read = lru_cache(maxsize=None)(self.read)
        self.references = lru_cache(maxsize=None)(self.references)

    def read(self, embryo, frames, edge, width):
        values = [self.raw.get((embryo, t), {}).get(edge) for t in frames]
        values = [v for v in values if v is not None]
        return median(values) if len(values) >= (1 if width == 1 else 2) else np.nan

    def references(self, count, age, edge, width):
        refs = {}
        for embryo, block in self.data.observations.items():
            onset = self.data.study.clocks[embryo][0]
            centers = [t for t, names in block.active.items() if names.issuperset(edge)]
            for t in sorted(centers, key=lambda t: (abs(len(block.active[t]) - count), abs(t - onset - age), t)):
                frames = denoise.endpoint_frames(block.active, t, width)
                value = self.read(embryo, frames, edge, width)
                if np.isfinite(value):
                    refs[embryo] = value
                    break
        return refs

    def template(self, embryo, center, edge, width, excluded):
        count = len(self.data.observations[embryo].active[center])
        age = center - self.data.study.clocks[embryo][0]
        refs = self.references(count, age, edge, width)
        eligible = [value for donor, value in refs.items() if donor not in excluded]
        return float(np.mean(eligible)) if eligible else np.nan


def nuclear_fit(rows, control):
    features = [np.ones(len(rows)), rows.x]
    if control:
        features.append(rows.z)
    return np.linalg.lstsq(np.column_stack(features), rows.y.to_numpy(), rcond=None)[0]


def cross_channel(data, trajectories, common, carrier_frames, donors):
    """Fit held-out regressions and retain per-edge predictions on matched donors."""
    nuclei = NuclearTemplates(data, trajectories)

    def rows_for(embryo, rep, w, extra_exclusion):
        block = data.observations[embryo]
        pre, post = w.pre, w.post
        edges = sorted(previous.partition_edges(block.active, block.divisions, pre, post,
                                                common[embryo][w.index])["persistent"])
        end_frames = carrier_frames[embryo, w.index, rep]
        excluded = {embryo} | extra_exclusion
        training = data.training[rep]
        if extra_exclusion:
            training = replace(training, frames=tuple(t for t in training.frames
                                                      if t.embryo not in extra_exclusion))
        anchor = forecast.frequency_frames(training, embryo, block.active,
                                            data.study.clocks[embryo][0], [pre])[pre]
        own = block.raw[rep][pre]
        rows = []
        for edge in edges:
            start_distance = nuclei.read(embryo, (pre,), edge, 1)
            end_distance = nuclei.read(embryo, end_frames, edge, 5)
            start_ref = nuclei.template(embryo, pre, edge, 1, excluded)
            end_ref = nuclei.template(embryo, post, edge, 5, excluded)
            start_contact = fair.threshold(own.areas).get(edge, 0.)
            anchor_contact = fair.threshold(anchor.areas).get(edge, 0.)
            rows.append(dict(a=edge[0], b=edge[1], x=start_contact - anchor_contact,
                             z=start_distance - start_ref, y=end_distance - end_ref,
                             start_contact=start_contact, anchor_contact=anchor_contact,
                             start_nuclear=start_distance, start_nuclear_template=start_ref,
                             end_nuclear=end_distance, end_nuclear_template=end_ref))
        return rows

    windows, fits, evidence = [], [], []
    for rep in previous.PRIMARY:
        for held in data.observations:
            train = [r for other, block in data.observations.items() if other != held
                     for w in block.windows if w.index in common[other]
                     for r in rows_for(other, rep, w, {held})]
            train = pd.DataFrame(train)
            for control in (False, True):
                model = "controlled" if control else "uncontrolled"
                fitted = train.dropna(subset=["x", "y", *(["z"] if control else [])])
                coef = nuclear_fit(fitted, control)
                fits.append(dict(embryo=held, representation=rep, model=model, n_training=len(fitted),
                                 intercept=coef[0], beta_contact=coef[1],
                                 beta_start_nuclear=coef[2] if control else 0.))
                for w in data.observations[held].windows:
                    if w.index not in common[held]:
                        continue
                    key = dict(embryo=held, representation=rep, model=model, window=w.index,
                               pre=w.pre, post=w.post,
                               end_frames=fair.frame_text(carrier_frames[held, w.index, rep]))
                    rows = [r for r in rows_for(held, rep, w, set()) if np.isfinite(r["y"])
                            and (not control or np.isfinite(r["z"]))]
                    arm_values = []
                    for donor, frame in [(held, w.pre), *donors.get((held, w.index, rep), [])]:
                        read = fair.threshold(data.observations[donor].raw[rep][frame].areas)
                        errors = []
                        for r in rows:
                            source_area = read.get((r["a"], r["b"]), 0.)
                            pred = coef[0] + coef[1] * (source_area - r["anchor_contact"])
                            if control:
                                pred += coef[2] * r["z"]
                            error = abs(pred - r["y"])
                            errors.append(error)
                            evidence.append(key | r | dict(donor=donor, donor_frame=frame,
                                source_area=source_area, prediction=pred, absolute_error=error))
                        arm_values.append(float(np.mean(errors)) if errors else np.nan)
                    null = float(np.mean(arm_values[1:])) if len(arm_values) > 1 else np.nan
                    windows.append(key | dict(n_edges=len(rows), n_donors=len(arm_values) - 1,
                                               own=arm_values[0], mismatch=null, value=arm_values[0] - null))
    return windows, fits, evidence


def variable_edges(edges, training):
    means = training.mean(axis=0)
    cv = np.divide(training.std(axis=0, ddof=1), means, out=np.zeros(len(edges)), where=means > 0)
    indices = sorted(range(len(edges)), key=lambda i: (-cv[i], edges[i]))
    return {edges[i] for i in indices[:ceil(.2 * len(edges))]}


def jaccard(left, right, edges, binary=False):
    a, b = vector(left, edges), vector(right, edges)
    if binary:
        a, b = (a > 0).astype(float), (b > 0).astype(float)
    union = np.maximum(a, b).sum()
    return float(np.abs(a - b).sum() / union) if union > 0 else np.nan


def normalized(read):
    total = sum(read.areas.values())
    return replace(read, areas={p: a / total for p, a in read.areas.items()}) if total else read


def observe_with_quality(repo, source, symbols, embryo, clock):
    obs = fair.observe(repo, source, symbols, embryo, clock)
    raw = previous.hold_start(obs.files[clock[0]])
    foreground = raw > 0
    bounds = ndimage.find_objects(foreground, max_label=1)[0]
    extents = np.asarray([axis.stop - axis.start for axis in bounds])
    return obs, dict(embryo=embryo, frame=clock[0],
                     foreground_um3=int(np.count_nonzero(foreground)) * arms.GRID**3,
                     flattening=float(extents.min() / extents.max()))


def static_fold(data, embryo):
    study = data.study
    fitted, old_shares = fit_fold(study, embryo)
    filled = data.training["d050"]
    cohort = set(EMBRYOS) - {embryo}
    if set(fitted.train_embryos) != cohort:
        raise ValueError("invalid fit cohort")
    shares = shape_feedback.share_table(filled.volumes.loc[filled.volumes.embryo.isin(cohort)],
                                       filled.events.loc[filled.events.embryo.isin(cohort)], embryo)
    return fitted, {"original": old_shares, "d050": shares}


def static_reads(data, embryo, window, fitted, shares, rep, sources):
    study = data.study
    block = data.observations[embryo]
    events = previous.lineage_events(study, embryo)
    codes = {name: code for code, name in study.symbols.items()}
    schedule = arms.start_schedule(embryo, window, block.active, events, None)
    for source, frame in sources:
        other = data.observations[source]
        grid = previous.hold_start(other.files[frame])
        if previous.DISTANCES[rep]:
            grid = fill_labels(grid, study.symbols, tissue_domain(grid), previous.DISTANCES[rep])
        read = previous.hold_read(grid, schedule, fitted, shares[rep], study.transforms[source], codes, study.symbols)
        yield source, frame, read


def segmentation_sensitivity(data, embryo, common, donor_inputs):
    rows, evidence = [], []
    fitted, shares = static_fold(data, embryo)
    block = data.observations[embryo]
    for w in block.windows:
        if w.index not in common:
            continue
        roots = common[w.index]
        groups = metrics.root_groups(roots, block.active[w.post], block.divisions, w.post)
        edges = sorted(combinations(sorted(roots), 2))
        for rep in previous.PRIMARY:
            key = dict(embryo=embryo, window=w.index, pre=w.pre, post=w.post, representation=rep)
            observed = area_read(data.endpoint(embryo, rep, w.post), groups, roots)
            frames = denoise.endpoint_frames(block.active, w.post, 5)
            raw = block.raw[rep]
            raw_end_frames = {t: normalized(raw[t]) for t in frames if t in raw}
            norm_read, _ = denoise.median_read(raw_end_frames, frames, block.active[w.post],
                                              geometry=False, width=5)
            observed_normalized = {p: a for p, a in previous.mapping(norm_read, groups, roots, 0.).items()
                                   if p in observed}
            graphs = [vector(graph, edges) for _, graph, _, _
                      in data.donor_graphs(embryo, rep, w.post, groups) if graph is not None]
            variants = {"area": edges, "normalized": edges, "binary": edges}
            if len(graphs) >= 2:
                variable = variable_edges(edges, np.stack(graphs))
                variants.update(variable=sorted(variable), backbone=[p for p in edges if p not in variable])
            scores = {variant: [] for variant in variants}
            sources = [(embryo, w.pre), *donor_inputs.get((embryo, w.index, rep), [])]
            for donor, frame, read in static_reads(data, embryo, w, fitted, shares, rep, sources):
                if not roots <= metrics.covered_roots(groups, read.present):
                    raise ValueError(f"fair-check static support changed for {key}/{donor}")
                graph = area_read(read, groups, roots)
                norm_graph = {p: a for p, a in previous.mapping(normalized(read), groups, roots, 0.).items()
                              if p in graph}
                for variant, subset in variants.items():
                    score = (jaccard(norm_graph, observed_normalized, subset) if variant == "normalized"
                             else jaccard(graph, observed, subset, binary=variant == "binary"))
                    scores[variant].append(score)
                    evidence.append(key | dict(donor=donor, donor_frame=frame, variant=variant,
                                                n_edges=len(subset), score=score))
            for variant, values in scores.items():
                null = float(np.mean(values[1:])) if len(values) > 1 else np.nan
                rows.append(key | dict(variant=variant, n_edges=len(variants[variant]),
                                       n_training_graphs=len(graphs), n_donors=len(values) - 1,
                                       own=values[0], mismatch=null, value=values[0] - null))
    return rows, evidence


def describe_quality(area_rows, quality):
    delta = (area_rows.loc[area_rows.variant.eq("area")]
             .groupby(["representation", "embryo"]).value.median().mul(-1).rename("advantage").reset_index())
    merged = delta.merge(quality, on="embryo", validate="many_to_one")
    summary = []
    for rep, group in merged.groupby("representation"):
        for measure in ("p95_um", "foreground_um3", "flattening"):
            subset = group.dropna(subset=["advantage", measure])
            value = spearmanr(subset.advantage, subset[measure]).statistic
            summary.append(dict(representation=rep, measure=measure, n_embryos=len(subset), rho=value))
    return merged, summary


def late_perturbations(raw, active, center, groups, roots):
    """Use the fair-check reference's physical edge cutoff before root aggregation."""
    edges = list(combinations(sorted(roots), 2))
    observed = raw[center]
    standard = previous.mapping(observed, groups, roots)
    for shift, tag in ((-1, "shift_minus"), (1, "shift_plus")):
        frame = center + shift
        if (frame in raw and active[frame] == active[center]
                and roots <= metrics.covered_roots(groups, raw[frame].present)):
            changed = previous.mapping(raw[frame], groups, roots)
            yield dict(perturbation=tag, perturbed_frame=frame, value=jaccard(standard, changed, edges))
    for threshold in (1, 4):
        changed = previous.mapping(observed, groups, roots, threshold)
        yield dict(perturbation=f"threshold_{threshold}", perturbed_frame=center,
                   value=jaccard(standard, changed, edges))


def late_stage(data, embryo, selected):
    scores, evidence, measures, coverage = [], [], [], []
    if not selected:
        return scores, evidence, measures, coverage
    block = data.observations[embryo]
    fitted, shares = static_fold(data, embryo)
    for w in block.windows:
        if w.index not in selected:
            continue
        names, end_names = block.active[w.pre], block.active[w.post]
        groups = metrics.root_groups(names, end_names, block.divisions, w.post)
        start_groups = {name: {name} for name in names}
        changes = [b for a, b in pairwise(range(w.pre, w.post + 1)) if block.active[a] != block.active[b]]
        for rep in previous.PRIMARY:
            key = dict(embryo=embryo, window=w.index, pre=w.pre, post=w.post, representation=rep)
            raw = block.raw[rep]
            planned = denoise.endpoint_frames(block.active, w.post, 5)
            record = key | dict(roster_change_frames=fair.frame_text(changes),
                planned_end_frames=fair.frame_text(planned),
                available_end_frames=fair.frame_text(t for t in planned if t in raw),
                missing_start_labels=";".join(sorted(names - raw[w.pre].present)) if w.pre in raw else "",
                missing_end_labels=";".join(sorted(end_names - raw[w.post].present)) if w.post in raw else "")
            coverage.append(record)
            if w.pre not in raw or w.post not in raw:
                record.update(status="missing_start_or_end", n_roots=0, n_donors=0)
                continue
            start, end = raw[w.pre], raw[w.post]
            anchor, end_ref = data.frequency(embryo, rep, w.pre), data.frequency(embryo, rep, w.post)
            sources = [(embryo, w.pre)]
            for donor, other in data.observations.items():
                if donor == embryo:
                    continue
                frame, status = previous.same_stage_start(
                    names, w.pre - data.study.clocks[embryo][0], data.study.clocks[donor][0],
                    other.active, [other.raw[rep]])
                if status == "ok":
                    sources.append((donor, frame))
                else:
                    evidence.append(key | dict(donor=donor, status=status))
            matches = list(static_reads(data, embryo, w, fitted, shares, rep, sources))
            roots = (names & start.present & anchor.present
                     & metrics.covered_roots(groups, end.present)
                     & metrics.covered_roots(groups, end_ref.present)
                     & metrics.covered_roots(groups, matches[0][2].present))
            eligible = []
            for donor, frame, read in matches[1:]:
                donor_roots = metrics.covered_roots(groups, read.present)
                if len(roots & donor_roots) >= 2:
                    eligible.append((donor, frame, read, donor_roots))
                else:
                    evidence.append(key | dict(donor=donor, donor_frame=frame, status="insufficient_roots"))
            roots_before_donors = roots.copy()
            roots.intersection_update(*(item[3] for item in eligible))
            record.update(status="ok" if len(roots) >= 2 else "insufficient_roots",
                          n_roots=len(roots), n_donors=len(eligible),
                          roots=";".join(sorted(roots)),
                          roots_before_donors=";".join(sorted(roots_before_donors)))
            if len(roots) < 2:
                continue
            edges = list(combinations(sorted(roots), 2))
            observed = area_read(end, groups, roots)
            fit = area_read(end_ref, groups, roots)
            own = area_read(start, start_groups, roots)
            base = area_read(anchor, start_groups, roots)
            static = area_read(matches[0][2], groups, roots)
            cond = previous.add_individual_offset(fit, own, base, .5)
            arms_by_name = {"hold": static, "conditional_05": cond, "template": fit}
            values = {arm: jaccard(g, observed, edges) for arm, g in arms_by_name.items()}
            errors = []
            for donor, frame, read, _ in eligible:
                error = jaccard(area_read(read, groups, roots), observed, edges)
                errors.append(error)
                evidence.append(key | dict(donor=donor, donor_frame=frame, status="ok",
                                            n_edges=len(edges), error=error))
            values["mismatch"] = float(np.mean(errors)) if errors else np.nan
            for left, right in (("hold", "mismatch"), ("conditional_05", "template")):
                scores.append(key | dict(comparison=f"{left}-{right}", n_edges=len(edges),
                                         left=values[left], right=values[right],
                                         value=values[left] - values[right]))
            measures.extend(key | row for row in late_perturbations(raw, block.active, w.post, groups, roots))
    return scores, evidence, measures, coverage
