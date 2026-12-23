"""Recompute Exam A v2 window scores from the exported observational evidence."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.mainline import exam_a_metrics as metrics
from embryo4d.mainline.contact_study import EMBRYOS, REFERENCE, RESOLUTIONS, SHIFTS, THRESHOLDS
from embryo4d.mainline.exam_a_collection import GAPS, save

STATES = ("survivors", "mapped")
GROUP = ["family", "mode", "metric"]


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str
    threshold: float = REFERENCE[0]
    gap: float = REFERENCE[1]
    spacing: float = REFERENCE[2]
    dp: int = 0
    dq: int = 0


def variants():
    for t, g, r in product(THRESHOLDS, GAPS, RESOLUTIONS):
        changes = [n for n, x, y in zip(("threshold", "gap", "spacing"), REFERENCE, (t, g, r)) if x != y]
        family = ("reference" if not changes else changes[0] if len(changes) == 1 else "factorial")
        tag = "reference" if not changes else f"t{t:g}_g{g:g}_r{r:g}"
        yield Variant(tag, family, t, g, r)
    for dp, dq in SHIFTS:
        yield Variant(f"shift_{dp:+}_{dq:+}", "endpoint", dp=dp, dq=dq)
    yield Variant("stat", "path")


def _read(path, name):
    return pd.read_csv(path / name)


def _names(cells):
    return set(cells.split(";")) if isinstance(cells, str) else set()


def load_evidence(path):
    schedule, plans, events, contacts, edges, mesh, stat_frames, stat_edges = (
        _read(path, name) for name in (
            "lineage.csv", "windows.csv", "divisions.csv", "contact_frames.csv", "contact_edges.csv.gz",
            "geometry.csv.gz", "stat_frames.csv", "stat_edges.csv.gz",
        )
    )
    active = {int(row.frame): _names(row.cells) for row in schedule.itertuples()}
    divisions = tuple(metrics.Division(int(r.frame), r.mother, (r.daughter1, r.daughter2))
                      for r in events.itertuples())
    geometry = {}
    for (t, spacing), group in mesh.groupby(["frame", "spacing_um"]):
        by_cell = group.set_index("cell").drop(columns=["frame", "spacing_um"])
        geometry[int(t), spacing] = by_cell.astype(object).where(by_cell.notna(), None).to_dict(
            orient="index"
        )
    snapshots = {(int(row.frame), row.spacing_um, row.gap_um): (_names(row.cells), {})
                 for row in contacts.itertuples()}
    for row in edges.itertuples():
        snapshots[row.frame, row.spacing_um, row.gap_um][1][row.cell1, row.cell2] = row.largest_um2
    stat = {int(r.frame): {} for r in stat_frames.itertuples()}
    for row in stat_edges.itertuples():
        stat[row.frame][row.cell1, row.cell2] = row.area_um2
    return plans, active, divisions, snapshots, stat, geometry


def endpoint_groups(mode, roots, active, divisions, frame):
    if mode == "mapped":
        return metrics.root_groups(roots, active, divisions, frame)
    return {cell: {cell} for cell in roots & active}


@dataclass(frozen=True)
class NetworkRead:
    areas_pre: dict
    areas_post: dict
    groups_pre: dict
    groups_post: dict
    nodes: set
    threshold: float

    def score(self, nodes):
        a, i = metrics.mapped_areas(self.areas_pre, self.groups_pre, nodes, self.threshold)
        b, j = metrics.mapped_areas(self.areas_post, self.groups_post, nodes, self.threshold)
        return metrics.network_metrics(a, b, nodes) | dict(interior_pre=i, interior_post=j)


def _network(mode, roots, active, divisions, snapshots, stat, pre, post, v):
    p = snapshots.get((pre, v.spacing, v.gap))
    q = snapshots.get((post, v.spacing, v.gap))
    if p is None or q is None:
        return None
    if v.kind == "path" and (pre not in stat or post not in stat):
        return None
    cells_pre, a = p
    cells_post, b = q
    if v.kind == "path":
        a, b = stat[pre], stat[post]
    gp = endpoint_groups(mode, roots, active[pre], divisions, pre)
    gq = endpoint_groups(mode, roots, active[post], divisions, post)
    nodes = metrics.covered_roots(gp, cells_pre) & metrics.covered_roots(gq, cells_post)
    return NetworkRead(a, b, gp, gq, nodes, v.threshold)


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def matched_metric(reference, alternative):
    common = reference.keys() & alternative.keys()
    before = _mean([reference[cell][0] for cell in common])
    after = _mean([alternative[cell][0] for cell in common])
    return dict(reference_units=len(reference), observed_units=len(alternative), matched_units=len(common),
                value=_mean([x for x, _ in alternative.values()]),
                signed=_mean([x for _, x in alternative.values()]),
                reference_matched=before, perturbed_matched=after,
                absolute_difference=abs(before-after) if common else None,
                unitwise_absolute_difference=_mean(
                    [abs(reference[cell][1]-alternative[cell][1]) for cell in common]
                ))


def _read_divisions(embryo, divisions, geometry, start, finish):
    desired = [Variant("reference", "reference"), Variant("coarse", "spacing", spacing=0.5)]
    desired += [v for v in variants() if v.kind == "endpoint"]
    values = defaultdict(dict)
    rows = []
    presence = {frame: set(cells) for (frame, spacing), cells in geometry.items() if spacing == 0.25}
    for event in divisions:
        ref_pre, ref_post, ref_status = metrics.observed_division_endpoints(
            event, presence, start, finish
        )
        for v in desired:
            pre = ref_pre + v.dp if ref_pre is not None else None
            post = ref_post + v.dq if ref_post is not None else None
            old = geometry.get((pre, v.spacing), {})
            new = geometry.get((post, v.spacing), {})
            mom = old.get(event.mother, {}).get("volume")
            a, b = (new.get(child, {}).get("volume") for child in event.daughters)
            if ref_status != "scored":
                status = ref_status
            elif pre < start or post > finish:
                status = "outside_stage"
            elif pre >= post:
                status = "endpoint_order"
            elif max(abs(pre-event.frame), abs(post-event.frame)) > 2:
                status = "outside_birth_tolerance"
            elif mom is None or a is None or b is None:
                status = "missing_region"
            elif event.mother in new or any(child in old for child in event.daughters):
                status = "overlapping_labels"
            else:
                status = "scored"
            f1, f2, ratio = metrics.division_changes(mom, a, b) if status == "scored" else (None, None, None)
            rows.append(dict(embryo=embryo, frame=event.frame, mother=event.mother,
                             daughter1=event.daughters[0], daughter2=event.daughters[1],
                             pre=pre, post=post, variant=v.name, status=status, spacing_um=v.spacing,
                             reference_pre=ref_pre, reference_post=ref_post,
                             reference_status=ref_status,
                             mother_volume=mom, daughter1_volume=a, daughter2_volume=b,
                             daughter1_share=f1, daughter2_share=f2, volume_ratio=ratio))
            values[v.name][event] = (status, f1, f2, ratio)
    return values, rows


def _division_units(events, reads):
    units = {name: {} for name in metrics.DIVISION_METRICS}
    for event in events:
        status, f1, f2, ratio = reads[event]
        if status != "scored":
            continue
        for name, share in zip(event.daughters, (f1, f2), strict=True):
            units["daughter_share"][f"{event.mother}/{name}"] = (abs(share-0.5), share-0.5)
        units["division_volume_ratio"][event.mother] = (abs(ratio-1), ratio-1)
    return units


def _window_base(embryo, plan):
    return dict(embryo=embryo, family=plan.family, window=plan.index, pre=plan.pre,
                post=plan.post, pre_cells=plan.pre_cells, post_cells=plan.post_cells,
                n_divisions=plan.n_divisions, minutes=plan.minutes)


def _read_shape(geometry, spacing, pre, post, roots, eligible):
    if eligible:
        a, b = geometry.get((pre, spacing), {}), geometry.get((post, spacing), {})
        return metrics.shape_changes(a, b, roots)
    return {name: {} for name in metrics.SHAPE_METRICS}


def score_embryo(path, bounds):
    embryo = path.name
    plans, active, divisions, snapshots, stat, geometry = load_evidence(path)
    start, finish = int(bounds.start), int(bounds.finish)
    v_reads, division_rows = _read_divisions(embryo, divisions, geometry, start, finish)
    network_rows, metric_rows, unit_rows = [], [], []
    choices = tuple(variants())
    ref_variant = next(v for v in choices if v.kind == "reference")
    for w in plans.itertuples(index=False):
        window = metrics.Window(w.family, w.index, w.pre, w.post)
        base = _window_base(embryo, w)
        survivors = active[w.pre] & active[w.post]
        divs = [d for d in divisions if w.pre < d.frame <= w.post]
        start_roots = {"survivors": survivors, "mapped": active[w.pre]}
        baseline_network = {mode: _network(mode, roots, active, divisions, snapshots,
                                          stat, w.pre, w.post, ref_variant)
                            for mode, roots in start_roots.items()}
        baseline_shape = _read_shape(geometry, 0.25, w.pre, w.post, survivors, True)
        baseline_divisions = _division_units(divs, v_reads["reference"])
        for v in choices:
            pre, post = w.pre + v.dp, w.post + v.dq
            status = metrics.window_shift_status(window, pre, post, start, finish, divisions)
            eligible = status == "scored"
            info = base | dict(variant=v.name, kind=v.kind, threshold_um2=v.threshold,
                               gap_um=v.gap, spacing_um=v.spacing, variant_pre=pre,
                               variant_post=post, eligible=eligible, status=status)
            for mode, roots in start_roots.items():
                ref = baseline_network[mode]
                variant = (_network(mode, roots, active, divisions, snapshots, stat, pre, post, v)
                           if eligible else None)
                nodes = variant.nodes if variant else set()
                common = nodes & ref.nodes if ref else set()
                supported = variant.score(nodes) if variant else metrics.network_metrics({}, {}, nodes)
                a = ref.score(common) if ref else {}
                b = variant.score(common) if variant else {}
                note = info | dict(mode=mode, reference_units=len(ref.nodes) if ref else 0,
                                   observed_units=len(nodes), matched_units=len(common),
                                   expected_units=len(roots), observed_names=";".join(sorted(nodes)),
                                   common_names=";".join(sorted(common)))
                network_rows.append(note | supported)
                for feature in metrics.NETWORK_METRICS:
                    x, y = a.get(feature), b.get(feature)
                    metric_rows.append(note | dict(metric=feature, value=supported[feature],
                        reference_matched=x, perturbed_matched=y,
                        absolute_difference=abs(x-y) if x is not None and y is not None else None))
            if v.kind not in ("reference", "spacing", "endpoint"):
                continue
            shape = _read_shape(geometry, v.spacing, pre, post, survivors, eligible)
            div_tag = "coarse" if v.kind == "spacing" else v.name
            split = _division_units(divs, v_reads[div_tag])
            for feature, values in (shape | split).items():
                on_divisions = feature in metrics.DIVISION_METRICS
                nominal = (baseline_divisions if on_divisions else baseline_shape)[feature]
                if on_divisions:
                    # The mother/daughter read moves around each birth, with membership
                    # defined by the nominal window. There is no eligible read in quiet windows.
                    valid = [v_reads[div_tag][event][0] for event in divs]
                    note = info | dict(eligible=any(s in {"scored", "missing_region", "overlapping_labels"}
                                                    for s in valid),
                                       status=";".join(sorted(set(valid))) if valid else "no_divisions")
                    expected = len(divs) * (2 if feature == "daughter_share" else 1)
                else:
                    note = info
                    expected = (int(feature.removesuffix("_depth") in survivors)
                                if feature.endswith("_depth") else len(survivors))
                metric_rows.append(note | dict(mode="shape", metric=feature, expected_units=expected)
                                   | matched_metric(nominal, values))
                zero = 1 if feature in {"volume_ratio", "division_volume_ratio"} else (
                    0.5 if feature == "daughter_share" else 0
                )
                for cell, (absolute, signed) in values.items():
                    unit_rows.append(dict(embryo=embryo, family=w.family, window=w.index, variant=v.name,
                                          metric=feature, cell=cell, signal=absolute,
                                          signed_change=signed, readout=signed+zero))
    return network_rows, metric_rows, unit_rows, division_rows


def perturbation_statistics(rows):
    """Take within-embryo medians before the across-embryo summary."""
    eligible = rows[rows.eligible & rows.reference_units.gt(0)]
    paired = eligible[eligible.absolute_difference.notna()]
    embryo = paired.groupby("embryo").agg(
        paired_windows=("absolute_difference", "size"), difference=("absolute_difference", "median"),
        signal=("reference_matched", "median"), matched_units=("matched_units", "sum"),
        reference_units=("reference_units", "sum"),
    )
    embryo["relative_difference"] = embryo.difference / embryo.signal.where(embryo.signal.gt(0))
    embryo["unit_coverage"] = embryo.matched_units / embryo.reference_units
    return embryo, dict(eligible_windows=len(eligible), paired_windows=len(paired),
                        eligible_embryos=eligible.embryo.nunique(), paired_embryos=len(embryo),
                        zero_signal_embryos=int(embryo.signal.eq(0).sum()),
                        rate_embryos=int(embryo.relative_difference.notna().sum()),
                        relative_difference=embryo.relative_difference.median(),
                        median_difference=embryo.difference.median(),
                        median_signal=embryo.signal.median(), unit_coverage=embryo.unit_coverage.median())


def _finite_correlation(x, y, *, rank=False):
    if len(x) < 2 or x.nunique() < 2 or y.nunique() < 2:
        return None
    a, b = (x.rank(), y.rank()) if rank else (x, y)
    return float(a.corr(b))


def _signal(reference):
    signals, stages, cvs = [], [], []
    for key, rows in reference.groupby(GROUP):
        tags = dict(zip(GROUP, key, strict=True))
        finite = rows[rows.value.notna()]
        embryos = finite.groupby("embryo").agg(
            signal=("value", "median"), scored_windows=("value", "size"),
            signed=("signed", "median"),
        )
        for embryo, row in embryos.iterrows():
            signals.append(tags | dict(embryo=embryo) | row.to_dict())
        stages.append(tags | dict(planned_windows=len(rows), scored_windows=len(finite),
                                  scored_embryos=len(embryos), positive_embryos=int(embryos.signal.gt(0).sum()),
                                  signal=embryos.signal.median(), signed=embryos.signed.median(),
                                  p25_signal=embryos.signal.quantile(0.25),
                                  p75_signal=embryos.signal.quantile(0.75)))
        for index, window in rows.groupby("window"):
            ok = window[window.value.notna()]
            mean = ok.value.mean()
            cv = ok.value.std(ddof=1) / mean if len(ok) >= 5 and mean > 0 else None
            cvs.append(tags | dict(window=index, embryos=len(ok), mean=mean, cv=cv,
                                   median_pre_cells=ok.pre_cells.median(),
                                   median_post_cells=ok.post_cells.median(),
                                   min_pre_cells=ok.pre_cells.min(), max_pre_cells=ok.pre_cells.max(),
                                   min_post_cells=ok.post_cells.min(), max_post_cells=ok.post_cells.max()))
    return pd.DataFrame(stages), signals, pd.DataFrame(cvs)


def _stability(all_rows):
    details, by_embryo, by_class = [], [], []
    columns = [*GROUP, "kind", "variant"]
    perturbed = all_rows[all_rows.kind.isin(["threshold", "gap", "spacing", "endpoint", "factorial"])]
    for key, ros in perturbed.groupby(columns):
        tags = dict(zip(columns, key, strict=True))
        per_embryo, pooled = perturbation_statistics(ros)
        details.append(tags | pooled | dict(planned_windows=len(ros)))
        for embryo, row in per_embryo.iterrows():
            by_embryo.append(tags | dict(embryo=embryo) | row.to_dict())
    detail, embryo = pd.DataFrame(details), pd.DataFrame(by_embryo)
    for key, selection in detail.groupby([*GROUP, "kind"]):
        tags = dict(zip([*GROUP, "kind"], key, strict=True))
        matched = embryo
        for name, value in tags.items():
            matched = matched[matched[name] == value]
        covered = matched[matched.relative_difference.notna()]
        rates = selection[selection.relative_difference.notna()]
        worst = rates.loc[rates.relative_difference.idxmax()] if len(rates) else None
        by_class.append(tags | dict(variants=len(selection), usable_variants=len(rates),
                                    rate_embryos=covered.embryo.nunique(),
                                    max_relative_difference=None if worst is None else worst.relative_difference,
                                    worst_variant=None if worst is None else worst.variant,
                                    worst_variant_embryos=0 if worst is None else int(worst.rate_embryos)))
    return detail, embryo, pd.DataFrame(by_class)


def _path_summary(metric_rows):
    summaries, sources = [], []
    for key, rows in metric_rows[metric_rows.kind.eq("path")].groupby(GROUP):
        tags = dict(zip(GROUP, key, strict=True))
        good = rows.dropna(subset=["reference_matched", "perturbed_matched"]).copy()
        good["delta"] = good.perturbed_matched - good.reference_matched
        good["abs_delta"] = good.delta.abs()
        embryos = good.groupby("embryo").agg(
            native=("reference_matched", "median"), stat=("perturbed_matched", "median"),
            signed_difference=("delta", "median"), absolute_difference=("abs_delta", "median"),
            matched_windows=("delta", "size"),
        )
        for embryo, row in embryos.iterrows():
            sources.append(tags | dict(embryo=embryo) | row.to_dict())
        summaries.append(tags | dict(
            matched_embryos=len(embryos), matched_windows=len(good),
            spearman=_finite_correlation(embryos.native, embryos.stat, rank=True),
            pearson=_finite_correlation(embryos.native, embryos.stat),
            window_spearman=_finite_correlation(good.reference_matched, good.perturbed_matched, rank=True),
            signed_difference=embryos.signed_difference.median(),
            absolute_difference=embryos.absolute_difference.median(),
            native_signal=embryos.native.median(), stat_signal=embryos.stat.median(),
        ))
    return pd.DataFrame(summaries), sources


def _binary_summary(network):
    rows = []
    for (family, mode), selected in network[network.kind.eq("reference")].groupby(["family", "mode"]):
        selected = selected.copy()
        den = selected.possible_gains + selected.possible_losses
        selected["binary_rate"] = (selected.gains + selected.losses) / den.where(den.gt(0))
        for feature in metrics.NETWORK_METRICS:
            paired = selected.dropna(subset=["binary_rate", feature])
            rows.append(dict(
                family=family, mode=mode, metric=feature, gains=int(selected.gains.sum()),
                possible_gains=int(selected.possible_gains.sum()), losses=int(selected.losses.sum()),
                possible_losses=int(selected.possible_losses.sum()), paired_windows=len(paired),
                spearman_with_binary=_finite_correlation(paired.binary_rate, paired[feature], rank=True),
                window_median_binary_area_fraction=paired.binary_area_fraction.median(),
                total_binary_area_fraction=(paired.switch_area.sum()/paired.absolute_area.sum()
                                            if paired.absolute_area.sum() > 0 else None),
            ))
    return rows


def _gates(signals, classes, paths, cvs):
    checks = []
    for row in signals.itertuples():
        selector = dict(family=row.family, mode=row.mode, metric=row.metric)
        types = ["spacing", "endpoint"] if row.mode == "shape" else ["threshold", "gap", "spacing", "endpoint"]
        covers = classes
        for name, value in selector.items():
            covers = covers[covers[name].eq(value)]
        covers = covers.set_index("kind").reindex(types)
        adequate = bool(covers.rate_embryos.ge(10).all())
        worst = covers.max_relative_difference.max()
        stable = adequate and bool(covers.max_relative_difference.le(.20).all())
        path = paths
        cv = cvs
        for name, value in selector.items():
            path = path[path[name].eq(value)]
            cv = cv[cv[name].eq(value)]
        if len(path):
            pair = path.iloc[0]
            repeat = pair.matched_embryos >= 10 and pd.notna(pair.spearman) and pair.spearman >= 0.8
            rho, npaths = pair.spearman, pair.matched_embryos
        else:
            repeat, rho, npaths = None, None, None
        signal_pass = row.scored_embryos >= 10 and row.signal > 0
        checks.append(selector | dict(
            scored_embryos=row.scored_embryos, scored_windows=row.scored_windows, signal=row.signal,
            signal_pass=signal_pass, min_perturbation_embryos=covers.rate_embryos.min(),
            perturbation_coverage_pass=adequate, max_relative_difference=worst,
            stability_pass=stable, path_embryos=npaths, path_spearman=rho, path_pass=repeat,
            cv_slots=int(cv.cv.notna().sum()), cv_median=cv.cv.median(),
            passes=signal_pass and stable and (repeat is None or repeat),
        ))
    return checks


def summarize(output):
    if (output / "summary_timing.json").exists() or (output / "network_windows.csv.gz").exists():
        raise FileExistsError("this evidence already has a summary")
    started = perf_counter()
    bounds = pd.read_csv(output / "stage_bounds.csv").set_index("embryo")
    net, observations, units, births = [], [], [], []
    for embryo in EMBRYOS:
        n, o, u, b = score_embryo(output / "evidence" / embryo, bounds.loc[embryo])
        net.extend(n)
        observations.extend(o)
        units.extend(u)
        births.extend(b)
    network = pd.DataFrame(net)
    readings = pd.DataFrame(observations)
    signals, embryos, cvs = _signal(readings[readings.kind.eq("reference")])
    sensitivity, changes, classes = _stability(readings)
    paths, path_embryos = _path_summary(readings)
    gates = _gates(signals, classes, paths, cvs)
    outputs = {
        "network_windows.csv.gz": network,
        "window_metrics.csv.gz": readings,
        "shape_units.csv.gz": units,
        "division_reads.csv.gz": births,
        "signals.csv": signals,
        "embryo_signals.csv": embryos,
        "sensitivity_by_variant.csv": sensitivity,
        "sensitivity_by_embryo.csv": changes,
        "sensitivity_by_class.csv": classes,
        "path_agreement.csv": paths,
        "path_by_embryo.csv": path_embryos,
        "interembryo_cv.csv": cvs,
        "binary_relationship.csv": _binary_summary(network),
        "development_gates.csv": gates,
    }
    for name, rows in outputs.items():
        save(output, name, rows)
    with (output / "summary_timing.json").open("x") as fp:
        json.dump(dict(seconds=perf_counter() - started), fp, indent=2)
        fp.write("\n")
