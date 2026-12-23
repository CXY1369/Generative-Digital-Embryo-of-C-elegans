"""Summarize observed contact evidence without rereading segmentation volumes."""

from itertools import product
from time import perf_counter
import json

import numpy as np
import pandas as pd

from embryo4d.mainline import contact_reliability as rel
from embryo4d.mainline.contact_study import (
    EMBRYOS, GAPS, REFERENCE, RESOLUTIONS, SHIFTS, THRESHOLDS, area_tag, path_counts, shift_tag,
)

EVENT_KEYS = ["embryo", "mother", "daughter1", "daughter2", "anchor"]
REFERENCE_TAG = area_tag(REFERENCE[1], REFERENCE[2])


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def calls(pre, post, threshold):
    change = (post >= threshold).astype(float) - (pre >= threshold)
    change[~(np.isfinite(pre) & np.isfinite(post))] = np.nan
    return change


def sensitivity_rows(reference, altered, eligible):
    observed = reference[eligible].tolist()
    perturbed = [value if np.isfinite(value) else None for value in altered[eligible]]
    counts = rel.sensitivity_counts(observed, perturbed)
    results = []
    for direction, label in ((1, "gain"), (-1, "loss")):
        old = reference == direction
        kept, reversed_count, disappeared, missing = (
            counts[direction][key] for key in ("retained", "reversed", "disappeared", "missing")
        )
        coverage = kept + reversed_count + disappeared
        results.append(dict(direction=label, reference_changes=int(old.sum()),
                            eligible_changes=coverage + missing, covered_changes=coverage,
                            unavailable_event=int((old & ~eligible).sum()),
                            unavailable_pair=missing, retained=kept,
                            reversed=reversed_count, disappeared=disappeared,
                            retained_rate=ratio(kept, coverage), reversed_rate=ratio(reversed_count, coverage),
                            disappeared_rate=ratio(disappeared, coverage),
                            unstable_rate=ratio(reversed_count + disappeared, coverage)))
    return results


def supported_changes(reference, alternatives, stat):
    is_change = reference != 0
    same_path = is_change & (reference == stat)
    for altered in alternatives:
        same_path &= reference == altered
    return same_path


def _read(output, name):
    tables = []
    for embryo in EMBRYOS:
        try:
            tables.append(pd.read_csv(output / "evidence" / f"{embryo}_{name}.csv.gz"))
        except pd.errors.EmptyDataError:
            continue
    if not tables:
        raise ValueError(f"no rows available for {name}")
    return pd.concat(tables, ignore_index=True)


def _pair_inputs(candidates, tag):
    return candidates[f"pre_{tag}"].to_numpy(float), candidates[f"post_{tag}"].to_numpy(float)


def _matching_events(candidates, events):
    return pd.MultiIndex.from_frame(candidates[EVENT_KEYS]).isin(pd.MultiIndex.from_frame(events[EVENT_KEYS]))


def pair_summaries(candidates, shifts, window, cohort):
    pre, post = _pair_inputs(candidates, REFERENCE_TAG)
    pre_stat, post_stat = _pair_inputs(candidates, "stat")
    ref = calls(pre, post, REFERENCE[0])
    stat = calls(pre_stat, post_stat, REFERENCE[0])
    covered = np.isfinite(stat)
    available = np.ones(len(ref), dtype=bool)
    path = []
    variants = []
    for threshold in THRESHOLDS:
        values = path_counts(pre, post, pre_stat, post_stat, covered, threshold)
        for d in ("gain", "loss"):
            tp, fp, fn = (values[f"{d}_{kind}"] for kind in ("tp", "fp", "fn"))
            values[f"{d}_f1"] = ratio(2 * tp, 2 * tp + fp + fn)
        both_start = covered & (pre >= threshold) & (pre_stat >= threshold)
        both_end = covered & (post >= threshold) & (post_stat >= threshold)
        error = (np.abs(pre[both_start] - pre_stat[both_start]).sum()
                 + np.abs(post[both_end] - post_stat[both_end]).sum())
        all_error = sum(np.abs(np.where(a[covered] >= threshold, a[covered], 0)
                               - np.where(b[covered] >= threshold, b[covered], 0)).sum()
                        for a, b in ((pre, pre_stat), (post, post_stat)))
        n_both = int(both_start.sum() + both_end.sum())
        values.update(endpoint_agreement_rate=ratio(values["endpoint_agreement"], 2 * values["covered"]),
                      transition_agreement_rate=ratio(values["transition_agreement"], values["covered"]),
                      both_contact_endpoint_reads=n_both,
                      both_contact_mae_um2=ratio(error, n_both),
                      thresholded_candidate_mae_um2=ratio(all_error, 2 * values["covered"]))
        path.append(dict(window=window, embryo=cohort, threshold=threshold,
                         candidates=len(ref), **values))

    for threshold, gap, spacing in product(THRESHOLDS, GAPS, RESOLUTIONS):
        params = (threshold, gap, spacing)
        changed = [label for label, old, new in zip(("threshold", "gap", "spacing"), REFERENCE,
                                                     params, strict=True) if old != new]
        family = ("reference" if not changed else changed[0] if len(changed) == 1 else "factorial")
        tag = area_tag(gap, spacing)
        altered = calls(*_pair_inputs(candidates, tag), threshold)
        for row in sensitivity_rows(ref, altered, available):
            variants.append(dict(window=window, embryo=cohort, family=family,
                                 variant=f"t{threshold:g}_{tag}", threshold=threshold,
                                 gap_um=gap, resolution_um=spacing, eligible_events=None, **row))
    for dp, dq in SHIFTS:
        tag = shift_tag(dp, dq)
        valid = shifts[(shifts.variant == tag) & (shifts[f"status_{window}"] == "scored")]
        eligible = _matching_events(candidates, valid)
        altered = calls(*_pair_inputs(candidates, tag), REFERENCE[0])
        for row in sensitivity_rows(ref, altered, eligible):
            variants.append(dict(window=window, embryo=cohort, family="endpoint", variant=tag,
                                 threshold=REFERENCE[0], gap_um=REFERENCE[1], resolution_um=REFERENCE[2],
                                 eligible_events=len(valid), **row))
    supported = supported_changes(ref, [calls(pre, post, low) for low in (1.0, 4.0)], stat)
    detailed = candidates[EVENT_KEYS + ["cell1", "cell2"]].assign(
        pre_contact=pre >= REFERENCE[0], change=ref.astype(int), stat_change=stat, supported=supported
    )
    return detailed, variants, path


def _counts(events, detailed, bounds, window):
    out = []
    for embryo, e in events.groupby("embryo"):
        statuses = e[f"status_{window}"]
        d = detailed[detailed.embryo == embryo]
        source = bounds.loc[embryo]
        row = dict(window=window, embryo=embryo, start=int(source.start),
                   end=int(source[f"end{window}"]), end_cells=int(source[f"cells{window}"]),
                   events=int((statuses != "outside_stage").sum()),
                   scored_events=int((statuses == "scored").sum()),
                   batch=int((statuses == "batch").sum()),
                   endpoint_invalid=int((statuses == "endpoint_invalid").sum()),
                   other_division=int((statuses == "other_division").sum()),
                   candidates=len(d), possible_gains=int((~d.pre_contact).sum()),
                   possible_losses=int(d.pre_contact.sum()), scoreable=bool(len(d)))
        for direction, label in ((1, "gains"), (-1, "losses")):
            changed = d.change == direction
            row[label] = int(changed.sum())
            row[f"supported_{label}"] = int((changed & d.supported).sum())
        out.append(row)
    return out


def _event_counts(events, detail, window):
    value_columns = ["candidates", "possible_gains", "possible_losses", "gains", "losses",
                     "supported_gains", "supported_losses"]
    selected = events[events[f"status_{window}"] != "outside_stage"].copy()
    d = detail.assign(
        candidates=1, possible_gains=~detail.pre_contact, possible_losses=detail.pre_contact,
        gains=detail.change == 1, losses=detail.change == -1,
        supported_gains=(detail.change == 1) & detail.supported,
        supported_losses=(detail.change == -1) & detail.supported,
    ).groupby(EVENT_KEYS, as_index=False)[value_columns].sum()
    results = selected.merge(d, on=EVENT_KEYS, how="left")
    results[value_columns] = results[value_columns].fillna(0).astype(int)
    return results.assign(window=window)


def _bootstrap(path, seed=20261220):
    data = pd.DataFrame(path)
    rows = []
    for window in [50, 100]:
        selected = data[(data.window == window) & (data.embryo != "all") & (data.threshold == 2)]
        selected = selected[selected.covered > 0]
        rng = np.random.default_rng(seed)
        indices = rng.integers(len(selected), size=(2000, len(selected))) if len(selected) else None
        for initial in (0, 1):
            prefix = f"ref{initial}"
            counts = selected[[f"{prefix}_{x}" for x in ("tp", "fp", "fn", "tn")]].to_numpy()
            point = rel.balanced_accuracy(counts.sum(axis=0))
            samples = [] if indices is None else [
                rel.balanced_accuracy(sample) for sample in counts[indices].sum(axis=1)
            ]
            valid = [value - 0.5 for value in samples if value is not None]
            limits = np.quantile(valid, [0.025, 0.975]) if valid else (None, None)
            rows.append(dict(window=window, initial=initial, embryos=len(selected), draws=len(samples),
                             valid_draws=len(valid), seed=seed, gap=None if point is None else point - 0.5,
                             lower_95=limits[0], upper_95=limits[1]))
    return rows


def summarize(output):
    started = perf_counter()
    reservation = output / "summary_timing.json"
    if reservation.exists() or (output / "embryo_counts.csv").exists():
        raise FileExistsError("the collected evidence already has a summary")
    evidence = output / "evidence"
    for embryo in EMBRYOS:
        for table in ("events", "candidates", "shifts", "flicker", "frames", "frame_contacts"):
            if not (evidence / f"{embryo}_{table}.csv.gz").is_file():
                raise FileNotFoundError(f"missing {embryo} {table} evidence")
    bounds = pd.read_csv(output / "window_bounds.csv").set_index("embryo")
    events = _read(output, "events")
    candidates = _read(output, "candidates")
    shifts = _read(output, "shifts")
    flashes = _read(output, "flicker")
    all_events, all_counts, all_variants, all_paths, all_agreements, all_flash = [], [], [], [], [], []
    for window in (50, 100):
        flash_data = flashes[flashes.eligible_50] if window == 50 else flashes
        window_pairs = candidates[candidates.eligible_50] if window == 50 else candidates
        detail, variants, paths = pair_summaries(window_pairs, shifts, window, "all")
        all_events.append(_event_counts(events, detail, window))
        all_counts.extend(_counts(events, detail, bounds, window))
        all_variants.extend(variants)
        all_paths.extend(paths)
        for embryo in EMBRYOS:
            _, variants, paths = pair_summaries(
                window_pairs[window_pairs.embryo == embryo], shifts[shifts.embryo == embryo], window, embryo
            )
            all_variants.extend(variants)
            all_paths.extend(paths)
        for context, groups in (
            ("same_pair", [("all_events", detail)]),
            ("same_pair_same_division", detail.groupby("mother")),
        ):
            for label, group in groups:
                for row in rel.agreement_rows(
                    (label, a, b, sample, change)
                    for a, b, sample, change in group[["cell1", "cell2", "embryo", "change"]]
                    .itertuples(index=False, name=None)
                ):
                    all_agreements.append(dict(window=window, match=context, **row))
        for embryo, flash in [("all", flash_data), *flash_data.groupby("embryo")]:
            for (threshold, length), group in flash.groupby(["threshold", "length"]):
                counts = group[["eligible", "onsets", "on_then_off", "off_then_on"]].sum().to_dict()
                count = counts["on_then_off"] + counts["off_then_on"]
                all_flash.append(dict(window=window, embryo=embryo, threshold=threshold, length=length,
                                      flickers=count, eligible_rate=ratio(count, counts["eligible"]),
                                      onset_rate=ratio(count, counts["onsets"]), **counts))

    agreements = pd.DataFrame(all_agreements)
    agree_totals = []
    for (window, match), group in agreements.groupby(["window", "match"]):
        cross = group[group.covered_embryos >= 2]
        totals = cross[["same_direction", "any_change", "both_change"]].sum().to_dict()
        changed = cross[cross.any_change > 0]
        agree_totals.append(dict(window=window, match=match, names=len(group), shared=len(cross),
                                 covered_embryos=len({e for ids in cross.embryo_ids for e in ids.split(";")}),
                                 shared_with_change=len(changed),
                                 changed_coverage_embryos=len({e for ids in changed.embryo_ids
                                                               for e in ids.split(";")}),
                                 consistency=ratio(totals["same_direction"], totals["any_change"]),
                                 both_change_consistency=ratio(totals["same_direction"],
                                                               totals["both_change"]), **totals))
    result_tables = dict(
        event_counts=pd.concat(all_events, ignore_index=True), embryo_counts=pd.DataFrame(all_counts),
        sensitivity=pd.DataFrame(all_variants), path_agreement=pd.DataFrame(all_paths),
        flicker=pd.DataFrame(all_flash), embryo_agreement_pairs=agreements,
        embryo_agreement=pd.DataFrame(agree_totals), bootstrap=pd.DataFrame(_bootstrap(all_paths)),
    )
    for name, table in result_tables.items():
        with (output / f"{name}.csv").open("x", encoding="utf-8") as path:
            table.to_csv(path, index=False)
    reservation.write_text(json.dumps(dict(seconds=perf_counter() - started), indent=2) + "\n")
