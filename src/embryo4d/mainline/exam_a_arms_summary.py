"""Embryo-cluster statistics for the Exam A endpoint trial."""

from itertools import combinations
from math import ceil

import numpy as np
import pandas as pd
from scipy import stats

from .exam_a_arms import ARMS, MEASURES

DRAWS = 2000
SEED = 20261220
REFERENCE = {
    "jaccard": ("shift_minus", "shift_plus", "threshold_1", "threshold_4"),
    "neighbor_tv": ("shift_minus", "shift_plus", "threshold_1", "threshold_4"),
}
DEPTHS = ("Ea_depth", "Ep_depth")


def cluster_summary(rows):
    by_embryo = rows.groupby("embryo", sort=True).value.median().dropna().to_numpy()
    n = len(by_embryo)
    result = dict(n_windows=int(rows.value.notna().sum()), n_embryos=n,
                  n_positive=int((by_embryo > 0).sum()), n_negative=int((by_embryo < 0).sum()),
                  n_zero=int((by_embryo == 0).sum()))
    if n:
        samples = np.random.default_rng(SEED).choice(by_embryo, (DRAWS, n))
        low, high = np.quantile(np.median(samples, axis=1), [.025, .975])
        return result | dict(median=float(np.median(by_embryo)), ci_low=low, ci_high=high)
    return result | dict(median=np.nan, ci_low=np.nan, ci_high=np.nan)


def pair_windows(rows, a, b):
    keys = ["embryo", "window"]
    left = rows.loc[rows.series.eq(a), [*keys, "value"]]
    right = rows.loc[rows.series.eq(b), [*keys, "value"]]
    paired = left.merge(right, on=keys, suffixes=("_a", "_b"), validate="one_to_one").dropna()
    return paired.assign(value=paired.value_a - paired.value_b)


def distinguished(median, *, n_positive, n_negative, cohort, reference_n, scale):
    minimum = ceil(.70 * cohort)
    following = n_positive if median > 0 else n_negative
    return bool(abs(median) > 2 * scale and following >= minimum and reference_n >= minimum)


def applicable(arm, metric):
    return arm != "frequency" or metric in REFERENCE


def summarize_scores(scores, r1_cohort):
    summaries, pairs, ref_details, paired_windows = [], [], [], []
    for metric in MEASURES:
        primary = scores[scores.metric.eq(metric) & scores.kind.eq("endpoint")]
        ref = scores[scores.metric.eq(metric) & scores.kind.eq("reference")]
        references = REFERENCE.get(metric, ("shift_minus", "shift_plus"))
        for arm in ARMS:
            summaries.append(dict(metric=metric, series=arm, kind="endpoint",
                                  applicable=applicable(arm, metric),
                                  **cluster_summary(primary[primary.series.eq(arm)])))
        for series in references:
            summaries.append(dict(metric=metric, series=series, kind="reference", applicable=True,
                                  **cluster_summary(ref[ref.series.eq(series)])))
        for series, group in scores[scores.metric.eq(metric) & scores.kind.isin(
                ("change", "signed_change", "signed_error"))].groupby(["series", "kind"]):
            summaries.append(dict(metric=metric, series=series[0], kind=series[1], applicable=True,
                                  **cluster_summary(group)))
        for a, b in combinations(ARMS, 2):
            if not all(applicable(arm, metric) for arm in (a, b)):
                continue
            paired = pair_windows(primary, a, b)
            cohort = r1_cohort if any(arm.startswith("force_") for arm in (a, b)) else 17
            paired_windows.extend(paired.assign(metric=metric, arm_a=a, arm_b=b).to_dict("records"))
            result = cluster_summary(paired)
            scales = []
            matched = ref.merge(paired[["embryo", "window"]], on=["embryo", "window"])
            for series in references:
                evidence = cluster_summary(matched[matched.series.eq(series)])
                ref_details.append(dict(metric=metric, arm_a=a, arm_b=b, reference=series, **evidence))
                if evidence["n_embryos"] >= ceil(.70 * cohort):
                    scales.append((evidence["median"], series, evidence["n_embryos"]))
            # Both shift directions, and both area perturbations where applicable, require coverage.
            valid = len(scales) == len(references)
            scale, source, n = max(scales) if valid else (np.nan, "", 0)
            gap = result["median"]
            ratio = abs(gap) / scale if scale > 0 else np.inf if scale == 0 and abs(gap) > 0 else np.nan
            pairs.append(dict(metric=metric, arm_a=a, arm_b=b, cohort=cohort, **result,
                              matched_scale=scale, scale_source=source, scale_n_embryos=n, ratio=ratio,
                              distinguished=None if metric in DEPTHS else distinguished(
                                  gap, n_positive=result["n_positive"], n_negative=result["n_negative"],
                                  cohort=cohort, reference_n=n, scale=scale)))
    return summaries, pairs, ref_details, paired_windows


def path_summary(paths):
    rows = []
    for mode, group in paths.groupby("mode"):
        matched = group.dropna(subset=["stat", "segcell"])
        for level, table in (("window", matched), ("embryo", matched.groupby("embryo", as_index=False)[
            ["stat", "segcell", "difference", "abs_difference"]].median())):
            a, b = table.segcell, table.stat
            varying = len(a) >= 2 and a.nunique() > 1 and b.nunique() > 1
            rows.append(dict(mode=mode, level=level, n=len(table),
                             n_embryos=matched.embryo.nunique(),
                             pearson=stats.pearsonr(a, b).statistic if varying else np.nan,
                             spearman=stats.spearmanr(a, b).statistic if varying else np.nan,
                             median_segcell=a.median(), median_stat=b.median(),
                             median_stat_minus_segcell=table.difference.median(),
                             median_abs_difference=table.abs_difference.median()))
    return rows
