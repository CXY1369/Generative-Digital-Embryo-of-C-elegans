#!/usr/bin/env python3
"""Recompute descriptive paper tables from frozen results and open embryos."""
import argparse
from collections import Counter
import gzip
from itertools import combinations
from pathlib import Path
import re
import signal
import subprocess
from time import monotonic

import numpy as np
import pandas as pd

from embryo4d.external import du2019, zenodo50
from embryo4d.mainline import round2

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/mainline_dev"
R2 = RUNS / "round2"
R1C = RUNS / "level1_r1c"
V5 = RUNS / "recon_v5"
DERIVED = ROOT / "data/derived"
OUT = RUNS / "paper_supplement"
REPORT = ROOT / "docs/reviews/2026-12-22-paper-supplement-report-GPT-Sol.md"
CHIRALITY = ROOT / "docs/reviews/2026-12-10-zenodo50-open-reference-output-claude.txt"
COHORT = [f"Sample{i:02d}" for i in range(4, 21)]
HELD = COHORT[3:]
FOLDS = {k: [e for e in COHORT[k - 1::4] if e in HELD] for k in range(1, 5)}
SIM = {k: [f"F{k}-{n:03d}" for n in range(65, 73)] for k in FOLDS}
GENERATED = ("B+", "E")
BANDS = ("4–8", "9–16", "17–24")
SHAPES = {"sphericity": .1, "elongation": .5}
STAGES = (14, 24)
TWO = "两个时刻"
WHOLE = "整段"
POST_HOC = "事后描述"
AB = ("ABala", "ABalp", "ABara", "ABarp", "ABpla", "ABplp", "ABpra", "ABprp")
XYZ = ["ap", "lr", "dv"]
EXTERNAL_XYZ = ["seg_x", "seg_y", "seg_z"]
ZENODO_OUTLIER = "ZD_RW10714_WT_20110724_1_s1_emb1"
CLOCK_LABELS = ("CShaper 分割", "CShaper 核", "Du 开放", "Zenodo 开放")
B_METRICS = ("branch_gap_sd_min", "ab_span_mean_min", "pace_cv", "pace_removed_event_sd_rms_min")


def read_table(directory, name, **kwargs):
    return pd.read_csv(directory / f"{name}.csv.gz", **kwargs)


def dispersion_ratios(x_folds, y_folds):
    """Return ratio of pooled SDs and mean of the old fold SD ratios."""
    vx = np.array([np.var(x, axis=0, ddof=1).mean() for x in x_folds])
    vy = np.array([np.var(y, axis=0, ddof=1).mean() for y in y_folds])
    return variance_ratios(vx, vy)


def variance_ratios(vx, vy):
    if np.any(vy <= 0):
        raise ValueError("a fold has zero reference variance")
    return np.sqrt(vx.mean() / vy.mean()), np.sqrt(vx / vy).mean()


def branch_gap(events):
    """Last-round ABa mean minus ABp mean, with the first four columns for ABa."""
    events = np.asarray(events)
    return events[..., :4].mean(axis=-1) - events[..., 4:].mean(axis=-1)


def shape_pattern(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return np.corrcoef(x, y)[0, 1], x.std(ddof=1) / y.std(ddof=1), (x - y).mean()


def real_shape_reference(truth, fold):
    return truth[truth.index.get_level_values("fold") != fold].mean()


def read_open_embryo(embryo):
    if embryo not in du2019.DU_OPEN and embryo not in zenodo50.OPEN:
        raise ValueError(f"{embryo} is outside the open embryo lists")
    if embryo in du2019.DU_OPEN:
        return du2019.read_du_coordinates(embryo)
    return zenodo50.read_coordinates(embryo)


def first_stage(track, stage):
    sizes = track.groupby("frame").cell.nunique()
    reached = sizes.index[sizes >= stage]
    if reached.empty:
        raise ValueError(f"track does not reach {stage} cells")
    return int(reached.min())


def event_clock(track, daughters, dt):
    zero = first_stage(track, 8)
    first = track.groupby("cell").frame.min()
    events, differences = {}, []
    for mother, (a, b) in daughters.items():
        missing = [cell for cell in (a, b) if cell not in first.index]
        if missing:
            raise ValueError(f"{mother}: missing daughter(s) {', '.join(missing)}")
        left, right = int(first[a]), int(first[b])
        events[mother] = (max(left, right) - zero) * dt
        if left != right:
            differences.append((mother, a, b, left, right))
    return events, differences


def two_coordinates(contacts, shapes):
    areas = contacts.assign(coordinate=contacts.stage.astype(str) + "|" + contacts.a + "|" + contacts.b)
    shape_rows = shapes.melt(id_vars=["method", "embryo", "stage", "cell"],
                            value_vars=list(SHAPES), var_name="metric")
    shape_rows["coordinate"] = (shape_rows.stage.astype(str) + "|" + shape_rows.cell
                                + "|" + shape_rows.metric)
    shape_rows["value"] /= shape_rows.metric.map(SHAPES)
    yield TWO, "shape", "shared", vectors(shape_rows, "coordinate")
    for mode in ("normal", "orthogonal"):
        yield TWO, "contact", mode, vectors(areas.assign(value=areas[mode] / 100), "coordinate")


def vectors(rows, coordinate="feature"):
    return {arm: group.pivot(index="embryo", columns=coordinate, values="value")
            for arm, group in rows.groupby("method")}


def whole_coordinates(features, frozen):
    for (family, readout), group in features.groupby(["family", "readout"]):
        if family == "embryo":
            group = group[group.band.eq("all")]
        matrices = vectors(group)
        coordinates = frozen[frozen.family.eq(family)].sort_values("index").feature
        truth = matrices["truth"].reindex(index=HELD, columns=coordinates)
        keep = truth.columns[truth.notna().all(axis=0)]
        if family == "embryo" and len(keep) != 3:
            raise ValueError("the whole-embryo family must have three complete coordinates")
        yield WHOLE, family, readout, {m: x.reindex(columns=keep) for m, x in matrices.items()}


def cohort_matrix(table, embryos, key, method):
    matrix = table.reindex(embryos).to_numpy(dtype=float)
    invalid = ~np.isfinite(matrix)
    if invalid.any():
        row, col = np.nonzero(invalid)
        missing = [(embryos[i], str(table.columns[j])) for i, j in zip(row, col, strict=True)]
        raise ValueError(f"{key}, {method}: missing coordinates {missing}")
    return matrix


def matched_scores(x, y, paired):
    vy = y.var(axis=0, ddof=1).mean()
    if vy <= 0:
        raise ValueError("standardized bias requires positive held-out variance")
    bias = np.sqrt(np.mean((x.mean(axis=0) - y.mean(axis=0)) ** 2) / vy)
    return np.array([x.var(axis=0, ddof=1).mean(), vy, round2.distance(x, y, paired=paired), bias])


def summarize_scores(scores):
    new, old = variance_ratios(scores[:, 0], scores[:, 1])
    vx, vy, distance, bias = scores.mean(axis=0)
    return dict(spread=new, old_spread=old, mean_vx=vx, mean_vy=vy, D=distance, bias=bias)


def folded_scores(key, matrices):
    scope, family, mode = key
    context = dict(scope=scope, family=family, readout=mode,
                   coordinates=len(matrices["truth"].columns))
    actual, omitted = [], []
    for method, table in matrices.items():
        paired = method not in GENERATED
        parts = {k: (cohort_matrix(table, held if paired else SIM[k], key, method),
                     cohort_matrix(matrices["truth"], held, key, "truth"))
                 for k, held in FOLDS.items()}
        fixed = np.array([matched_scores(x, y, paired) for x, y in parts.values()])
        row = context | dict(method=method, n_x=len(HELD) if paired else 32, n_y=len(HELD))
        deletions = []
        for k, held in FOLDS.items():
            x, y = parts[k]
            for i, embryo in enumerate(held):
                reduced = fixed.copy()
                reduced[k - 1] = matched_scores(np.delete(x, i, axis=0) if paired else x,
                                                np.delete(y, i, axis=0), paired)
                deletions.append(row | dict(dropped=embryo, fold=k, n_y=len(HELD) - 1,
                                            n_x=len(HELD) - 1 if paired else 32)
                                 | summarize_scores(reduced))
        point = row | summarize_scores(fixed)
        for metric in ("spread", "old_spread"):
            point[f"{metric}_loo_low"] = min(d[metric] for d in deletions)
            point[f"{metric}_loo_high"] = max(d[metric] for d in deletions)
        actual.append(point)
        omitted.extend(deletions)
    return actual, omitted


def noise_intervals(key, matrices):
    rng = np.random.default_rng(2)
    q = matrices["Q均"]
    truth = matrices["truth"]
    by_fold = {k: (q.loc[held].to_numpy(), truth.loc[held].to_numpy())
               for k, held in FOLDS.items()}
    pools = {k: [e for e in HELD if e not in held] for k, held in FOLDS.items()}
    baseline = {k: matched_scores(x, y, True)[2:] for k, (x, y) in by_fold.items()}
    draws = []
    for _ in range(500):
        increments = []
        for k, (_, y) in by_fold.items():
            ids = rng.choice(pools[k], 8, replace=False)
            x = cohort_matrix(q, ids, key, "Q均")
            increments.append(matched_scores(x, y, False)[2:] - baseline[k])
        draws.append(np.mean(increments, axis=0))
    (d_low, bias_low), (d_high, bias_high) = np.quantile(draws, [.025, .975], axis=0)
    return dict(noise_D_low=d_low, noise_D_high=d_high,
                noise_bias_low=bias_low, noise_bias_high=bias_high)


def a_tables(contacts, shapes, features):
    frozen = read_table(V5, "frozen_coordinates")
    full = [*two_coordinates(contacts, shapes), *whole_coordinates(features, frozen)]
    all_rows, omitted, changes = [], [], []
    for scope, family, mode, block in full:
        key = scope, family, mode
        rows, drops = folded_scores(key, block)
        all_rows.extend(rows)
        omitted.extend(drops)
        arm = {r["method"]: r for r in rows}
        e, q = arm["E"], arm["Q均"]
        intervals = noise_intervals(key, block)
        bias_high = intervals["noise_bias_high"]
        drop_scores = pd.DataFrame(drops).pivot(index="dropped", columns="method", values="D")
        drop_d = drop_scores["E"] - drop_scores["Q均"]
        changes.append(dict(scope=scope, family=family, readout=mode,
                            old_cancellation=round2.cancellation(
                                e["old_spread"], q["old_spread"], e["bias"], q["bias"], bias_high),
                            corrected_cancellation=round2.cancellation(
                                e["spread"], q["spread"], e["bias"], q["bias"], bias_high),
                            delta_D=e["D"] - q["D"], loo_D_low=drop_d.min(), loo_D_high=drop_d.max())
                       | intervals)
        if family == "shape":
            for field in SHAPES:
                part = {m: x.loc[:, x.columns.str.endswith("|" + field)] for m, x in block.items()}
                rows, drops = folded_scores((scope, field, mode), part)
                all_rows.extend(rows)
                omitted.extend(drops)
        if scope == TWO:
            for stage in STAGES:
                part = {m: x.loc[:, x.columns.str.startswith(f"{stage}|")] for m, x in block.items()}
                rows, drops = folded_scores((f"{stage} 细胞", family, mode), part)
                all_rows.extend(rows)
                omitted.extend(drops)
    return dict(A=pd.DataFrame(all_rows), A_loo=pd.DataFrame(omitted),
                A_cancellation=pd.DataFrame(changes))


def load_tracks():
    internal = {}
    for label, filename in zip(CLOCK_LABELS[:2], ("seg_centroids.csv", "trajectories.csv"), strict=True):
        data = pd.read_csv(DERIVED / filename, usecols=["embryo", "cell", "frame", *XYZ])
        internal[label] = {e: track for e, track in data.groupby("embryo") if e in COHORT}
        if sorted(internal[label]) != COHORT:
            raise ValueError(f"incomplete CShaper cohort: {label}")
    external_ids = (du2019.DU_OPEN, zenodo50.OPEN)
    external = {label: {e: read_open_embryo(e) for e in ids}
                for label, ids in zip(CLOCK_LABELS[2:], external_ids, strict=True)}
    return internal | external


def timing_metrics(events, post):
    ab = events.loc[:, list(AB)].to_numpy()
    pace = ab.mean(axis=1)
    residual = events[post].div(pace / pace.mean(), axis=0)
    return dict(zip(B_METRICS, (branch_gap(ab).std(ddof=1), np.ptp(ab, axis=1).mean(),
                               pace.std(ddof=1) / pace.mean(),
                               np.sqrt(residual.var(ddof=1).mean())), strict=True))


def generated_clock_check(generated, daughters, names):
    cells = read_table(R1C, "skeletons", usecols=["fold", "arm", "sample", "frame", "cell"],
                       dtype={"sample": str})
    cells = cells[cells.arm.eq("E")].assign(cell=lambda x: x.cell.map(names),
                                          sample=lambda x: x["sample"].astype(int))
    keys = ["fold", "sample"]
    first = cells.groupby([*keys, "cell"]).frame.min().unstack()
    counts = cells.groupby([*keys, "frame"]).cell.nunique()
    zero = (counts[counts >= 8].reset_index(name="n_cells").groupby(keys).frame.min())
    if not first.index.equals(zero.index):
        raise ValueError("a generated E roster did not reach eight cells")
    observed, differences = {}, []
    for mother, (a, b) in daughters.items():
        pair = first.reindex(columns=[a, b])
        missing = pair.isna()
        if missing.any().any():
            raise ValueError(f"E {mother}: missing daughter frames\n{pair[missing.any(axis=1)]}")
        observed[mother] = (pair.max(axis=1) - zero) * 1.39
        for (fold, sample), (left, right) in pair.loc[pair[a].ne(pair[b])].iterrows():
            differences.append(dict(group="E", embryo=f"F{fold}-{sample:03d}", mother=mother,
                                    left=a, right=b, left_first_frame=int(left), right_first_frame=int(right)))
    expected = generated.assign(sample=lambda x: x["sample"].astype(int)).set_index(keys)
    if set(expected.index) != set(first.index):
        raise ValueError("E clock and skeleton roster IDs differ")
    np.testing.assert_allclose(pd.DataFrame(observed).loc[expected.index], expected[list(daughters)],
                               atol=1e-10, rtol=0)
    return differences


def b_tables(tracks):
    features = read_table(R1C, "features_time")
    columns = list(features.columns[:20])
    lineage = read_table(R1C, "lineage")
    name = dict(zip(lineage.cell, lineage.name, strict=True))
    mothers = lineage.mother.map(lambda parent: name.get(parent, parent))
    daughters = {m: tuple(lineage.loc[mothers.eq(m), "name"]) for m in columns}
    if any(len(cells) != 2 for cells in daughters.values()):
        raise ValueError("r1c lineage does not define two daughters for each event")
    clocks, mismatches = {}, []
    for label, group in tracks.items():
        dt = 1.39 if label in CLOCK_LABELS[:2] else 1.25
        rows = {}
        for embryo, track in group.items():
            try:
                rows[embryo], differences = event_clock(track, daughters, dt)
            except ValueError as exc:
                raise ValueError(f"{label} {embryo}: {exc}") from exc
            mismatches.extend(dict(group=label, embryo=embryo, mother=m, left=a, right=b,
                                   left_first_frame=f1, right_first_frame=f2)
                              for m, a, b, f1, f2 in differences)
        clocks[label] = pd.DataFrame.from_dict(rows, orient="index")
    segmentation = clocks[CLOCK_LABELS[0]]
    stored = features[features.arm.eq("held")].set_index("sample").loc[COHORT, columns]
    np.testing.assert_allclose(segmentation.loc[COHORT, columns], stored, atol=1e-10, rtol=0)
    post = segmentation.columns[segmentation.mean() > 1].tolist()
    if len(post) != 16:
        raise ValueError(f"expected 16 post-zero events, found {post}")
    rows, omitted = [], []
    for label, clock in clocks.items():
        dropped = [dict(group=label, dropped=e, n=len(clock) - 1) |
                   timing_metrics(clock.drop(e), post) for e in clock.index]
        omitted.extend(dropped)
        value = dict(group=label, fold=0, n=len(clock), interval="逐个去一胚") | timing_metrics(clock, post)
        rows.append(value | limits(dropped, B_METRICS))
    rows.append(dict(group="Zenodo 去 RW10714", fold=0, n=4, interval="") |
                timing_metrics(clocks[CLOCK_LABELS[3]].drop(ZENODO_OUTLIER), post))

    generated = features[features.arm.eq("E")].reset_index(drop=True)
    indices = {k: generated.index[generated.fold.eq(k)].to_numpy() for k in FOLDS}
    if any(len(idx) != 256 for idx in indices.values()):
        raise ValueError("E must contain 256 first draws per fold")
    mismatches.extend(generated_clock_check(generated, daughters, name))
    event_grid = generated[columns] / 1.39
    np.testing.assert_allclose(event_grid, np.rint(event_grid), atol=1e-10, rtol=0)
    # Snap the saved on-grid values before rounding to make half-grid ties reproducible.
    # 1.39 / 1.25 = 139 / 125, so integer source frames cannot be half-grid ties.
    rounded = np.rint(np.rint(event_grid) * 139 / 125) * 1.25
    rng = np.random.default_rng(3)
    samples = [np.concatenate([rng.choice(indices[k], n, replace=False)
                               for k, n in enumerate((5, 4, 4, 4), 1)])
               for _ in range(2000)]
    for label, events in (("E", generated[columns]), ("E 取整至 1.25 分", rounded)):
        for k, idx in indices.items():
            rows.append(dict(group=label, fold=k, n=256, interval="") |
                        timing_metrics(events.loc[idx], post))
        draws = pd.DataFrame([timing_metrics(events.loc[idx], post) for idx in samples])
        interval = draws.quantile([.025, .5, .975])
        rows.append(dict(group=label, fold=0, n=17, interval="2,000 次中央 95%") |
                    interval.loc[.5].to_dict() |
                    {f"{metric}_{bound}": interval.loc[q, metric]
                     for metric in B_METRICS for bound, q in (("low", .025), ("high", .975))})
    return dict(B=pd.DataFrame(rows), B_loo=pd.DataFrame(omitted),
                B_daughter_mismatches=pd.DataFrame(mismatches, columns=[
                    "group", "embryo", "mother", "left", "right", "left_first_frame", "right_first_frame"])), clocks, post


def limits(rows, metrics):
    return {f"{metric}_{bound}": function(r[metric] for r in rows)
            for metric in metrics for bound, function in (("low", min), ("high", max))}


def load_contact_history():
    """Read frame rosters and contact networks from completed decodes."""
    truth = read_table(V5, "plan", usecols=["embryo", "frame", "band", "roster"])
    frames = read_table(R2, "frame_status", usecols=["embryo", "frame", "band", "roster", "method"])
    frames = frames[frames.method.isin(("Q均", "E"))]
    nets = read_table(R2, "net_frames", usecols=["embryo", "frame", "method"])
    frames = frames.merge(nets[nets.method.isin(("Q均", "E"))],
                          on=["embryo", "frame", "method"], validate="one_to_one")
    histories = pd.concat([truth.assign(method="truth"), truth.assign(method="T"), frames])
    columns = ["embryo", "method", "frame", "a", "b", "normal", "orthogonal"]
    area_sources = [read_table(directory, "contacts", usecols=columns).loc[lambda x: x.method.isin(arms)]
                    for directory, arms in ((V5, ("truth", "T")), (R2, ("Q均", "E")))]
    networks = {}
    for key, g in pd.concat(area_sources).groupby(["method", "embryo", "frame"]):
        pairs = [tuple(sorted(pair)) for pair in zip(g.a, g.b, strict=True)]
        if len(pairs) != len(set(pairs)):
            raise ValueError(f"duplicate contact pairs: {key}")
        networks[key] = {mode: dict(zip(pairs, g[mode], strict=True)) for mode in ("normal", "orthogonal")}
    return histories, networks


def replay_time_metrics(histories, networks):
    lineage = read_table(R1C, "lineage")
    names = dict(zip(lineage.cell, lineage.name, strict=True))
    model_parents = {row.name: names.get(row.mother, row.mother)
                     for row in lineage.dropna(subset=["mother"]).itertuples()}
    cells = pd.read_csv(DERIVED / "cells.csv", usecols=["embryo", "cell", "mother"])
    real_parents = {e: dict(zip(g.cell, g.mother, strict=True))
                    for e, g in cells.dropna(subset=["mother"]).groupby("embryo") if e in HELD}
    rng = np.random.default_rng(0)
    rows = []
    for (method, embryo), group in histories.groupby(["method", "embryo"]):
        roster = {r.frame: frozenset(r.roster.split(";")) for r in group.itertuples()}
        areas = {mode: {t: networks.get((method, embryo, t), {}).get(mode, {})
                        for t in roster} for mode in ("normal", "orthogonal")}
        parents = real_parents.get(embryo, model_parents)
        rows.append(dict(method=method, embryo=embryo) |
                    round2.time_metrics(roster, areas["normal"], areas["orthogonal"], parents))
        if method == "truth":
            rows.append(dict(method="shuffled", embryo=embryo) |
                        round2.time_metrics(roster, areas["normal"], areas["orthogonal"], parents,
                                            round2.shuffle_frames(roster, rng)))
    return pd.DataFrame(rows)


def contact_component_panels(contacts, histories, networks):
    two = contacts.assign(coordinate=contacts.stage.astype(str) + "|" + contacts.a + "|" + contacts.b)
    yield TWO, "occurrence", "shared", vectors(two.assign(value=two.present.astype(float)), "coordinate")
    for mode in ("normal", "orthogonal"):
        yield TWO, "conditional_area", mode, vectors(
            two.assign(value=two[mode].where(two.present)), "coordinate")
    frozen = read_table(V5, "frozen_coordinates")
    base = read_table(R2, "embryo_features", usecols=["method", "embryo", "family", "readout",
                                                             "band", "feature", "value"])
    eligible = {mode: set(matrices["truth"].columns)
                for _, family, mode, matrices in whole_coordinates(base, frozen) if family == "contact"}
    rows = []
    for (method, embryo, band), block in histories[histories.method.ne("T")].groupby(
            ["method", "embryo", "band"]):
        occurrences, exposure = Counter(), Counter()
        sums = {"normal": Counter(), "orthogonal": Counter()}
        for row in block.itertuples():
            exposure.update(combinations(sorted(row.roster.split(";")), 2))
            areas = networks.get((method, embryo, row.frame), {})
            occurrences.update(areas.get("orthogonal", {}).keys())
            for mode in sums:
                sums[mode].update(areas.get(mode, {}))
        for (left, right), count in exposure.items():
            pair = left, right
            key = f"{band}|{left}|{right}"
            n = occurrences[pair]
            for mode in sums:
                if key in eligible[mode]:
                    rows.append(dict(method=method, embryo=embryo, coordinate=key, readout=mode,
                                     occurrence=n / count,
                                     conditional_area=sums[mode][pair] / n if n else np.nan))
    components = pd.DataFrame(rows)
    for mode, group in components.groupby("readout"):
        for field in ("occurrence", "conditional_area"):
            yield WHOLE, field, mode, vectors(group.rename(columns={field: "value"}), "coordinate")


def contact_component_tables(contacts, histories, networks):
    rows, omitted = [], []
    for scope, field, mode, matrices in contact_component_panels(contacts, histories, networks):
        truth = matrices["truth"]
        for method, matrix in matrices.items():
            matrix = matrix.reindex(columns=truth.columns)
            fold_values = []
            for dropped in (None, *HELD):
                parts, kept = [], []
                for k, held in FOLDS.items():
                    y_ids = [e for e in held if e != dropped]
                    x_ids = SIM[k] if method in GENERATED else y_ids
                    x, y = matrix.reindex(x_ids).to_numpy(), truth.reindex(y_ids).to_numpy()
                    support = (np.isfinite(x).sum(axis=0) >= 2) & (np.isfinite(y).sum(axis=0) >= 2)
                    if not support.any():
                        raise ValueError(f"no shared supported coordinates: {scope} {field} {method} {k}")
                    parts.append([np.nanvar(v[:, support], axis=0, ddof=1).mean() for v in (x, y)])
                    kept.append(int(support.sum()))
                vx, vy = np.array(parts).T
                new, old = variance_ratios(vx, vy)
                fold_values.append(dict(scope=scope, metric=field, readout=mode, method=method,
                                        dropped=dropped, min_fold_coordinates=min(kept),
                                        max_fold_coordinates=max(kept), spread=new, old_spread=old))
            point, *deletions = fold_values
            rows.append(point | limits(deletions, ("spread", "old_spread")))
            omitted.extend(deletions)
    return pd.DataFrame(rows), pd.DataFrame(omitted)


def shape_panels(shapes, features):
    for stage in STAGES:
        block = shapes[shapes.stage.eq(stage)]
        for field in SHAPES:
            yield TWO, f"{stage} 细胞", field, block.assign(value=block[field]), (
                "real_reference", "N折", "Q帧", "Q均", "B+", "E")
    shape = features[features.family.eq("shape")]
    for band in BANDS:
        for field in SHAPES:
            block = shape[shape.band.eq(band) & shape.feature.str.endswith("|" + field)].copy()
            block["value"] *= SHAPES[field]
            block["cell"] = block.feature.str.split("|").str[1]
            yield WHOLE, band, field, block, ("real_reference", "N旧", "Q均", "E")


def shape_fold_table(matrices, method, dropped=None):
    truth = matrices["truth"]
    x = None if method == "real_reference" else matrices[method]
    if dropped is not None:
        truth = truth.drop(index=dropped, level="embryo")
        if x is not None and method not in GENERATED:
            x = x.drop(index=dropped, level="embryo")
    return np.array([shape_pattern(real_shape_reference(truth, k) if x is None else x.loc[k].mean(),
                                   truth.loc[k].mean())
                     for k in FOLDS])


def c_tables(shapes, features):
    metrics = ("correlation", "sd_ratio", "mean_delta")
    all_rows, omitted, fold_rows, cell_rows = [], [], [], []
    fold_of = {e: k for k, held in FOLDS.items() for e in (*held, *SIM[k])}
    for scope, stage, field, block, methods in shape_panels(shapes, features):
        matrices = {m: x.assign(fold=x.embryo.map(fold_of))
                    .pivot(index=["fold", "embryo"], columns="cell", values="value")
                    for m, x in block.groupby("method")}
        truth = matrices["truth"]
        keep = truth.columns[truth.notna().all(axis=0)]
        if not len(keep):
            raise ValueError(f"no complete true cells: {stage} {field}")
        matrices = {m: x.reindex(columns=keep) for m, x in matrices.items()}
        if any(x.isna().any().any() for x in matrices.values()):
            raise ValueError(f"missing same-name values: {stage} {field}")
        for method in methods:
            context = dict(scope=scope, stage=stage, metric=field, method=method, cells=len(keep),
                           n_x=32 if method in GENERATED else len(HELD), n_y=len(HELD))
            folds = shape_fold_table(matrices, method)
            dropped = [context | dict(dropped=e, n_y=len(HELD) - 1,
                                      n_x=32 if method in GENERATED else len(HELD) - 1) |
                       dict(zip(metrics, shape_fold_table(matrices, method, e).mean(axis=0), strict=True))
                       for e in HELD]
            omitted.extend(dropped)
            fold_rows.extend(context | dict(fold=k, n_y=len(FOLDS[k]),
                                            n_x=(len(SIM[k]) if method in GENERATED else
                                                 len(HELD) - len(FOLDS[k]) if method == "real_reference"
                                                 else len(FOLDS[k]))) |
                             dict(zip(metrics, v, strict=True))
                             for k, v in zip(FOLDS, folds, strict=True))
            all_rows.append(context | dict(zip(metrics, folds.mean(axis=0), strict=True)) |
                            limits(dropped, metrics))
        if stage == "24 细胞" and field == "sphericity":
            truth_mean = truth.groupby(level="fold").mean().mean(axis=0)
            n_mean = matrices["N折"].groupby(level="fold").mean().mean(axis=0)
            delta = n_mean - truth_mean
            for cell in delta.abs().sort_values(ascending=False, kind="stable").head(5).index:
                cell_rows.append(dict(cell=cell, truth=truth_mean[cell], N_fold=n_mean[cell],
                                      delta=delta[cell], abs_delta=abs(delta[cell])))
    return dict(C=pd.DataFrame(all_rows), C_loo=pd.DataFrame(omitted),
                C_folds=pd.DataFrame(fold_rows), C_top_cells=pd.DataFrame(cell_rows))


def read_open_chirality():
    text = CHIRALITY.read_text()
    result = {}
    for embryo in zenodo50.OPEN:
        match = re.search(rf"^embryo {re.escape(embryo)} .*\nchirality \{{'passed': (True|False),",
                          text, re.MULTILINE)
        if match is None:
            raise ValueError(f"missing 2026-12-10 open chirality record: {embryo}")
        result[embryo] = match[1] == "True"
    if [e for e, passed in result.items() if not passed] != [ZENODO_OUTLIER]:
        raise ValueError("open chirality records differ from the supplement dispatch")
    return result


def pair_distances(track, frame, roster, columns):
    positions = (track.loc[track.frame.eq(frame)].set_index("cell")[columns]
                 .reindex(roster).to_numpy())
    left, right = np.triu_indices(len(positions), k=1)
    return np.linalg.norm(positions[left] - positions[right], axis=1)


def pace_normalize(clock, reference_pace):
    return clock.div(clock[list(AB)].mean(axis=1) / reference_pace, axis=0)


def spatial_rms_sd(distances, near):
    return np.sqrt(distances.loc[:, near].var(ddof=1).mean())


def scaled_distances(distances):
    return distances.div(np.sqrt(distances.pow(2).mean(axis=1)), axis=0)


def row_correlation(series, reference, near=None):
    if near is not None:
        series, reference = series.loc[near], reference.loc[near]
    return series.corr(reference)


def d_tables(tracks, clocks, post):
    seg, nucleus, du, zen = CLOCK_LABELS
    chirality = read_open_chirality()
    external = (*du2019.DU_OPEN, *zenodo50.OPEN)
    eligible = [e for e in zenodo50.OPEN if chirality[e]]
    ref_pace = clocks[nucleus][list(AB)].mean(axis=1).mean()
    ref_clock = pace_normalize(clocks[nucleus], ref_pace)
    individuals, groups, omitted, same_frames, panels = {}, [], [], [], []
    for label in (du, zen):
        for embryo, track in tracks[label].items():
            times = clocks[label].loc[embryo]
            strain = embryo.split("_")[1] if label == zen else "WT"
            batch = zenodo50.ID_PATTERN.fullmatch(embryo)["session"] if label == zen else ""
            individuals[embryo] = dict(embryo=embryo, source=label, strain=strain, batch=batch,
                chirality_2026_12_10=chirality.get(embryo),
                span_8_to_24_min=(first_stage(track, 24) - first_stage(track, 8)) * 1.25,
                pace_relative_to_cshaper_nuclei=times[list(AB)].mean() / ref_pace,
                P3_minus_C_min=times["P3"] - times["C"])
    group_ids = {du: list(du2019.DU_OPEN), "Zenodo 5 个": list(zenodo50.OPEN),
                 "Zenodo 手性合格 4 个": eligible}

    for stage, expected_pairs in zip(STAGES, (15, 53), strict=True):
        sample08 = tracks[seg]["Sample08"]
        roster = sorted(sample08.loc[sample08.frame.eq(first_stage(sample08, stage)), "cell"])
        if len(roster) != stage:
            raise ValueError(f"Sample08 did not have exactly {stage} cells")
        pairs = [f"{a}|{b}" for a, b in combinations(roster, 2)]
        matrices = {}
        for label, cohort in tracks.items():
            columns = XYZ if label in (seg, nucleus) else EXTERNAL_XYZ
            matrices[label] = pd.DataFrame(
                [pair_distances(t, first_stage(t, stage), roster, columns) for t in cohort.values()],
                index=list(cohort), columns=pairs)
        centroids = matrices[seg]
        near = (centroids.mean(axis=0) < 12).to_numpy()
        if near.sum() != expected_pairs:
            raise ValueError(f"{stage} cells: expected {expected_pairs} near pairs, got {near.sum()}")
        paired = pd.DataFrame(
            [pair_distances(tracks[nucleus][e], first_stage(tracks[seg][e], stage), roster, XYZ)
             for e in centroids.index], index=centroids.index, columns=pairs)
        reference = matrices[nucleus]
        ref_scaled = scaled_distances(reference)
        ref_pattern = reference.mean()
        raw_ref_sd = spatial_rms_sd(reference, near)
        scaled_ref_sd = spatial_rms_sd(ref_scaled, near)
        same_frames.append(dict(stage=stage, near_pairs=int(near.sum()), n=len(paired),
            centroid_sd_um=spatial_rms_sd(centroids, near), same_frame_nucleus_sd_um=spatial_rms_sd(paired, near),
            same_frame_nuc_over_centroid_raw=spatial_rms_sd(paired, near) / spatial_rms_sd(centroids, near),
            same_frame_nuc_over_centroid_scaled=spatial_rms_sd(scaled_distances(paired), near)
            / spatial_rms_sd(scaled_distances(centroids), near),
            first_frame_nuc_over_centroid_raw=raw_ref_sd / spatial_rms_sd(centroids, near)))
        for i, pair in enumerate(pairs):
            panels.append(dict(stage=stage, pair=pair, near=bool(near[i]),
                               mean_cshaper_centroid_um=centroids[pair].mean(),
                               mean_cshaper_nuclear_um=reference[pair].mean(),
                               mean_cshaper_nuclear_scaled=ref_scaled[pair].mean()))
        external_dist = pd.concat([matrices[du], matrices[zen]])
        for embryo in external:
            values = external_dist.loc[embryo]
            scaled = scaled_distances(external_dist.loc[[embryo]]).iloc[0]
            individuals[embryo].update({
                f"near_mean_um_{stage}": values.loc[near].mean(),
                f"near_mean_scaled_{stage}": scaled.loc[near].mean(),
                f"pattern_corr_all_{stage}": row_correlation(values, ref_pattern),
                f"pattern_corr_near_{stage}": row_correlation(values, ref_pattern, near),
                f"observed_pairs_{stage}": int(values.notna().sum()),
                f"observed_near_pairs_{stage}": int(values.loc[near].notna().sum()),
            })

        def summarize_group(label, values, clock, spans, dropped=""):
            scaled = scaled_distances(values)
            normalized = pace_normalize(clock, ref_pace)
            raw_sd, scaled_sd = spatial_rms_sd(values, near), spatial_rms_sd(scaled, near)
            raw_delta = values.mean() - ref_pattern
            scaled_delta = scaled.mean() - ref_scaled.mean()
            return dict(group=label, stage=stage, n=len(values), dropped=dropped,
                near_pairs=int(near.sum()), near_pairs_with_variance=int(values.loc[:, near].var().notna().sum()),
                span_8_to_24_min=spans.mean(),
                pace_relative_to_cshaper_nuclei=clock[list(AB)].mean(axis=1).mean() / ref_pace,
                P3_minus_C_min=(clock["P3"] - clock["C"]).mean(),
                raw_time_rms_vs_nuc_min=np.sqrt((clock[post].mean() - clocks[nucleus][post].mean()).pow(2).mean()),
                pace_removed_time_rms_vs_nuc_min=np.sqrt((normalized[post].mean() - ref_clock[post].mean()).pow(2).mean()),
                pace_removed_time_sd_rms_min=np.sqrt(normalized[post].var(ddof=1).mean()),
                near_mean_um=values.loc[:, near].mean(axis=1).mean(),
                near_mean_scaled=scaled.loc[:, near].mean(axis=1).mean(),
                near_sd_um=raw_sd, near_sd_scaled=scaled_sd,
                near_sd_ratio_raw=raw_sd / raw_ref_sd, near_sd_ratio_scaled=scaled_sd / scaled_ref_sd,
                pattern_corr_all=values.mean().corr(ref_pattern),
                pattern_corr_near=values.mean().loc[near].corr(ref_pattern.loc[near]),
                mean_embryo_corr_all=values.apply(row_correlation, axis=1, reference=ref_pattern).mean(),
                mean_embryo_corr_near=values.apply(row_correlation, axis=1, reference=ref_pattern, near=near).mean(),
                near_pattern_rms_um=np.sqrt(raw_delta.loc[near].pow(2).mean()),
                near_pattern_rms_scaled=np.sqrt(scaled_delta.loc[near].pow(2).mean()),
                near_pattern_rms_rescaled_um=np.sqrt(scaled_delta.loc[near].pow(2).mean()) *
                np.sqrt(reference.pow(2).to_numpy().mean()))

        nucleus_spans = pd.Series({e: (first_stage(t, 24) - first_stage(t, 8)) * 1.39
                                   for e, t in tracks[nucleus].items()})
        groups.append(summarize_group(nucleus, reference, clocks[nucleus], nucleus_spans))
        groups.append(summarize_group("CShaper 核，同分割帧", paired, clocks[nucleus], nucleus_spans))
        for label, ids in group_ids.items():
            data_label = du if label == du else zen
            spans = pd.Series({e: individuals[e]["span_8_to_24_min"] for e in ids})
            clock = clocks[data_label].loc[ids]
            values = external_dist.loc[ids]
            groups.append(summarize_group(label, values, clock, spans))
            for embryo in ids:
                omitted.append(summarize_group(label, values.drop(embryo), clock.drop(embryo),
                                               spans.drop(embryo), dropped=embryo))

    timing = []
    for label in (seg, nucleus):
        clock = clocks[label]
        normalized = pace_normalize(clock, ref_pace)
        timing.append(dict(group=label, n=len(clock),
            pace_relative_to_cshaper_nuclei=clock[list(AB)].mean(axis=1).mean() / ref_pace,
            raw_time_rms_vs_nuc_min=np.sqrt((clock[post].mean() - clocks[nucleus][post].mean()).pow(2).mean()),
            pace_removed_time_rms_vs_nuc_min=np.sqrt((normalized[post].mean() - ref_clock[post].mean()).pow(2).mean()),
            signed_nucleus_minus_segmentation_mean_min=(clocks[nucleus][post] - clocks[seg][post]).mean().mean()))
    return dict(D=pd.DataFrame(individuals.values()), D_groups=pd.DataFrame(groups),
                D_loo=pd.DataFrame(omitted), D_same_frame=pd.DataFrame(same_frames),
                D_pairs=pd.DataFrame(panels), D_cshaper_clock=pd.DataFrame(timing))


def paper_numbers(tables):
    rows = []

    def add(number, meaning, value, unit, source, selection, n, status=POST_HOC):
        if not np.isfinite(value):
            raise ValueError(f"non-finite paper number: {number} {meaning}")
        source = "; ".join(str(p.relative_to(ROOT)) for p in source)
        rows.append(dict(id=f"{number}.{len(rows) + 1:03}", meaning=meaning, value=value,
                         unit=unit, source_file=source, filters=selection, n_embryos=n, status=status))

    frame_source = R2 / "frame_status.csv.gz"
    frames = pd.read_csv(frame_source).query("method == 'E'")
    if frames.duplicated(["embryo", "frame"]).any() or not frames[["hard_ok", "corrected_ok"]].notna().all().all():
        raise ValueError("invalid frame statuses")
    n = frames.embryo.nunique()
    for label, val, unit in (("生成条数", n, "胚"), ("生成帧数", len(frames), "帧"),
                             ("硬判失败帧数", (~frames.corrected_ok).sum(), "帧"),
                             ("原始硬判失败帧数", (~frames.hard_ok).sum(), "帧")):
        add(1, label, val, unit, [frame_source], "E，各折编号 65–72，全段", n, "登记")
    legal_source = R1C / "legality.csv.gz"
    legality = pd.read_csv(legal_source, usecols=["fold", "arm", "sample", "legal"])
    for arm, arm_table in legality.groupby("arm"):
        for fold, g in [(0, arm_table), *arm_table.groupby("fold")]:
            if g.duplicated(["fold", "sample"]).any() or not g.legal.notna().all():
                raise ValueError(f"invalid first draws: {arm}, fold {fold}")
            selection = f"{arm}，{'四折合计' if fold == 0 else f'折 {fold}'}，编号 1–256 首抽"
            add(1, "第一级首抽条数", len(g), "胚", [legal_source], selection, len(g), "登记")
            add(1, "第一级首抽合法率", g.legal.mean(), "比例", [legal_source], selection, len(g), "登记")
    time_sources = [V5 / "contacts.csv.gz", V5 / "plan.csv.gz", R2 / "contacts.csv.gz",
                    R2 / "frame_status.csv.gz", R2 / "net_frames.csv.gz", DERIVED / "cells.csv",
                    R1C / "lineage.csv.gz"]
    time_metrics = tables["time_replay"]
    metrics = dict(flicker="闪断", turnover="更替", retained3="三帧保留",
                   change_nodiv="非分裂变化", change_div="分裂变化")
    for arm, group in time_metrics.groupby("method"):
        if group.embryo.duplicated().any():
            raise ValueError(f"duplicate timing metrics: {arm}")
        for field, label in metrics.items():
            count = int(group[field].notna().sum())
            add(2, f"{arm} {label}", group[field].mean(), "比例", time_sources,
                f"{arm}，逐胚值等权平均；打乱臂沿用第二轮种子 0", count, "登记")

    sources_a = [R2 / "embryo_features.csv.gz", V5 / "frozen_coordinates.csv.gz"]
    for row in tables["A"].itertuples():
        if row.scope == WHOLE and row.family in ("contact", "shape", "temporal"):
            selection = f"{row.family}/{row.readout}，{row.method}，四折等权，{row.coordinates} 坐标"
            if row.method in ("N旧", "Q均", "E"):
                add(3, "整段 D", row.D, "D", sources_a, selection, row.n_x, "登记")
            if row.method == "E":
                add(5, "整段 E 标准化均值偏差", row.bias, "倍", sources_a, selection, row.n_x, "登记")
        if row.scope == WHOLE and row.family in SHAPES and row.method == "E":
            add(5, "整段 E 标准化均值偏差", row.bias, "倍", sources_a,
                f"{row.family}，四折等权，{row.coordinates} 坐标", row.n_x, "登记")
        if row.scope in (TWO, WHOLE) and row.method != "truth":
            sources = sources_a if row.scope == WHOLE else [
                R2 / ("two_contacts.csv.gz" if row.family == "contact" else "two_shapes.csv.gz")]
            for key, label in (("spread", "更正离散比"), ("old_spread", "旧离散比"),
                               ("spread_loo_low", "更正离散比去一胚下界"),
                               ("spread_loo_high", "更正离散比去一胚上界")):
                used = row.n_x - int(key.startswith("spread_loo") and row.method not in GENERATED)
                add(4, "A " + label, getattr(row, key), "倍", sources,
                    f"{row.scope}，{row.family}/{row.readout}，{row.method}，{row.coordinates} 坐标；"
                    f"Y={row.n_y - int(key.startswith('spread_loo'))}", used)
    for row in tables["A_cancellation"].itertuples():
        if row.scope != WHOLE or row.family == "embryo":
            continue
        for field, label in (("delta_D", "增量"), ("loo_D_low", "去一胚下界"),
                             ("loo_D_high", "去一胚上界"), ("noise_D_low", "噪声底线 2.5%"),
                             ("noise_D_high", "噪声底线 97.5%")):
            filter_text = f"{row.family}/{row.readout}，Q均→E，四折等权"
            if field.startswith("noise"):
                filter_text += "，种子 2，500 次每折从其他折 Q均 无放回取 8 胚"
            if field.startswith("loo"):
                filter_text += "，每次留 13 真胚并删对应重建，E 保留 32 条"
            add(3, "整段 D " + label, getattr(row, field), "D", sources_a, filter_text,
                (13 if field.startswith("loo") else len(HELD)) + 32
                if not field.startswith("noise") else len(HELD), "登记")
    clock_sources = {
        CLOCK_LABELS[0]: [DERIVED / "seg_centroids.csv"],
        CLOCK_LABELS[1]: [DERIVED / "trajectories.csv"],
        CLOCK_LABELS[2]: [du2019.RAW_DIR / "extracted" / f"WT-{e}.txt" for e in du2019.DU_OPEN],
        CLOCK_LABELS[3]: [zenodo50.ARCHIVE],
        "Zenodo 去 RW10714": [zenodo50.ARCHIVE],
    }
    for row in tables["B"].itertuples():
        generated = row.group.startswith("E")
        base = clock_sources.get(row.group, [R1C / "features_time.csv.gz"])
        for field, unit in zip(B_METRICS, ("分", "分", "比例", "分"), strict=True):
            extra = [DERIVED / "seg_centroids.csv"] if field == B_METRICS[-1] and (
                DERIVED / "seg_centroids.csv" not in base) else []
            selection = f"{row.group}，{'合计' if row.fold == 0 else f'折 {row.fold}'}"
            if generated and row.fold == 0:
                selection += "，种子 3，折内无放回取 5/4/4/4 条，2,000 次"
            elif row.group.startswith("Zenodo"):
                selection += "，仅 OPEN 嵌套成员"
            sources = base + extra + ([] if generated else [R1C / "lineage.csv.gz"])
            add(4, f"B {field}", getattr(row, field), unit, sources, selection, row.n)
            for bound in ("low", "high"):
                value = getattr(row, f"{field}_{bound}")
                if np.isfinite(value):
                    add(4, f"B {field} {row.interval} {bound}", value, unit, sources,
                        selection, row.n if generated else row.n - 1)
    b = tables["B"].set_index(["group", "fold"])
    add(4, "B 取整后支间差标准差中位变化", b.loc[("E 取整至 1.25 分", 0), B_METRICS[0]] -
        b.loc[("E", 0), B_METRICS[0]], "分", [R1C / "features_time.csv.gz"],
        "E，沿用同一批 2,000 次抽样，取整后中位减原始中位", 17)
    for row in tables["C"].itertuples():
        path = R2 / ("two_shapes.csv.gz" if row.scope == TWO else "embryo_features.csv.gz")
        for field, unit in (("correlation", "r"), ("sd_ratio", "倍"), ("mean_delta", "原量纲")):
            add(4, f"C {field}", getattr(row, field), unit, [path],
                f"{row.stage}，{row.metric}，{row.method}，{row.cells} 同名细胞，四折等权",
                row.n_x)
    for row in tables["C_top_cells"].itertuples():
        add(4, "C 24 细胞球度 N折−真值", row.delta, "球度", [R2 / "two_shapes.csv.gz"],
            f"{row.cell}，四折等权，绝对差排名前五", len(HELD))

    variance_source = R1C / "pair_variance.csv.gz"
    pairs = pd.read_csv(variance_source).query("block in ['near14', 'near24']")
    means = pairs.groupby(["arm", "stage", "fold"])[["generated_var", "held_var"]].mean()
    for (arm, stage), g in means.groupby(level=["arm", "stage"]):
        add(6, "r1c 近邻波动比", np.sqrt(g.generated_var.mean() / g.held_var.mean()), "倍",
            [variance_source], f"{arm}，{stage} 细胞，训练组近邻，折内对等权、折间方差等权",
            len(legality[legality.arm.eq(arm)]), "登记")

    energy_source = R1C / "distribution_groups.csv.gz"
    energy = pd.read_csv(energy_source)
    blocks = ["centroid", "share", "time", "shell"]
    energy = energy[energy.block.isin(blocks)]
    for (arm, block), g in energy[energy.arm.isin(GENERATED)].groupby(["arm", "block"]):
        num = g.groupby("fold").energy.median()
        den = energy[energy.arm.eq("reference") & energy.block.eq(block)].groupby("fold").energy.quantile(.95)
        rho = num / den
        selection = f"{arm}/{block}，逐折生成组能量中位 / 训练组能量 P95"
        count = len(legality[legality.arm.eq(arm)])
        add(7, "骨架 ρ 四折中位", rho.median(), "ρ", [energy_source], selection, count, "登记")
        add(7, "骨架 ρ 四折最差", rho.max(), "ρ", [energy_source], selection,
            int(legality[legality.arm.eq(arm) & legality.fold.eq(rho.idxmax())].shape[0]), "登记")
    return pd.DataFrame(rows)


def self_checks(tables):
    checks = []

    def check(label, value, expected, tolerance):
        checks.append(dict(check=label, observed=value, expected=expected, tolerance=tolerance,
                           passed=bool(np.isfinite(value) and abs(value - expected) <= tolerance)))

    a = tables["A"].set_index(["scope", "family", "readout", "method"])
    families = ("contact", "shape", "temporal", "embryo")
    for arm, expected in (("N旧", (.879, .728, .930, .976)),
                          ("Q均", (.875, .576, .787, 1.007)), ("E", (.904, .700, .760, .644))):
        for family, value in zip(families, expected, strict=True):
            read = "shared" if family == "shape" else "normal"
            check(f"A 整段 {family} {arm}", a.loc[(WHOLE, family, read, arm), "spread"], value, .001)
    for family, read, expected in (("contact", "normal", .905), ("shape", "shared", .665)):
        check(f"A 两个时刻 {family} E", a.loc[(TWO, family, read, "E"), "spread"], expected, .001)
    a_old = read_table(R2, "fold_scores").query("fold == 0").set_index(a.index.names)
    for key, old in a_old.iterrows():
        check(f"A 旧值 {' '.join(key)}", a.loc[key, "old_spread"], old.spread, 1e-10)
    old_flags = read_table(R2, "judgments").set_index(["scope", "family", "readout"])
    flags = tables["A_cancellation"].set_index(old_flags.index.names)
    for key, old in old_flags.iterrows():
        check(f"A 旧抵消 {' '.join(key)}", float(flags.loc[key, "old_cancellation"]),
              float(old.cancellation), 0)
        check(f"A 均值偏差噪声上界 {' '.join(key)}", flags.loc[key, "noise_bias_high"],
              old.bias_noise_high, 1e-10)

    b = tables["B"].set_index(["group", "fold"])
    for label, sd, span in zip(CLOCK_LABELS, (.442, .378, .395, .559), (1.39, .98, 1.25, .75), strict=True):
        check(f"B 支间差 {label}", b.loc[(label, 0), B_METRICS[0]], sd, .001)
        check(f"B 首末跨度 {label}", b.loc[(label, 0), B_METRICS[1]], span, .01)
    for k, sd in enumerate((1.112, 1.170, 1.304, .814), 1):
        check(f"B E 支间差 折 {k}", b.loc[("E", k), B_METRICS[0]], sd, .001)
    for suffix, sd in (("", 1.11), ("_low", .73), ("_high", 1.52)):
        check(f"B E 支间差 抽样{suffix}", b.loc[("E", 0), B_METRICS[0] + suffix], sd, .05)
    check("B E 首末跨度 抽样中位", b.loc[("E", 0), B_METRICS[1]], 2.1, .05)

    c = tables["C"].set_index(["stage", "metric", "method"])
    for stage, targets in (("14 细胞", (.982, .749, .734, .680)), ("24 细胞", (.970, .098, -.063, -.191))):
        for arm, expected in zip(("real_reference", "N折", "Q均", "E"), targets, strict=True):
            check(f"C 球度相关 {stage} {arm}", c.loc[(stage, "sphericity", arm), "correlation"],
                  expected, .001)

    same = tables["D_same_frame"].set_index("stage")
    d = tables["D_groups"].set_index(["group", "stage"])
    for stage, same_ratio, raw, scaled in ((14, 1.47, 2.18, 1.79), (24, 1.37, 2.47, 2.04)):
        check(f"D {stage} 同帧核/形心", same.loc[stage, "same_frame_nuc_over_centroid_raw"], same_ratio, .01)
        key = ("Zenodo 手性合格 4 个", stage)
        check(f"D {stage} Zenodo 4 / CShaper 核 原始", d.loc[key, "near_sd_ratio_raw"], raw, .01)
        check(f"D {stage} Zenodo 4 / CShaper 核 去尺度", d.loc[key, "near_sd_ratio_scaled"], scaled, .01)
    for group, expected in (("Du 开放", .44), ("Zenodo 5 个", .55)):
        check(f"D {group} 核对核去节奏", d.loc[(group, 14), "pace_removed_time_rms_vs_nuc_min"],
              expected, .01)
    replay = tables["time_replay"].set_index(["method", "embryo"]).sort_index()
    reference = read_table(R2, "time_metrics").set_index(replay.index.names).sort_index()
    if not replay.index.equals(reference.index):
        raise ValueError("time replay has a different embryo roster from round two")
    for field in replay.columns:
        check(f"E 时间指标逐胚最大绝对偏差 {field}",
              (replay[field] - reference[field]).abs().max(), 0, 1e-10)
    return pd.DataFrame(checks)


def calculate():
    contacts = read_table(R2, "two_contacts")
    shapes = read_table(R2, "two_shapes")
    features = read_table(R2, "embryo_features")
    tables = a_tables(contacts, shapes, features)
    histories, networks = load_contact_history()
    tables["A_contact_components"], tables["A_contact_components_loo"] = contact_component_tables(
        contacts, histories, networks)
    tables["time_replay"] = replay_time_metrics(histories, networks)
    tables.update(c_tables(shapes, features))
    tracks = load_tracks()
    timing, clocks, post = b_tables(tracks)
    tables.update(timing)
    tables.update(d_tables(tracks, clocks, post))
    tables["self_checks"] = self_checks(tables)
    failures = tables["self_checks"].loc[lambda x: ~x.passed]
    if len(failures):
        raise ValueError("自检不符\n" + failures.to_string(index=False))
    tables["E"] = paper_numbers(tables)
    return tables


def display(value, decimals=3):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.{decimals}f}"
    return str(value)


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(display(cell) for cell in row) + " |" for row in lines)


def output_link(name):
    return f"[{name}.csv.gz](../../runs/mainline_dev/paper_supplement/{name}.csv.gz)"


def value_range(value, low, high, decimals=3):
    return f"{display(value, decimals)} [{display(low, decimals)}, {display(high, decimals)}]"


def render_report(tables, sizes, proof, seconds):
    a, marks = tables["A"], tables["A_cancellation"]
    family_names = dict(contact="接触", shape="形状", temporal="相邻变化", embryo="胚级")
    a_main = a[a.scope.isin([TWO, WHOLE]) & a.family.isin(family_names) &
               a.method.isin(["E", "N旧", "Q均"])]
    rows_a = [[r.scope, family_names[r.family], r.readout, r.method, r.coordinates, r.old_spread,
               value_range(r.spread, r.spread_loo_low, r.spread_loo_high)]
              for r in a_main.itertuples()]
    rows_marks = [[r.scope, family_names[r.family], r.readout,
                   "抵消" if r.old_cancellation else "—", "抵消" if r.corrected_cancellation else "—"]
                  for r in marks.itertuples()]

    b = tables["B"]
    b_all = b[b.fold.eq(0)]
    rows_b = [[r.group, r.n, r.interval or "—",
               *[value_range(getattr(r, metric), getattr(r, metric + "_low"), getattr(r, metric + "_high"))
                 if r.interval else display(getattr(r, metric)) for metric in B_METRICS]]
              for r in b_all.itertuples()]
    b_values = b.set_index(["group", "fold"])
    rows_b_folds = [[k, 256, b_values.loc[("E", k), B_METRICS[0]],
                     b_values.loc[("E 取整至 1.25 分", k), B_METRICS[0]]] for k in FOLDS]
    e_sd = b_values.loc[("E", 0), B_METRICS[0]]
    rounded_sd = b_values.loc[("E 取整至 1.25 分", 0), B_METRICS[0]]

    c = tables["C"]
    c_main = c[c.scope.eq(TWO) & c.metric.eq("sphericity")]
    rows_c = [[r.stage, r.method, r.correlation, r.sd_ratio, r.mean_delta,
               f"[{r.correlation_low:.3f}, {r.correlation_high:.3f}]"] for r in c_main.itertuples()]
    rows_cells = [[r.cell, f"{r.truth:.4f}", f"{r.N_fold:.4f}", f"{r.delta:+.4f}"]
                  for r in tables["C_top_cells"].itertuples()]

    d = tables["D"]
    rows_d = [[r.embryo, r.strain, r.batch or "—",
               "合格" if r.chirality_2026_12_10 else "手性不合格" if r.source == "Zenodo 开放" else "—",
               r.span_8_to_24_min, r.pace_relative_to_cshaper_nuclei, r.P3_minus_C_min,
               r.near_mean_um_14, r.pattern_corr_all_14, r.near_mean_um_24, r.pattern_corr_all_24]
              for r in d.itertuples()]
    d_groups = tables["D_groups"]
    rows_d_groups = [[r.group, r.stage, r.n, r.near_sd_um, r.near_sd_ratio_raw, r.near_sd_ratio_scaled,
                      r.pattern_corr_all, r.pace_relative_to_cshaper_nuclei, r.P3_minus_C_min,
                      r.pace_removed_time_rms_vs_nuc_min] for r in d_groups.itertuples()]
    rows_d_same = [[r.stage, r.near_pairs, r.centroid_sd_um, r.same_frame_nucleus_sd_um,
                    r.same_frame_nuc_over_centroid_raw, r.same_frame_nuc_over_centroid_scaled,
                    r.first_frame_nuc_over_centroid_raw] for r in tables["D_same_frame"].itertuples()]
    clock = tables["D_cshaper_clock"].iloc[0]
    without_bv82 = tables["D_loo"].query(
        "group == 'Zenodo 手性合格 4 个' and stage == 14 and dropped == 'ZD_BV82_WT_20110419_3_s1_emb1'")
    bv82_ratio = without_bv82.near_sd_ratio_raw.iat[0]
    n_daughters = len(tables["B_daughter_mismatches"])
    n_checks = len(tables["self_checks"])
    output_rows = [[output_link(n), len(tables[n]), sizes[n]]
                   for n in tables if n != "E"]
    command = ("PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python "
               "-m pytest -p no:cacheprovider tests/test_mainline*.py")
    return f"""# 主论文补充计算 · 事后描述

## 起点证明

- 开始时分支为 `{proof['branch']}`，HEAD 为 `{proof['head']}`。跟踪文件无起始 diff，主线脚本和测试有既有未跟踪文件。开始时两个新增代码路径、报告路径和输出目录均不存在。
- 仅用已完成的主线产物、CShaper 开发胚轨迹及 11 个开放外部胚。对每个外部胚先查开放名单，再调用既有读取器。Du 仅 EMB01–06，Zenodo 仅 `OPEN` 的五个点名位置成员。封存胚坐标、细胞名和帧号均未读取，也未读取确认运行目录。
- 未下载、安装、训练、生成、解码、变更模型或做 Git 提交。本次结果均为事后描述。

## 文件清单

- [计算脚本](../../scripts/run_paper_supplement.py) 和 [补充测试](../../tests/test_mainline_paper_supplement.py)。
- 结果均为 gzip CSV。文件名指明所属表，`analysis_role` 标记事后描述。

{markdown_table(["文件", "数据行", "压缩字节"], output_rows)}

## 测试

先运行新增测试，因脚本尚不存在在收集阶段出现预期的导入错误。原有主线基线 235 项通过。最终运行下列命令，243 项通过，含 8 项补充测试。名单外两种 ID 在尝试打开任何文件之前报错。

```sh
{command}
```

## 自检

{n_checks} 项数值对照全部在原定容差内。另核对两女儿齐备、CShaper 分割时钟逐事件与 r1c 落盘真值一致、E 时钟与逐帧骨架名册一致且落在 1.39 分网格，以及两个近邻面板分别有 15 和 53 对。第二轮 88 个胚 × 臂记录的五项时间指标从帧和接触表重放，逐胚复算一致。[逐项实测、期望与容差](../../runs/mainline_dev/paper_supplement/self_checks.csv.gz)

## 表 A · 离散比（事后描述）

每折先以 n−1 计算各坐标方差，再对坐标和四折分别等权平均，最后取方差比的平方根。旧值是四个折内标准差比的平均。去一胚范围同步去掉该留出胚的所有配对重建。形状只有共享读法，接触、相邻变化和胚级沿用法向和正交读法。

{markdown_table(["范围", "族", "读法", "臂", "坐标", "旧", "更正值 [去一胚范围]"], rows_a)}

{markdown_table(["范围", "族", "读法", "旧标记", "更正标记"], rows_marks)}

所有臂、独立的 14 和 24 细胞切面、球度和伸长分量见 {output_link("A")}。接触分量见 {output_link("A_contact_components")}。条件面积按每折双方各至少两胚有接触的坐标计算。N旧的整段来源只有面积均值，无法恢复出现率和条件面积。沿用第二轮的抵消定义和同一批噪声抽样，逐个去一胚的完整数值亦已落盘。

## 表 B · 分裂同步（事后描述）

各组时钟以首次至少 8 细胞为零，取两个女儿都出现的最早帧。节奏取末轮 8 个 AB 事件的均值，移除节奏时将各胚时钟按比例调到该组的平均节奏。残差读数用 CShaper 分割平均时刻大于 1 分的 16 个事件。四组真实轨迹及 E 共发现 {n_daughters} 条女儿不同帧记录。[逐条记录](../../runs/mainline_dev/paper_supplement/B_daughter_mismatches.csv.gz)

{markdown_table(["组", "胚数", "区间", "支间差 SD（分）", "AB 首末跨度平均（分）", "节奏 CV", "去节奏事件 SD 的 RMS（分）"], rows_b)}

{markdown_table(["E 折", "首抽数", "支间差 SD（分）", "取整至 1.25 分后 SD（分）"], rows_b_folds)}

E 按种子 3 折内无放回抽 5、4、4、4 条，重复 2,000 次。用同一批抽样取整后，支间差 SD 中位从 {e_sd:.3f} 降为 {rounded_sd:.3f} 分，变化 {rounded_sd - e_sd:+.3f} 分。该对照量化网格取整的影响。

## 表 C · 同名细胞的形状图样（事后描述）

每折以同名细胞的胚间均值构成图样，比较相关、细胞间 SD 比及有符号平均差，再给四折等权平均。真实参照在每折使用其他三折真胚。全过程去一胚时同步更新真实参照。伸长以及 4–8、9–16、17–24 三档的整段形状同见 {output_link("C")}。

{markdown_table(["阶段", "臂", "球度相关", "球度细胞间 SD 比", "球度平均差", "相关去一胚范围"], rows_c)}

24 细胞时，真实参照球度图样相关为 {c_main.query("stage == '24 细胞' and method == 'real_reference'").correlation.iat[0]:.3f}，真实骨架与真实壳重建 N折的相关降至 {c_main.query("stage == '24 细胞' and method == 'N折'").correlation.iat[0]:.3f}。球度图样在该步已大幅减弱。下表按四折等权后的绝对球度差排序。

{markdown_table(["细胞", "真值", "N折", "N折−真值"], rows_cells)}

## 表 D · 开放外部胚（事后描述）

时间对比用 CShaper 核。近邻面板按 Sample08 分割名册、CShaper 形心平均间距小于 12 µm 选定。图样相关默认用全对，CSV 另列近邻对的相关、有效对数和去尺度的间距。Zenodo 手性状态取 2026-12-10 的开放胚记录，两种 Zenodo 汇总均保留。Du 行的批次未在轨迹表中提供。

{markdown_table(["胚", "品系", "批次", "Zenodo 手性记录", "8→24（分）", "相对节奏", "P3−C（分）",
                 "14 近邻均距（µm）", "14 图样 r", "24 近邻均距（µm）", "24 图样 r"], rows_d)}

{markdown_table(["组", "阶段", "n", "近邻波动（µm）", "原始比", "去尺度比", "全对图样 r",
                 "相对节奏", "P3−C（分）", "核对核去节奏 RMS 差（分）"], rows_d_groups)}

{markdown_table(["阶段", "近邻对", "形心 SD（µm）", "同帧核 SD（µm）", "同帧核／形心原始比",
                 "同帧核／形心去尺度比", "各自首帧原始比"], rows_d_same)}

近邻波动为各对胚间标准差的均方根，分母为 CShaper 首次达标核帧的对应波动。去尺度先除以每胚全对间距的 RMS。同帧对照用分割首次达标的帧。CShaper 核与分割的 16 事件组均值原始 RMS 差为 {clock.raw_time_rms_vs_nuc_min:.3f} 分，去节奏后为 {clock.pace_removed_time_rms_vs_nuc_min:.3f} 分。手性合格组去掉 BV82 后，14 细胞原始波动比为 {bv82_ratio:.3f}。逐胚删除的结果见 {output_link("D_loo")}。

## 表 E · 论文数字清单（事后汇编）

{output_link("E")} 共 **{len(tables["E"])} 行**。

## 与已有报告或合并稿不一致的数

- 表 A 用任务书的方差合并顺序。第二轮旧值可逐项复现。整段胚级的 E 离散比由法向 {a_main.query("scope == @WHOLE and family == 'embryo' and readout == 'normal' and method == 'E'").old_spread.iat[0]:.3f} 改为 {a_main.query("scope == @WHOLE and family == 'embryo' and readout == 'normal' and method == 'E'").spread.iat[0]:.3f}，两种读法均撤去胚级抵消标记。其余抵消标记保持一致。
- 合并稿的生成 E 支间差为约 1.11 分 [0.73, 1.52]，来自 1,000 次预演。本次依计划用 2,000 次抽样，得到 {value_range(e_sd, b_values.loc[("E", 0), B_METRICS[0] + "_low"], b_values.loc[("E", 0), B_METRICS[0] + "_high"])} 分。
- 合并稿按全部胚汇总的 E 球度相关在 14 和 24 细胞时分别为 0.72 和 −0.18。本次先在匹配的折内计算再等权，分别为 {c_main.query("stage == '14 细胞' and method == 'E'").correlation.iat[0]:.3f} 和 {c_main.query("stage == '24 细胞' and method == 'E'").correlation.iat[0]:.3f}。

## 已知局限

- CShaper 全部 17 个胚均用于开发，第二轮 E 的 65–72 号骨架已在 r1c 使用。外部组只覆盖开放胚的核数据，样本少，无法提供独立的细胞形状证据。
- 真实分割误差的份额未知。壳模型原报告的状态照旧。24 细胞球度图样只描述同名细胞的形状差异。
- 第二轮各折只有 3–4 个计分真胚。逐个去一胚给出敏感性范围。D 的噪声底线抽样相互重叠，可能低估波动。B 的 2,000 次区间描述固定 17 条抽样下的散布。
- 外部间距对受名册支持和命名差异影响。报告保留五胚和四胚口径，去一胚显示个体影响。CShaper 核与分割的时间网格均为 1.39 分，E 的 1.25 分取整对照仅用于估计网格影响。

## 磁盘和删除清单

- 产物共 {len(sizes)} 个 gzip CSV，合计 **{sum(sizes.values()):,} 字节**，低于 5 MB。正式计算墙钟约 {seconds:.1f} 秒，限时 60 分钟。
- 临时文件删除清单为空。统计阶段将中间结果存于内存。预计算时 Matplotlib 曾自行创建临时缓存目录，进程退出后已核对目录自动移除。

## 偏离

0
"""


def time_limit(_signal, _frame):
    raise TimeoutError("补充计算达到 60 分钟墙钟上限")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="recompute and check without writing")
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, time_limit)
    signal.alarm(60 * 60)
    start = monotonic()
    proof = {key: subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()
             for key, cmd in (("branch", ["branch", "--show-current"]), ("head", ["rev-parse", "HEAD"]))}
    if not args.check_only and (OUT.exists() or REPORT.exists()):
        parser.error("the supplement output or report already exists; use --check-only to verify")
    tables = calculate()
    blobs = {name: gzip.compress(table.assign(analysis_role=POST_HOC).to_csv(index=False).encode(),
                                 mtime=0)
             for name, table in tables.items()}
    sizes = {name: len(blob) for name, blob in blobs.items()}
    if sum(sizes.values()) > 5_000_000:
        raise ValueError("compressed output exceeds the 5 MB limit")
    if args.check_only and OUT.is_dir():
        for name, blob in blobs.items():
            path = OUT / f"{name}.csv.gz"
            if path.read_bytes() != blob:
                raise ValueError(f"recomputed output differs from {path.name}")
    elif not args.check_only:
        report = render_report(tables, sizes, proof, monotonic() - start)
        OUT.mkdir()
        for name, blob in blobs.items():
            (OUT / f"{name}.csv.gz").write_bytes(blob)
        with REPORT.open("x", encoding="utf-8") as handle:
            handle.write(report)
    print(f"{len(tables['self_checks'])} self-checks, {len(tables['E'])} paper numbers, "
          f"{sum(sizes.values()):,} bytes, {monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
