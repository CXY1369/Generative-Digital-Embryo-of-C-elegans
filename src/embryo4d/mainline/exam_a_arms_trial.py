"""Collect held-out Exam A forecasts, endpoint scores, and observational controls."""

from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.io import cshaper
from embryo4d.mainline import exam_a_arms as arms, exam_a_metrics as metrics
from embryo4d.mainline import exam_a_summary as v2
from embryo4d.mainline.contact_study import EMBRYOS
from embryo4d.models import shape_feedback, three_arm

EVIDENCE = "runs/mainline_dev/exam_a_v2/segcell_endpoints/evidence"
XYZ = ["ap", "lr", "dv"]


@dataclass
class Study:
    source: Path
    symbols: dict
    frames: tuple
    clocks: dict
    transforms: dict
    envelopes: dict
    trajectories: pd.DataFrame
    cells: pd.DataFrame
    events: pd.DataFrame
    volumes: pd.DataFrame


def load_study(repo, source):
    derived = repo / "data" / "derived"
    symbols = cshaper.read_name_dictionary(source / "name_dictionary.csv")
    transforms, envelopes, clocks, frames = {}, {}, {}, []
    for embryo in EMBRYOS:
        envelopes[embryo] = json.loads(
            (derived / "m1" / "embryo_envelope" / f"{embryo}.json").read_text()
        )["t0"]
        windows, active, _, snapshots, _, geometry = v2.load_evidence(repo / EVIDENCE / embryo)
        windows = windows[windows.family.eq("10min")]
        start = int(windows.pre.min())
        finish = min(frame for frame, names in active.items() if len(names) >= 50)
        clocks[embryo] = start, finish
        transforms[embryo] = arms.segmentation_axes(embryo, start, geometry[start, arms.GRID])
        for (frame, spacing, gap), (present, areas) in snapshots.items():
            if spacing == arms.GRID and gap == arms.GAP and start <= frame <= finish:
                sites = {name: arms.in_body([item[k] for k in ("x", "y", "z")], transforms[embryo])
                         for name, item in geometry[frame, spacing].items()
                         if name in active[frame] and item["x"] is not None}
                frames.append(arms.TrainingFrame(embryo, frame, len(active[frame]), frame - start,
                                                present & active[frame], areas, sites))

    def table(name, **kwargs):
        data = pd.read_csv(derived / f"{name}.csv", **kwargs)
        if set(data.embryo) != set(EMBRYOS):
            raise ValueError(f"unexpected CShaper cohort in {name}")
        return data

    return Study(source, symbols, tuple(frames), clocks, transforms, envelopes,
                 table("trajectories", usecols=["embryo", "frame", "cell", "t_min", *XYZ]),
                 table("cells"), table("events"),
                 table("seg_centroids", usecols=["embryo", "frame", "cell", "n_voxels"]))


def fit_fold(study, embryo):
    train = tuple(name for name in EMBRYOS if name != embryo)
    tables = [table.loc[table.embryo.isin(train)].copy()
              for table in (study.trajectories, study.cells, study.events, study.volumes)]
    fitted = three_arm.fit_shared(*tables[:3], train, {name: study.envelopes[name] for name in train})
    shares = shape_feedback.share_table(tables[3], tables[2], embryo)
    return fitted, shares


def _named_geometry(geometry, cells):
    return {name: item for name, item in geometry.items() if name in cells}


def _scores(window, active, divisions, snapshots, geometry, predictions, start, finish,
            eligible):
    pre, post = window.pre, window.post
    roots = active[pre]
    gp = {root: {root} for root in roots}
    end_groups = metrics.root_groups(roots, active[post], divisions, post)
    events = tuple(event for event in divisions if pre < event.frame <= post)
    first = arms.Prediction(*snapshots[pre, arms.GRID, arms.GAP], geometry[pre, arms.GRID])
    observed = arms.Prediction(*snapshots[post, arms.GRID, arms.GAP], geometry[post, arms.GRID])
    geometry_sources = [p.geometry for p in predictions.values() if p.geometry is not None]
    observed_nodes = (metrics.covered_roots(gp, first.present)
                      & metrics.covered_roots(end_groups, observed.present))
    common_nodes = observed_nodes.intersection(
        *(metrics.covered_roots(end_groups, p.present) for p in predictions.values())
    )
    # Geometric quantities use the v2 survivor set; end-time daughter volumes are separate.
    survivors = roots & active[post] & first.geometry.keys() & observed.geometry.keys()
    names_by_metric = {
        key: {cell for cell in survivors
              if (key not in ("Ea_depth", "Ep_depth") or cell == key.removesuffix("_depth"))
              and first.geometry[cell][_shape_key(key)] is not None
              and observed.geometry[cell][_shape_key(key)] is not None}
        for key in ("sphericity", "elongation", "Ea_depth", "Ep_depth")
    }
    expected_shapes = {key: len(cells) for key, cells in names_by_metric.items()}
    for key, cells in names_by_metric.items():
        cells.intersection_update(*(set(g) for g in geometry_sources))
        cells.intersection_update(
            {cell for cell in cells if all(g[cell][_shape_key(key)] is not None for g in geometry_sources)}
        )

    dg = arms.daughter_groups(events, active[post], post, ancestry=divisions)
    obs_share = arms.daughter_shares(dg, observed.geometry)
    shares = {key: arms.daughter_shares(dg, p.geometry) for key, p in predictions.items()
              if p.geometry is not None}
    share_keys = set(obs_share).intersection(*(set(s) for s in shares.values()))
    rows, values, edges = [], [], []

    def add(metric, series, kind, value, n, expected, status="ok"):
        rows.append(dict(metric=metric, series=series, kind=kind, value=value,
                         n_units=n, n_observed_units=expected,
                         status=status if value is not None else "empty" if status == "ok" else status))

    def net(series, kind, a, b, nodes):
        # Include zero-to-zero pairs so coverage and the score can be rebuilt independently.
        for pair in combinations(sorted(nodes), 2):
            edges.append(dict(series=series, kind=kind, root_a=pair[0], root_b=pair[1],
                              area_a=a.get(pair, 0.), area_b=b.get(pair, 0.)))
        score = metrics.network_metrics(a, b, nodes)
        for metric in ("jaccard", "neighbor_tv"):
            add(metric, series, kind, score[metric], len(nodes), len(observed_nodes))

    def units(metric, series, kind, a, b, names, expected, signed=False):
        diffs = []
        for name in sorted(names):
            values.append(dict(metric=metric, series=series, kind=kind, unit=name,
                               value_a=a[name], value_b=b[name]))
            diffs.append(a[name] - b[name] if signed else abs(a[name] - b[name]))
        add(metric, series, kind, float(np.mean(diffs)) if diffs else None, len(names), expected)

    def mapped(p, groups, nodes, threshold=arms.THRESHOLD):
        return metrics.mapped_areas(p.areas, groups, nodes, threshold)[0]

    begin_map = mapped(first, gp, common_nodes)
    obs_map = mapped(observed, end_groups, common_nodes)
    net("observed", "change", begin_map, obs_map, common_nodes)
    for arm in arms.ARMS:
        p = predictions.get(arm)
        if p is None:
            for metric in arms.MEASURES:
                status = ("not_run_budget" if arm.startswith("force_") and not eligible
                          else "missing_start" if roots - first.present else "prediction_failed")
                add(metric, arm, "endpoint", None, 0, 0, status=status)
            continue
        predicted = mapped(p, end_groups, common_nodes, 0. if arm == "frequency" else arms.THRESHOLD)
        net(arm, "endpoint", predicted, obs_map, common_nodes)
        net(arm, "change", begin_map, predicted, common_nodes)
        if p.geometry is None:
            for metric in arms.MEASURES[2:]:
                add(metric, arm, "endpoint", None, 0, 0, status="not_applicable")
            continue
        for key, cells in names_by_metric.items():
            feature = _shape_key(key)
            p_value = {name: p.geometry[name][feature] for name in cells}
            q_value = {name: observed.geometry[name][feature] for name in cells}
            start_value = {name: first.geometry[name][feature] for name in cells}
            units(key, arm, "endpoint", p_value, q_value, cells, expected_shapes[key])
            units(key, arm, "change", p_value, start_value, cells, expected_shapes[key])
            if key.endswith("_depth"):
                units(key, arm, "signed_error", p_value, q_value, cells, expected_shapes[key], signed=True)
                units(key, arm, "signed_change", p_value, start_value, cells, expected_shapes[key], signed=True)
        units("daughter_share", arm, "endpoint", shares[arm], obs_share, share_keys, len(obs_share))
        units("daughter_share", arm, "change", shares[arm], dict.fromkeys(share_keys, .5),
              share_keys, len(obs_share))

    for key, cells in names_by_metric.items():
        field = _shape_key(key)
        q_value = {name: observed.geometry[name][field] for name in cells}
        p_value = {name: first.geometry[name][field] for name in cells}
        units(key, "observed", "change", q_value, p_value, cells, expected_shapes[key])
        if key.endswith("_depth"):
            units(key, "observed", "signed_change", q_value, p_value, cells, expected_shapes[key], signed=True)
    units("daughter_share", "observed", "change", obs_share, dict.fromkeys(share_keys, .5),
          share_keys, len(obs_share))

    for threshold in (1, 4):
        net(f"threshold_{threshold}", "reference", obs_map,
            mapped(observed, end_groups, common_nodes, threshold), common_nodes)
    for shift, series in ((-1, "shift_minus"), (1, "shift_plus")):
        shifted = post + shift
        if not start <= shifted <= finish:
            continue
        s = snapshots.get((shifted, arms.GRID, arms.GAP))
        if s is None:
            continue
        alternative = arms.Prediction(*s, geometry[shifted, arms.GRID])
        groups = metrics.root_groups(roots, active[shifted], divisions, shifted)
        matched = common_nodes & metrics.covered_roots(groups, alternative.present)
        net(series, "reference", mapped(observed, end_groups, matched),
            mapped(alternative, groups, matched), matched)
        for key, cells in names_by_metric.items():
            feature = _shape_key(key)
            q_value = {name: observed.geometry[name][feature] for name in cells}
            alt_value = {name: alternative.geometry[name][feature] for name in cells & active[shifted]
                         if name in alternative.geometry and alternative.geometry[name][feature] is not None}
            units(key, series, "reference", q_value, alt_value, alt_value.keys(), expected_shapes[key])
        alt_groups = arms.daughter_groups(events, active[shifted], shifted, ancestry=divisions)
        alt_shares = arms.daughter_shares(alt_groups, alternative.geometry)
        units("daughter_share", series, "reference", obs_share, alt_shares,
              share_keys & alt_shares.keys(), len(obs_share))
    return rows, values, edges, dict(n_obs_roots=len(observed_nodes), n_common_roots=len(common_nodes),
                                     n_scorable_divisions=len(obs_share), n_common_divisions=len(share_keys))


def _shape_key(metric):
    return "depth" if metric.endswith("_depth") else metric


def compare_paths(window, active, divisions, snapshots, stat):
    rows = []
    for mode in ("mapped", "survivors"):
        args = (mode, active[window.pre], active, divisions, snapshots, stat, window.pre, window.post)
        seg = v2._network(*args, v2.Variant("reference", "reference"))
        alternative = v2._network(*args, v2.Variant("stat", "path"))
        reference = seg.score(seg.nodes)["jaccard"] if seg is not None else None
        value = alternative.score(seg.nodes)["jaccard"] if seg is not None and alternative is not None else None
        diff = value - reference if value is not None and reference is not None else None
        rows.append(dict(mode=mode, stat=value, segcell=reference, difference=diff,
                         abs_difference=abs(diff) if diff is not None else None,
                         n_roots=len(seg.nodes) if seg is not None else 0))
    return rows


def run_embryo(study, repo, embryo, run_r1):
    started = perf_counter()
    output = {key: [] for key in ("window_scores", "geometry_units", "mapped_edges", "paths",
                                 "coverage", "forecast_diagnostics", "lookup_support", "folds", "body_axes")}
    plans, active, divisions, snapshots, stat, geometry = v2.load_evidence(repo / EVIDENCE / embryo)
    start, finish = study.clocks[embryo]
    fitted, shares = fit_fold(study, embryo)
    output["folds"].append(dict(embryo=embryo, train_embryos=";".join(fitted.train_embryos),
                                k_rep=fitted.k_rep, k_adh=fitted.k_adh, fit_seconds=perf_counter()-started,
                                r1_scheduled=run_r1))
    tx = study.transforms[embryo]
    output["body_axes"].append(dict(embryo=embryo, frame=start, origin_um=json.dumps(tx["origin_um"].tolist()),
                                    seg_to_body=json.dumps(tx["rotation_seg_to_body"].tolist())))
    windows = plans[plans.family.eq("10min")]
    events = [(int(row.birth_frame), row.mother, row.daughter_1, row.daughter_2, row.letter_axis)
              for row in study.events.loc[study.events.embryo.eq(embryo),
                                          ["birth_frame", "mother", "daughter_1", "daughter_2",
                                           "letter_axis"]].itertuples(index=False)]
    events.sort()
    files = cshaper.list_segcell_files(study.source, embryo)
    initial_raw = cshaper.read_segcell_labels(files[start])
    depth_shell = metrics.initial_shells(initial_raw, (arms.GRID,))[arms.GRID]
    codes = {name: code for code, name in study.symbols.items()}
    for row in windows.itertuples():
        window = metrics.Window(row.family, row.index, row.pre, row.post)
        base = dict(embryo=embryo, window=row.index, pre=row.pre, post=row.post,
                    pre_cells=row.pre_cells, post_cells=row.post_cells)
        end_names = active[row.post]
        frequency, support, exact = arms.contact_lookup(study.frames, embryo, end_names, len(end_names),
                                                       row.post - start)
        output["lookup_support"].extend(
            base | dict(cell_a=pair[0], cell_b=pair[1], area=frequency.get(pair, (0., 0.))[0],
                        frequency=frequency.get(pair, (0., 0.))[1], n_train=support.get(pair, 0),
                        n_exact_stage=exact.get(pair, 0))
            for pair in combinations(sorted(end_names), 2)
        )
        predictions = {"frequency": arms.Prediction(
            end_names, {pair: values[0] for pair, values in frequency.items() if values[0] > 0}, None
        )}
        missing_start = active[row.pre] - snapshots[row.pre, arms.GRID, arms.GAP][0]
        diagnostic = []
        if not missing_start:
            raw = initial_raw if row.pre == start else cshaper.read_segcell_labels(files[row.pre])
            geom_predictions, diagnostic = arms.predict_geometry(
                embryo, window, start, active, events, raw, depth_shell, study.transforms[embryo],
                codes, study.frames, fitted, shares, run_r1
            )
            predictions.update(geom_predictions)
        output["forecast_diagnostics"].extend(base | details for details in diagnostic)
        scores, units, edges, coverage = _scores(
            window, active, divisions, snapshots, geometry, predictions, start, finish, run_r1
        )
        for name, rows in (("window_scores", scores), ("geometry_units", units),
                           ("mapped_edges", edges), ("paths", compare_paths(window, active, divisions, snapshots, stat))):
            output[name].extend(base | details for details in rows)
        output["coverage"].append(base | coverage | dict(
            missing_start=";".join(sorted(missing_start)), n_missing_start=len(missing_start),
            n_predicted_geometry=len(predictions) - 1, n_divisions=row.n_divisions,
            arms=";".join(predictions),
        ))
    seconds = perf_counter() - started
    r1_seconds = sum(row["seconds"] for row in output["forecast_diagnostics"]
                     if row["arm"] in ("force_on", "force_off"))
    output["folds"][0].update(seconds=seconds, r1_seconds=r1_seconds)
    print(f"{embryo}: {len(windows)} windows, {seconds:.1f}s elapsed, {r1_seconds:.1f}s R1 arms",
          flush=True)
    return output
