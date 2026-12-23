"""Frozen CPM settings, seamless start evidence and gates on the new scales."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

from . import cpm_eval as original, r2_phase1, seamless
from . import exam_a_arms as arms
from .exam_a_collection import DT

MEASURES = original.MEASURES
BANDS = original.BANDS
SETTINGS = original.SETTINGS
ARMS = original.ARMS
SEEDS = original.SEEDS
SHORT = original.CHECKPOINTS
LONG = SHORT + (1000, 3000)
ANCHOR_UM = .9419558668
PHASES = ("baseline", "repeat", "parameters", "distance")


@dataclass(frozen=True)
class Task:
    setting: str
    arm: str
    seed: int
    variant: str
    distance_um: float
    checkpoints: tuple[int, ...]


def select_distance(rows):
    """Take the 95th percentile of the equal-frame, noncavity positive-width distribution."""
    membrane = rows[(rows.gap_voxels > 0) & (rows.noncavity_faces > 0)].copy()
    frame_keys = ["embryo", "frame"]
    n_frames = rows[frame_keys].drop_duplicates().shape[0]
    if membrane[frame_keys].drop_duplicates().shape[0] != n_frames or not n_frames:
        raise ValueError("each calibration frame needs noncavity rays with positive width")
    membrane["weight"] = membrane.noncavity_faces / membrane.groupby(frame_keys).noncavity_faces.transform("sum")
    distribution = membrane.groupby("gap_voxels").weight.sum().sort_index() / n_frames
    q95 = int(distribution.cumsum().index[np.searchsorted(distribution.cumsum(), .95)])
    cutoff = min(2, (q95 + 1) // 2)
    return dict(q95_gap_voxels=q95, primary_um=cutoff * arms.GRID, n_frames=n_frames,
                measured_coverage=float(distribution[distribution.index <= 2 * cutoff].sum()))


def tasks_for(phase, d_um, *, ten_mcs=None):
    if phase == "repeat":
        return (Task("base", "uniform", SEEDS[0], "primary", d_um, LONG),)
    if phase == "baseline":
        schedule = [("base", "primary", d_um, LONG)]
    elif phase == "parameters":
        schedule = [(key, "primary", d_um, SHORT) for key in SETTINGS if key != "base"]
    elif phase == "distance":
        schedule = [("base", "d_low", .5*d_um, SHORT), ("base", "d_high", 1.5*d_um, SHORT)]
    elif phase == "time10" and ten_mcs and ten_mcs > 0:
        schedule = [("base", "primary", d_um, (ten_mcs,))]
    else:
        raise ValueError(f"unknown or incomplete CPM phase {phase}")
    return tuple(Task(setting, arm, seed, variant, d, checkpoints)
                 for setting, variant, d, checkpoints in schedule for arm in ARMS for seed in SEEDS)


def compare(key, reference, other, names, scales):
    result, _, _ = r2_phase1.compare_reads(reference, other, names)
    normalized = {f"{k}_times": result[k] / scales[k] if result[k] is not None else None for k in MEASURES}
    complete = (all(result[k] == len(names) for k in ("n_common", "n_volume", "n_sphericity", "n_elongation"))
                and all(value is not None and np.isfinite(value) for value in normalized.values()))
    volume_ok = complete and result["median_cell_volume"] <= .03 and result["max_cell_volume"] <= .08
    shapes = complete and all(normalized[f"{k}_times"] <= 1. for k in MEASURES[2:])
    strict = shapes and all(normalized[f"{k}_times"] <= 1. for k in MEASURES[:2])
    stable = volume_ok and (strict if key["arm"] == "uniform" else shapes)
    return key | result | normalized | dict(complete=complete, volume_ok=volume_ok, stable_core=stable,
                                            stable_strict=volume_ok and strict)


def summarize(rows, scales):
    identifiers = ["phase", "variant", "setting", "mcs", "band", "comparison", "arm"]
    per_embryo = rows.groupby(identifiers + ["embryo"])[list(MEASURES)].median()
    center = per_embryo.groupby(level=identifiers).median()
    checks = rows.groupby(identifiers).agg(
        n_frames=("embryo", "nunique"), n_pairs=("seed", "size"), complete=("complete", "all"),
        volume_ok=("volume_ok", "all"), stable_core=("stable_core", "all"), stable_strict=("stable_strict", "all"),
        worst_cell_volume=("max_cell_volume", "max"))
    maxima = rows.groupby(identifiers)[list(MEASURES)].max().add_suffix("_max")
    result = center.join(checks).join(maxima).reset_index()
    for m, scale in scales.items():
        result[f"{m}_times"] = result[m] / scale
    return result


def gates(summary):
    records = []
    expected = {("uniform", band) for band in BANDS} | {("differentiated", band) for band in BANDS}
    for (phase, variant, setting), group in summary.groupby(["phase", "variant", "setting"]):
        stable = strict = True
        for mcs, at_time in group.groupby("mcs", sort=True):
            drift = at_time[at_time.comparison.eq("drift")]
            noise = at_time[at_time.comparison.eq("jitter")]
            response = at_time[at_time.comparison.eq("adhesion")]

            def full_arms(data):
                return (set(zip(data.arm, data.band, strict=True)) == expected
                        and data.n_frames.eq(3).all() and data.n_pairs.eq(9).all() and data.complete.all())

            stable = stable and full_arms(drift) and drift.stable_core.all()
            strict = strict and full_arms(drift) and drift.stable_strict.all()
            jitter = full_arms(noise) and all(noise[f"{k}_times"].le(.5).all() for k in MEASURES)
            signals = []
            for item in response.itertuples():
                current = noise[noise.band.eq(item.band)]
                if item.complete and item.n_pairs == 9 and len(current) == 2 and current.complete.all():
                    for k in MEASURES[:2]:
                        field = f"{k}_times"
                        if getattr(item, field) > max(2., 2 * current[field].max()):
                            signals.append(f"{item.band}/{k}")
            records.append(dict(phase=phase, variant=variant, setting=setting, mcs=mcs,
                                stable=bool(stable), strict_stable=bool(strict), jitter=bool(jitter),
                                sensitivity=bool(signals), eligible=bool(stable and jitter and signals),
                                signal_bands=";".join(signals)))
    return pd.DataFrame(records)


def motion_anchor(motion, anchor=ANCHOR_UM):
    per_embryo = motion.groupby(["mcs", "embryo"]).rms_um.median()
    curve = per_embryo.groupby("mcs").median().sort_index()
    seeds = motion.dropna(subset=["rms_um"]).groupby(["mcs", "embryo"]).seed.nunique()
    support = seeds.eq(3).groupby("mcs").sum().to_dict()
    curve.loc[0] = 0.
    curve = curve.sort_index()
    complete_curve = curve[[mcs for mcs in curve.index if mcs == 0 or support.get(mcs) == 3]]
    crossing = original.calibrate_crossing(complete_curve.index, complete_curve.to_numpy(), anchor)
    rate = crossing / DT if crossing is not None else None
    details = dict(status="anchored" if crossing is not None else "right_censored",
                   crossing_mcs=crossing, mcs_per_min=rate,
                   ten_min_mcs=max(1, round(10 * rate)) if rate is not None else None,
                   last_supported_mcs=int(complete_curve.index[-1]),
                   last_supported_rms_um=float(complete_curve.iloc[-1]), anchor_um=anchor)
    table = curve.rename("simulation_rms_um").reset_index()
    table["n_embryos"] = table.mcs.map(support).fillna(0).astype(int)
    return table, details


def _identity(metadata, task, mcs):
    return metadata | dict(arm=task.arm, setting=task.setting, seed=task.seed, variant=task.variant,
                           distance_um=task.distance_um, mcs=mcs)


def _advance(model, stop_mcs, deadline):
    while model.mcs < stop_mcs and perf_counter() < deadline:
        model.step(min(50, stop_mcs - model.mcs))
    return model.mcs == stop_mcs and perf_counter() < deadline


def case_evidence(raw, dictionary, case, phase, tasks, scales, deadline, prior=None):
    """Advance one case, retain geometry tables, and derive matched comparisons in memory."""
    tables = defaultdict(list)
    metadata = {k: case[k] for k in ("embryo", "band", "frame", "n_cells")} | dict(phase=phase)
    shell = original.tissue_domain(raw)
    snapshots, references, states = {}, {}, {}
    for task in tasks:
        if perf_counter() >= deadline:
            break
        if task.variant not in states:
            filled = seamless.fill_labels(raw, dictionary, shell, task.distance_um)
            dense, decoder = original.encode_labels(filled, dictionary)
            names = tuple(dictionary[int(code)] for code in decoder[1:])
            key = _identity(metadata, task, 0) | dict(setting="start", arm="start", seed=0)
            if phase in ("baseline", "distance"):
                qc, cells = seamless.quality_rows(raw, filled, dictionary, shell)
                tables["fill_qc"].append(key | qc)
                tables["fill_cells"].extend(key | row for row in cells)
                if filled.dtype != raw.dtype or qc["exterior_occupied_after"] or qc["changed_foreground_voxels"]:
                    raise ValueError(f"wrong seamless start for {key}")
                if phase == "baseline" and (qc["disconnected_cells_after"] or not qc["direct_faces_after"]):
                    raise ValueError(f"the primary seamless start failed topology for {key}")
            states[task.variant] = filled, dense, decoder, names
            if phase != "repeat":
                references[task.variant] = original.observe(filled, dictionary, shell, key, tables)
        filled, dense, decoder, names = states[task.variant]
        names_set = set(names)
        j = original.contact_matrix(names, task.arm)
        start = perf_counter()
        cutoff = min(deadline, start + original.MAX_TRIAL_S - 10)
        model = original.CPM(dense, shell, j, *SETTINGS[task.setting], task.seed)
        twin = original.CPM(dense, shell, j, *SETTINGS[task.setting], task.seed) if phase == "repeat" else None
        state = model.labels()
        if filled.dtype != decoder[state].dtype or decoder[state].tobytes() != filled.tobytes():
            raise ValueError(f"0 MCS changed labels for {_identity(metadata, task, 0)}")
        if phase in ("baseline", "distance") and task.arm == "uniform" and task.seed == SEEDS[0]:
            ref = references[task.variant]
            check = arms.read_prediction(decoder[state], dictionary, None)
            row = compare(_identity(metadata, task, 0), ref, check, names_set, scales)
            tables["zero"].append(row | dict(byte_equal=True))
            if not row["complete"] or any(row[m] != 0 for m in MEASURES):
                raise ValueError(f"0 MCS changed measured geometry for {_identity(metadata, task, 0)}")
        ref = references.get(task.variant)
        previous = 0
        for checkpoint in task.checkpoints:
            key = _identity(metadata, task, checkpoint)
            t0 = perf_counter()
            finished = _advance(model, checkpoint, cutoff)
            sim_s = perf_counter() - t0
            if not finished or twin is not None and not _advance(twin, checkpoint, cutoff):
                tables["stops"].append(key | dict(reached_mcs=model.mcs, trial_elapsed_s=perf_counter()-start))
                break
            state = model.labels()
            fingerprint = dict(label_sha256=sha256(state.tobytes()).hexdigest(),
                               attempts=model.attempts, accepted=model.accepted)
            if twin is not None:
                witness = prior[checkpoint]
                tables["repeat"].append(key | fingerprint | dict(
                    byte_equal=twin.labels().tobytes() == state.tobytes(),
                    counters_equal=twin.attempts == model.attempts and twin.accepted == model.accepted,
                    baseline_equal=all(fingerprint[k] == witness[k] for k in fingerprint)))
                read_s = 0.
            else:
                t0 = perf_counter()
                read = original.observe(decoder[state], dictionary, shell, key, tables)
                read_s = perf_counter() - t0
                snapshots[task.variant, task.setting, task.arm, task.seed, checkpoint] = read
                tables["comparisons"].append(compare(key | dict(comparison="drift", seed_other=0),
                                                      ref, read, names_set, scales))
                if phase == "baseline" and case["band"] == 16 and task.arm == "uniform":
                    a,b = (np.array([[x.geometry[name][axis] for axis in "xyz"] for name in names])
                           for x in (ref, read))
                    tables["motion"].append(key | dict(rms_um=original.pair_distance_rms(a,b)))
            tables["timing"].append(key | fingerprint | dict(sim_s=sim_s, read_s=read_s,
                                                               n_steps=checkpoint-previous,
                                                               trial_elapsed_s=perf_counter()-start))
            previous = checkpoint
    signatures = {(t.variant, t.setting, t.distance_um, mcs) for t in tasks for mcs in t.checkpoints}
    for variant, setting, distance, step in sorted(signatures):
        names = set(states[variant][3]) if variant in states else set()
        key = metadata | dict(variant=variant, setting=setting, mcs=step, distance_um=distance)
        for arm in ARMS:
            for a,b in combinations(SEEDS, 2):
                x,y = (snapshots.get((variant, setting, arm, seed, step)) for seed in (a,b))
                if x is not None and y is not None:
                    tables["comparisons"].append(compare(
                        key | dict(arm=arm, seed=a, seed_other=b, comparison="jitter"), x,y,names,scales))
        for seed in SEEDS:
            x,y = (snapshots.get((variant, setting, arm, seed, step)) for arm in ARMS)
            if x is not None and y is not None:
                tables["comparisons"].append(compare(
                    key | dict(arm="paired", seed=seed, seed_other=seed, comparison="adhesion"), x,y,names,scales))
    return tables
