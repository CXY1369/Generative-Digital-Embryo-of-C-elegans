"""CPM development inputs, evidence and preregistered Exam A gates."""

from collections import defaultdict
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial.distance import pdist

from embryo4d.geometry.power_formal import filled_domain
from . import exam_a_arms as arms, r2_phase1
from .cpm import CPM

MEASURES = r2_phase1.MEASURES
SCALES = dict(zip(MEASURES, (.0537, .0293, .0077, .0453, .0030), strict=True))
ARMS = ("uniform", "differentiated")
SETTINGS = {"base": (.5, 80.), "T_0.3": (.15, 80.), "T_3": (1.5, 80.),
            "kappa_0.3": (.5, 24.), "kappa_3": (.5, 240.)}
SEEDS = (2026122001, 2026122002, 2026122003)
CHECKPOINTS = (1, 3, 10, 30, 100, 300)
BANDS = (4, 8, 16, 50)
MAX_TRIAL_S = 20 * 60


def encode_labels(raw, dictionary):
    """Use sorted lineage names as internal IDs and preserve the original integer type."""
    ids = np.asarray([0, *sorted(dictionary, key=dictionary.get)], dtype=raw.dtype)
    if not np.array_equal(np.flatnonzero(np.bincount(raw.ravel())), np.sort(ids)):
        # Background can be absent for a valid solid ROI.
        if set(np.flatnonzero(np.bincount(raw.ravel()))) - {0} != set(dictionary):
            raise ValueError("raw label roster differs from the locked lineage roster")
    encoder = np.zeros(int(ids.max()) + 1, dtype=np.uint8 if len(ids) <= 256 else np.int32)
    encoder[ids] = np.arange(len(ids), dtype=encoder.dtype)
    return encoder[raw], ids


def tissue_domain(raw):
    """Fixed hard domain using the Exam A one-micron shell construction."""
    filled = ndimage.binary_fill_holes(filled_domain(raw))
    return ndimage.distance_transform_edt(~filled, sampling=arms.GRID) <= 1.


def contact_matrix(names, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown CPM arm: {arm}")
    size = len(names) + 1
    contact = np.ones((size, size), dtype=float)
    if arm == "differentiated" and len(names) >= 2:
        ab = np.array([name.startswith("AB") for name in names])
        across = ab[:, None] != ab
        p_across = across[np.triu_indices(len(names), 1)].mean()
        contact[1:, 1:] += .8 * (across - p_across)
    contact[0, :] = contact[:, 0] = 1.5
    np.fill_diagonal(contact, 0.)
    return contact


def pair_distance_rms(before, after):
    displacement = pdist(after) - pdist(before)
    return float(np.sqrt(np.mean(displacement**2))) if len(displacement) else None


def calibrate_crossing(checkpoints, motion, anchor):
    """Return the interpolated first crossing or None if the curve is right-censored."""
    for i, current in enumerate(motion):
        if current >= anchor:
            if i == 0:
                return float(checkpoints[i])
            prev = motion[i - 1]
            dt = checkpoints[i] - checkpoints[i - 1]
            return checkpoints[i - 1] + dt * (anchor - prev) / (current - prev)
    return None


def observe(labels, dictionary, domain, key, tables):
    read = arms.read_prediction(labels, dictionary, None)
    for code, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None or code not in dictionary:
            continue
        name = dictionary[code]
        cc, n_components = ndimage.label(labels[box] == code)
        counts = np.bincount(cc.ravel())[1:]
        fragment_fraction = 1. - counts.max() / counts.sum()
        row = read.geometry[name]
        tables["cells"].append(key | dict(cell=name, n_components=n_components,
                                           fragment_fraction=fragment_fraction, **row))
    tables["edges"].extend(key | dict(cell_a=a, cell_b=b, area_um2=area)
                           for (a, b), area in sorted(read.areas.items()))
    tables["lattice"].append(key | dict(occupied=int(np.count_nonzero(labels)),
                                         exterior_occupied=int(np.count_nonzero(labels[~domain])),
                                         n_present=len(read.present)))
    return read


def comparison(key, reference, other, names):
    result, _, _ = r2_phase1.compare_reads(reference, other, names)
    complete = (all(result[k] == len(names) for k in ("n_common", "n_volume", "n_sphericity", "n_elongation"))
                and all(result[metric] is not None and np.isfinite(result[metric]) for metric in MEASURES))
    volume_ok = (complete and result["median_cell_volume"] <= .03 and result["max_cell_volume"] <= .08)
    shape_ok = complete and all(result[k] <= SCALES[k] for k in MEASURES[2:])
    strict = shape_ok and all(result[k] <= SCALES[k] for k in MEASURES[:2])
    stable = volume_ok and (strict if key["arm"] == "uniform" else shape_ok)
    return key | result | dict(complete=complete, volume_ok=volume_ok, stable_core=stable,
                               stable_strict=volume_ok and strict,
                               **{f"{k}_times": result[k] / SCALES[k] if result[k] is not None else None
                                  for k in MEASURES})


def case_evidence(raw, dictionary, case, checkpoints, deadline):
    tables = defaultdict(list)
    dense, decoder = encode_labels(raw, dictionary)
    domain = tissue_domain(raw)
    names = tuple(dictionary[int(i)] for i in decoder[1:])
    roster = set(names)
    key = {k: case[k] for k in ("embryo", "band", "frame", "n_cells")}
    raw_key = key | dict(setting="start", arm="raw", seed=0, mcs=0)
    ref = observe(raw, dictionary, domain, raw_key, tables)
    dense0 = CPM(dense, domain, contact_matrix(names, "uniform"), *SETTINGS["base"], SEEDS[0]).labels()
    start = decoder[dense0]
    unchanged = (start.dtype == raw.dtype and np.array_equal(raw, start))
    zero_read = arms.read_prediction(start, dictionary, None)
    zero = comparison(raw_key | dict(comparison="zero", seed_other=0), ref, zero_read, roster)
    tables["zero"].append(zero | dict(byte_equal=unchanged, allowed_sites=int(domain.sum()),
                                     roi_sites=raw.size))
    if not unchanged or not zero["complete"] or any(zero[m] != 0 for m in MEASURES):
        raise ValueError(f"0 MCS failed for {key}")
    origin = np.array([[ref.geometry[name][a] for a in "xyz"] for name in names])
    snapshots = {}
    for setting, (temperature, strength) in SETTINGS.items():
        for arm in ARMS:
            contact = contact_matrix(names, arm)
            for seed in SEEDS:
                trial = key | dict(setting=setting, arm=arm, seed=seed)
                start_time = perf_counter()
                cutoff = min(deadline, start_time + MAX_TRIAL_S)
                model = CPM(dense, domain, contact, temperature, strength, seed)
                repeat = setting == "base" and arm == "uniform" and seed == SEEDS[0]
                twin = CPM(dense, domain, contact, temperature, strength, seed) if repeat else None
                previous = 0
                for step in checkpoints:
                    if perf_counter() >= cutoff:
                        raise TimeoutError(f"CPM runtime budget reached for {trial} at {previous} MCS")
                    model_start = perf_counter()
                    model.step(step - previous)
                    sim_seconds = perf_counter() - model_start
                    checkpoint = trial | dict(mcs=step)
                    now = model.labels()
                    if twin is not None:
                        twin.step(step - previous)
                        same = now.dtype == dense.dtype and np.array_equal(twin.labels(), now)
                        counters = twin.attempts == model.attempts and twin.accepted == model.accepted
                        tables["repeat"].append(checkpoint | dict(bitwise_equal=same, counters_equal=counters))
                    measure_start = perf_counter()
                    read = observe(decoder[now], dictionary, domain, checkpoint, tables)
                    read_seconds = perf_counter() - measure_start
                    snapshots[setting, arm, seed, step] = read
                    tables["timing"].append(checkpoint | dict(sim_s=sim_seconds, read_s=read_seconds,
                                                               n_steps=step-previous, attempts=model.attempts,
                                                               accepted=model.accepted,
                                                               trial_elapsed_s=perf_counter()-start_time))
                    if setting == "base" and arm == "uniform":
                        centers = np.array([[read.geometry[name][a] for a in "xyz"] for name in names])
                        tables["motion"].append(checkpoint | dict(rms_um=pair_distance_rms(origin, centers)))
                    tables["comparisons"].append(comparison(checkpoint | dict(seed_other=0, comparison="drift"),
                                                            ref, read, roster))
                    previous = step
    for setting in SETTINGS:
        for step in checkpoints:
            for arm in ARMS:
                for a, b in combinations(SEEDS, 2):
                    row = key | dict(setting=setting, arm=arm, seed=a, seed_other=b, mcs=step, comparison="jitter")
                    tables["comparisons"].append(comparison(row, snapshots[setting, arm, a, step],
                                                            snapshots[setting, arm, b, step], roster))
            for seed in SEEDS:
                row = key | dict(setting=setting, arm="paired", seed=seed, seed_other=seed, mcs=step,
                                 comparison="adhesion")
                tables["comparisons"].append(comparison(row, snapshots[setting, "uniform", seed, step],
                                                        snapshots[setting, "differentiated", seed, step], roster))
    return tables


def summarize(comparisons):
    identifiers = ["setting", "mcs", "band", "comparison", "arm"]
    medians = comparisons.groupby(identifiers + ["embryo"])[list(MEASURES)].median()
    center = medians.groupby(level=identifiers).median()
    checks = comparisons.groupby(identifiers).agg(
        n_frames=("embryo", "nunique"), n_pairs=("seed", "size"), complete=("complete", "all"),
        volume_ok=("volume_ok", "all"), stable_core=("stable_core", "all"), stable_strict=("stable_strict", "all"),
        worst_cell_volume=("max_cell_volume", "max"))
    maxima = comparisons.groupby(identifiers)[list(MEASURES)].max().add_suffix("_max")
    return center.join(checks).join(maxima).reset_index().assign(
        **{f"{feature}_times": lambda table, k=feature: table[k] / SCALES[k] for feature in MEASURES})


def gate_rows(summary, bands=BANDS):
    rows = []
    for setting, group in summary.groupby("setting"):
        stable = strict = True
        for mcs, minute in group.groupby("mcs", sort=True):
            available = set(bands) <= set(minute.band)
            drift = minute[minute.comparison.eq("drift")]
            stable = stable and available and len(drift) == 2*len(bands) and drift.stable_core.all()
            strict = strict and available and len(drift) == 2*len(bands) and drift.stable_strict.all()
            noise = minute[minute.comparison.eq("jitter")]
            jitter = (available and len(noise) == 2*len(bands) and noise.complete.all()
                      and all(noise[k].le(.5 * SCALES[k]).all() for k in MEASURES))
            response = []
            for row in minute[minute.comparison.eq("adhesion")].itertuples():
                matched = noise[noise.band.eq(row.band)]
                if row.complete and len(matched) == 2 and matched.complete.all():
                    for k in MEASURES[:2]:
                        if getattr(row, k) > max(2 * SCALES[k], 2 * matched[k].max()):
                            response.append(f"{row.band}/{k}")
            signal = bool(response)
            rows.append(dict(setting=setting, mcs=mcs, stable=bool(stable), strict_stable=bool(strict),
                             jitter=bool(jitter), sensitivity=signal, eligible=bool(stable and jitter and signal),
                             signal_bands=";".join(response)))
    return pd.DataFrame(rows)
