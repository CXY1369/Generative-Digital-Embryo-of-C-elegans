"""Measurements and arrangement model for the CShaper development embryos."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit, logit

from embryo4d.io.cshaper import list_segcell_files, read_segcell_labels

from . import level1, level1b


EMBRYOS = tuple(f"Sample{i:02d}" for i in range(4, 21))
FINE_EMBRYOS = EMBRYOS[::4]
ROOTS = ("ABa", "ABp", "EMS", "P2")
EXCLUDED = {"AB", "P1"}
STAGES = (24, 51, 102, 200)
INGRESS_STAGES = (24, 51, 102, 150, 200)
LINEAGES = ("E", "Ea", "Ep", "P4", "MS", "D", "AB")
XYZ = ["ap", "lr", "dv"]
DT = 1.39
SEED = 20261222
LAMBDAS = (0., .1, .25, .4)
LOO_SAMPLES = 128
SAMPLES = 256
PILOT_SAMPLES = 16
THRESHOLDS = (.05, .10, .15)
INGRESS_GATES = {
    "threshold": .10, "consecutive_frames": 3, "sensitivity": [.05, .15],
    "E_occurrence_102_max_diff": .10,
    "E_median_max_diff_frames": 2, "E_sd_ratio": [.75, 1.33],
    "F_lineages": ["E", "P4", "MS", "D"], "F_stages": list(INGRESS_STAGES),
    "F_mean_max_diff": .05, "F_sd_ratio": [.75, 1.33],
    "P4_MS_D_occurrence_200_max_diff": .15,
    "E_first_min": .95, "P4_before_MS_max_diff": .15, "MS_D_order": None,
}
ARRANGEMENT_GATES = {
    "legal_min": .99, "AB_gap_sd_ratio": [.75, 1.33],
    "stage_mean_max_diff_frames": 2, "stage_sd_ratio": [.75, 1.33],
    "neighbor_sd_ratio": [.80, 1.25], "displacement_ratio": [.90, 1.10],
    "novelty_min": .85, "energy_independent_strictly_lower": True,
    "energy_zero_min_folds_if_positive": 3, "roundtrip_median_max_um": .3,
}
AUDIT_FILES = (
    "roster.json", "cell_events.csv", "replay.json", "position_sources.csv",
    "volume_ledger.csv", "exposure.csv", "ingression.csv", "true_ingression.json",
    "observations.npz", "shells.npz", "audit.json",
)


class Stop(RuntimeError):
    """An explicit task gate stopped the pipeline."""


def json_write(path, obj, *, immutable=False):
    if immutable:
        with path.open("x", encoding="utf-8") as output:
            json.dump(obj, output, indent=2, allow_nan=False)
            output.write("\n")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_tables(derived):
    tables = {}
    for name in ("trajectories", "cells", "events", "seg_centroids"):
        table = pd.read_csv(derived / f"{name}.csv")
        if set(table.embryo) != set(EMBRYOS):
            raise Stop(f"{name}: expected exactly CShaper Sample04–20")
        tables[name] = table
    return tables


def count_stages(table):
    if table.duplicated(["frame", "cell"]).any():
        raise Stop("duplicate nuclear cell/frame")
    count = table.groupby("frame").size()
    zero = int(count[count == 4].index[-1])
    marks = {k: int(count[count >= k].index[0]) for k in (*INGRESS_STAGES, 250)}
    return count, zero, marks


def roster_from_tables(tables, clocks):
    nuclei = tables["trajectories"]
    stop = nuclei.embryo.map({e: h[2][250] for e, h in clocks.items()})
    names = set(nuclei.loc[nuclei.frame < stop, "cell"]) - EXCLUDED
    children = {}
    for row in tables["events"].itertuples():
        pair = tuple(sorted((row.daughter_1, row.daughter_2)))
        if children.setdefault(row.mother, pair) != pair:
            raise Stop(f"conflicting sisters for {row.mother}")
        if len(set(pair) & names) == 1:
            raise Stop(f"only one daughter on roster for {row.mother}")
    return {"names": sorted(names), "children": children}


def replay_frames(initial, divisions, retirements, frames):
    """Advance a whole cohort at each integer observation frame."""
    active = set(initial)
    invalid = []
    for frame in frames:
        batch = divisions.get(frame, ())
        mothers = {mother for mother, *_ in batch}
        daughters = {child for _, *pair in batch for child in pair}
        departed = set(retirements.get(frame, ()))
        problem = (mothers | departed) - active
        duplicate = daughters & active
        if problem or duplicate or len(daughters) != 2 * len(batch) or mothers & departed:
            invalid.append({"frame": frame, "inactive_parents_or_exits": sorted(problem),
                            "already_present_daughters": sorted(duplicate),
                            "simultaneous_mother_and_exit": sorted(mothers & departed)})
        active = (active - mothers - departed) | daughters
        yield frame, sorted(active), invalid
        invalid = []


def audit_events(tables, out):
    nuclei = dict(tuple(tables["trajectories"].groupby("embryo", sort=True)))
    clocks = {e: count_stages(h) for e, h in nuclei.items()}
    roster = roster_from_tables(tables, clocks)
    json_write(out / "roster.json", roster)
    all_rows = []
    replay = {}
    for embryo, h in nuclei.items():
        count, zero, marks = clocks[embryo]
        cells = tables["cells"].query("embryo == @embryo")
        events = tables["events"].query("embryo == @embryo")
        divisions = defaultdict(list)
        retirements = defaultdict(list)
        birth = {}
        split = {}
        inconsistencies = []
        for row in events.itertuples():
            if row.birth_frame != row.mother_end_frame + 1:
                inconsistencies.append(f"{row.mother}: non-adjacent division")
            t = ((row.mother_end_frame + row.birth_frame) / 2 - zero) * DT
            pair = (row.daughter_1, row.daughter_2)
            divisions[row.birth_frame].append((row.mother, *pair))
            split[row.mother] = (row.birth_frame, t)
            for child in pair:
                if child in birth:
                    inconsistencies.append(f"{child}: multiple births")
                birth[child] = (row.birth_frame, t)
        first = int(count.index[0])
        last = int(count.index[-1])
        for row in cells.itertuples():
            if row.cell in birth and birth[row.cell][0] != row.birth_frame:
                inconsistencies.append(f"{row.cell}: conflicting birth frames")
            if row.cell in split and split[row.cell][0] != row.end_frame + 1:
                inconsistencies.append(f"{row.cell}: conflicting end frames")
            if row.end_reason != "divided" and row.end_frame < last:
                retirements[row.end_frame + 1].append(row.cell)
            if row.cell not in roster["names"]:
                continue
            all_rows.append({
                "embryo": embryo, "cell": row.cell, "mother": row.mother,
                "first_visible_frame": row.birth_frame, "last_visible_frame": row.end_frame,
                "birth_frame": birth.get(row.cell, (None, None))[0],
                "birth_min": birth.get(row.cell, (None, None))[1],
                "division_first_daughter_frame": split.get(row.cell, (None, None))[0],
                "division_min": split.get(row.cell, (None, None))[1],
                "recording_end_frame": last if row.end_reason == "recording_end" else None,
                "early_disappearance_frame": row.end_frame + 1 if row.end_reason == "no_daughters" else None,
                "confirmed_death_frame": None, "end_reason": row.end_reason,
            })
        true_names = h.groupby("frame").cell.agg(set).to_dict()
        initial = set(cells.loc[cells.birth_frame == first, "cell"])
        diffs = []
        for frame, observed, issues in replay_frames(initial, divisions, retirements, range(first, last + 1)):
            recorded = true_names.get(frame, set())
            if set(observed) != recorded or issues:
                diffs.append({"frame": frame, "missing": sorted(recorded - set(observed)),
                              "extra": sorted(set(observed) - recorded), "event_errors": issues})
        replay[embryo] = {
            "identical": not (diffs or inconsistencies), "n_frames": last - first + 1,
            "frame_zero": zero, "stage_frames": marks, "different_frames": diffs,
            "inconsistent_events": inconsistencies,
        }
    pd.DataFrame(all_rows).to_csv(out / "cell_events.csv", index=False)
    json_write(out / "replay.json", replay)
    passed = sum(v["identical"] for v in replay.values())
    print(f"Event replay: {passed}/{len(EMBRYOS)} embryos", flush=True)
    if passed != len(EMBRYOS):
        raise Stop(f"event replay failed in {len(EMBRYOS) - passed} embryos")
    return nuclei, clocks, roster


def measured_positions(nuclei, centroids):
    keys = ["frame", "cell"]
    h = nuclei.merge(centroids[keys + XYZ + ["n_voxels"]], on=keys, how="left",
                     suffixes=("", "_seg"), validate="one_to_one").sort_values(keys)
    n = h[XYZ].to_numpy()
    s = h[[f"{name}_seg" for name in XYZ]].to_numpy()
    paired = np.isfinite(s).all(axis=1)
    positions = n.copy()
    source = np.full(len(h), "nucleus", dtype="U12")
    for indices in h.groupby("cell").indices.values():
        use = indices[paired[indices]]
        if len(use):
            delta = s[use] - n[use]
            f = h.frame.to_numpy()
            positions[indices] += np.column_stack([
                np.interp(f[indices], f[use], offset) for offset in delta.T
            ])
            source[indices] = "offset"
            source[use] = "segmentation"
            positions[use] = s[use]
    h[XYZ] = positions
    h["source"] = source
    return h


def ball(radius):
    offsets = np.arange(-radius, radius + 1)
    return sum(v**2 for v in np.ix_(offsets, offsets, offsets)) <= radius**2


def crop_labels(raw, stride=1):
    labels = raw[::stride, ::stride, ::stride]
    occupied = labels > 0
    limits = [np.flatnonzero(occupied.any(axis=tuple(k for k in range(3) if k != j)))
              for j in range(3)]
    if not all(len(v) for v in limits):
        raise Stop("empty segmentation frame")
    origin = np.array([int(v[0]) - 3 for v in limits])
    clipped = np.ascontiguousarray(labels[tuple(slice(v[0], v[-1] + 1) for v in limits)])
    return np.pad(clipped, 3), origin


def close_shell(labels, spacing):
    fg = labels > 0
    connectivity = ndimage.generate_binary_structure(3, 1)
    closed = ndimage.binary_closing(fg, structure=ball(round(.5 / spacing))) | fg
    envelope = ndimage.binary_fill_holes(closed, structure=connectivity)
    return fg, closed, envelope


def lineage_matches(name, lineage):
    if lineage == "E":
        return name.startswith("E") and name != "EMS"
    if lineage == "P4":
        return name in ("P4", "Z2", "Z3")
    return name.startswith(lineage)


def exposure_fractions(labels, foreground, closed, envelope, name_lookup, nuclear):
    """Count voxel faces on lineage unions, keeping lumens in the denominator."""
    gaps = closed & ~foreground
    if gaps.any():
        nearest = ndimage.distance_transform_edt(~foreground, return_distances=False, return_indices=True)
        labels = labels.copy()
        labels[gaps] = labels[tuple(nearest[:, gaps])]
    symbols = np.unique(labels[labels > 0])
    known = {name_lookup[i] for i in symbols if i in name_lookup}
    mapping = np.zeros(max(labels.max() + 1, 1), dtype=np.uint8)
    required = []
    for bit, lineage in enumerate(LINEAGES):
        active = {name for name in nuclear if lineage_matches(name, lineage)}
        required.append(bool(active) and active <= known)
        ids = [i for i in symbols if name_lookup.get(i) in active]
        mapping[ids] |= 1 << bit
    flags = mapping[labels]
    external = 1 << len(LINEAGES)
    flags[~envelope] = external
    counts = np.zeros((256, 256), dtype=np.int64)
    for axis in range(3):
        start = [slice(None)] * 3
        end = start.copy()
        start[axis] = slice(None, -1)
        end[axis] = slice(1, None)
        a, b = flags[tuple(start)], flags[tuple(end)]
        different = a != b
        index = a[different].astype(np.int32) * 256 + b[different]
        counts += np.bincount(index, minlength=256**2).reshape(256, 256)
    counts += counts.T.copy()
    keys = np.arange(256)
    result = {}
    for bit, (lineage, valid) in enumerate(zip(LINEAGES, required, strict=True)):
        inside = (keys & (1 << bit)) != 0
        area = counts[np.ix_(inside, ~inside)].sum()
        result[lineage] = float(counts[inside, external].sum() / area) if valid and area else None
    return result


def first_persistent(frames, values, threshold, run=3):
    """Return the first run of consecutive, measurable, qualifying frames."""
    length = 0
    previous = None
    for frame, value in zip(frames, values, strict=True):
        if np.isfinite(value) and value <= threshold:
            length = length + 1 if previous == frame - 1 else 1
            if length == run:
                return int(frame - run + 1)
        else:
            length = 0
        previous = frame
    return None


def shell_geometry(envelope, grid_origin, rotation, raw_origin, step):
    """Obtain a centered radial profile and axis ratios in body coordinates."""
    center_vox = np.asarray(ndimage.center_of_mass(envelope))
    center_raw = (center_vox + grid_origin) * step
    center = (center_raw - raw_origin) @ rotation.T
    boundary = envelope & ~ndimage.binary_erosion(envelope)
    body = (np.argwhere(boundary) - center_vox) * step @ rotation.T
    axes = np.ptp(body, axis=0) / 2 + step / 2
    directions = level1.DIRECTIONS.reshape(-1, 3)
    directions = (directions * axes) @ rotation / step
    profile = np.zeros(len(directions))
    for sl in np.array_split(np.arange(len(directions)), 8):
        radii = np.linspace(0., 2., 161)
        coords = center_vox + directions[sl, None, :] * radii[None, :, None]
        occupied = ndimage.map_coordinates(envelope, coords.reshape(-1, 3).T,
                                            order=0, mode="constant").reshape(len(sl), -1)
        profile[sl] = (occupied * radii).max(axis=1)
    if np.any(profile <= 0):
        raise Stop("radial profile has an unsupported ray")
    return center, axes, profile.reshape(level1.DIRECTIONS.shape[:2])


def measure_embryo(task):
    embryo, dataset, lookup, transform, count, zero, marks, nuclear = task
    rotation = np.asarray(transform["rotation_seg_to_body"])
    raw_origin = np.asarray(transform["origin_um"])
    paths = list_segcell_files(dataset, embryo)
    end = marks[200] + 12
    ledger_frames = set(range(zero, end + 1, 5))
    exposure_frames = set(range(marks[24], end + 1))
    shell_frames = ledger_frames | {end}
    volumes, exposure, shells = [], [], []
    for frame in sorted(shell_frames | exposure_frames):
        common = dict(embryo=embryo, frame=frame, time_min=(frame - zero) * DT,
                      cells=int(count.get(frame, 0)))
        if frame not in paths or not common["cells"]:
            if frame in exposure_frames:
                for spacing in ((.5, .25) if embryo in FINE_EMBRYOS else (.5,)):
                    exposure.append(common | {"grid_um": spacing} | dict.fromkeys(LINEAGES))
            continue
        raw = read_segcell_labels(paths[frame])
        for stride in ((2, 1) if embryo in FINE_EMBRYOS and frame in exposure_frames else (2,)):
            spacing = .25 * stride
            labels, origin = crop_labels(raw, stride)
            fg, closed, envelope = close_shell(labels, spacing)
            if stride == 2 and frame in shell_frames:
                voxel = spacing**3
                volume = envelope.sum() * voxel
                if frame in ledger_frames:
                    raw_volume = int(np.count_nonzero(raw)) * .25**3
                    volumes.append(common | {"raw_labels_um3": raw_volume,
                        "sampled_labels_um3": float(fg.sum() * voxel),
                        "closed_gaps_um3": float((closed & ~fg).sum() * voxel),
                        "cavity_um3": float((envelope & ~closed).sum() * voxel),
                        "exterior_shell_um3": float(volume)})
                center, axes, profile = shell_geometry(envelope, origin, rotation, raw_origin, spacing)
                shells.append((common["time_min"], float(volume), center, axes, profile))
            if frame in exposure_frames:
                values = exposure_fractions(labels, fg, closed, envelope, lookup, nuclear[frame])
                exposure.append(common | {"grid_um": spacing} | values)
    return embryo, volumes, exposure, shells


def timing_rows(exposure, replay, cell_events):
    rows = []
    e_divided = cell_events.query("cell == 'E'").set_index("embryo").division_first_daughter_frame
    for (embryo, spacing), group in exposure.groupby(["embryo", "grid_um"]):
        group = group.sort_values("frame")
        frames = group.frame.to_numpy()
        frame0 = replay[embryo]["frame_zero"]
        for lineage in LINEAGES:
            values = group[lineage].to_numpy(dtype=float)
            if lineage == "E":
                both = np.maximum(group.Ea.to_numpy(dtype=float), group.Ep.to_numpy(dtype=float))
                values = np.where(frames < e_divided[embryo], values, both)
            known = np.isfinite(values)
            for threshold in THRESHOLDS:
                event = first_persistent(frames, values, threshold)
                could_hide = first_persistent(frames, np.where(known, values, 0.), threshold)
                status = ("occurred" if event is not None else
                          "unmeasurable" if could_hide is not None or not known.any() else "not_occurred")
                rows.append(dict(embryo=embryo, grid_um=spacing, lineage=lineage,
                                 threshold=threshold, event_frame=event,
                                 time_min=None if event is None else (event-frame0)*DT, status=status,
                                 n_frames=len(frames), n_measured=int(known.sum()),
                                 earlier_possible=bool(event is not None and could_hide < event)))
    return pd.DataFrame(rows)


def summarize_ingression(exposure, times, replay):
    summary = {"by_threshold": {}, "grid_agreement": {}, "main_real_reference": {}}
    for threshold, group in times[times.grid_um == .5].groupby("threshold"):
        stats = {}
        for lineage, rows in group.groupby("lineage"):
            times_min = rows.time_min.dropna()
            stats[lineage] = dict(
                occurred=int(len(times_min)), unmeasurable=int(rows.status.eq("unmeasurable").sum()),
                not_occurred=int(rows.status.eq("not_occurred").sum()),
                median_min=float(times_min.median()) if len(times_min) else None,
                sd_min=float(times_min.std()) if len(times_min) > 1 else None,
            )
        summary["by_threshold"][str(threshold)] = stats
    for (lineage, threshold), group in times[times.embryo.isin(FINE_EMBRYOS)].groupby(["lineage", "threshold"]):
        wide = group.pivot(index="embryo", columns="grid_um", values="event_frame")
        delta = wide[.5] - wide[.25]
        states = group.pivot(index="embryo", columns="grid_um", values="status")
        summary["grid_agreement"][f"{lineage}/{threshold}"] = dict(
            both_measurable=int(delta.notna().sum()), within_two=int(delta.abs().le(2).sum()),
            same_status=int((states[.5] == states[.25]).sum()),
            frame_difference={e: int(v) if np.isfinite(v) else None for e, v in delta.items()})
    ref = summary["main_real_reference"]
    events = times.query("grid_um == .5 and threshold == .10")
    e_by = events.pivot(index="embryo", columns="lineage", values="event_frame")
    states = events.pivot(index="embryo", columns="lineage", values="status")
    ref["occurrence"] = {}
    for lineage, k in (("E", 102), ("P4", 200), ("MS", 200), ("D", 200)):
        stage = pd.Series({e: x["stage_frames"][k] for e, x in replay.items()})
        ref["occurrence"][f"{lineage}/{k}"] = {
            "by_stage": int(e_by[lineage].le(stage).sum()), "unmeasurable": int(states[lineage].eq("unmeasurable").sum()),
            "n_embryos": len(EMBRYOS)}
    ref["E_first"] = int(e_by.E.notna().mul(e_by.E.lt(e_by[["P4", "MS", "D"]].fillna(np.inf).min(axis=1))).sum())
    ref["P4_before_MS"] = int(e_by.P4.lt(e_by.MS.fillna(np.inf)).sum())
    ref["MS_before_D"] = int(e_by.MS.lt(e_by.D.fillna(np.inf)).sum())
    ref["F"] = {}
    coarse = exposure[exposure.grid_um == .5].set_index(["embryo", "frame"])
    for k in INGRESS_STAGES:
        key = [(e, replay[e]["stage_frames"][k]) for e in EMBRYOS]
        for lineage in INGRESS_GATES["F_lineages"]:
            x = coarse.loc[key, lineage].dropna()
            ref["F"][f"{lineage}/{k}"] = {"n": len(x), "mean": float(x.mean()) if len(x) else None,
                                          "sd": float(x.std()) if len(x) > 1 else None}
    return summary


def prepare_observations(nuclei, centroids, clocks, names):
    observations = {}
    sources = []
    never_paired = {}
    for embryo in EMBRYOS:
        _, zero, marks = clocks[embryo]
        h = measured_positions(nuclei[embryo], centroids.query("embryo == @embryo"))
        present = h[h.frame >= zero]
        counts = clocks[embryo][0]
        h["n_cells"] = h.frame.map(counts)
        boundaries = (4, *STAGES, 251)
        for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
            s = h[h.frame.between(zero, marks[200]) & h.n_cells.ge(lo) & h.n_cells.lt(hi)].source
            row = dict(embryo=embryo, stage_min=lo, stage_max=hi-1, observations=len(s))
            for source in ("segmentation", "offset", "nucleus"):
                row[source] = float(s.eq(source).mean()) if len(s) else None
            sources.append(row)
        ix = {name: i for i, name in enumerate(names)}
        g = h[h.cell.isin(ix)]
        never_paired[embryo] = sorted(set(names) - set(g.loc[g.source == "segmentation", "cell"]))
        first = g.groupby("cell").frame.min().reindex(names).to_numpy(dtype=int) - zero
        last = g.groupby("cell").frame.max().reindex(names).to_numpy(dtype=int) - zero
        layout = (int(counts.index[-1]) + 1 - zero, len(names))
        position = np.full((*layout, 3), np.nan, dtype=np.float32)
        voxel = np.zeros(layout, dtype=np.int32)
        selected = present[present.cell.isin(ix)]
        frame, cell = selected.frame.to_numpy() - zero, selected.cell.map(ix).to_numpy()
        position[frame, cell] = selected[XYZ].to_numpy()
        voxel[frame, cell] = selected.n_voxels.fillna(0).to_numpy(dtype=int)
        observations[embryo] = dict(position=position, voxel=voxel, first=first, last=last,
                                    marks=np.array([marks[k] - zero for k in STAGES], dtype=int))
    return observations, pd.DataFrame(sources), never_paired


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def code_paths():
    package = Path("src/embryo4d")
    return [Path("scripts/run_s200_step1.py"), Path("tests/test_mainline_s200.py"),
            package / "mainline/s200.py", package / "mainline/level1.py", package / "mainline/level1b.py",
            package / "io/cshaper.py"]


def lock_payload(project, out):
    if not all((out / f).is_file() for f in AUDIT_FILES):
        raise Stop("audit outputs must be complete before lock")
    replay = json.loads((out / "replay.json").read_text())
    if set(replay) != set(EMBRYOS) or not all(row["identical"] for row in replay.values()):
        raise Stop("all 17 embryos must pass the event replay")
    return {
        "audit_sha256": {f: digest(out / f) for f in AUDIT_FILES},
        "code_sha256": {str(f): digest(project / f) for f in code_paths()},
        "spec_sha256": {f: digest(project / f) for f in (
            "docs/plans/2026-12-22-200-cell-model-design-draft2-claude.md",
            "docs/plans/2026-12-22-200-cell-step1-dispatch-GPT-Sol-claude.md")},
        "ingression_gates": INGRESS_GATES, "arrangement_gates": ARRANGEMENT_GATES,
        "seed": SEED, "sample_counts": {"generated_per_arm_fold": SAMPLES, "loo": LOO_SAMPLES,
                                        "pilot_per_arm": PILOT_SAMPLES, "copy": "one per training embryo"},
        "lambdas": list(LAMBDAS), "folds": [list(EMBRYOS[f::4]) for f in range(4)],
    }


def verify_lock(project, out):
    path = out / "lock.json"
    if not path.exists():
        raise Stop("run lock before arrangement or scoring")
    locked = json.loads(path.read_text())
    if locked != lock_payload(project, out):
        raise Stop("lock mismatch in audit, code, protocol, or parameters")
    return digest(path)


@dataclass(frozen=True)
class Tree:
    names: tuple
    daughters: np.ndarray
    parents: np.ndarray
    roots: np.ndarray
    internal: np.ndarray
    order: np.ndarray

    @classmethod
    def read(cls, roster):
        names = tuple(roster["names"])
        index = {name: i for i, name in enumerate(names)}
        daughters = np.full((len(names), 2), -1, dtype=int)
        parents = np.full(len(names), -1, dtype=int)
        for mother, pair in roster["children"].items():
            if mother in index and all(name in index for name in pair):
                ids = [index[name] for name in pair]
                daughters[index[mother]] = ids
                parents[ids] = index[mother]
        roots = np.flatnonzero(parents < 0)
        if {names[i] for i in roots} != set(ROOTS):
            raise Stop("model roster does not form a four-root binary tree")
        ordered = roots.tolist()
        for parent in ordered:
            if daughters[parent, 0] >= 0:
                ordered.extend(daughters[parent])
        if len(ordered) != len(names):
            raise Stop("whole roster must descend from the four roots")
        return cls(names, daughters, parents, roots, np.flatnonzero(daughters[:, 0] >= 0),
                   np.asarray(ordered))


@dataclass
class Embryo:
    position: np.ndarray
    voxel: np.ndarray
    first: np.ndarray
    last: np.ndarray
    marks: np.ndarray
    shell_time: np.ndarray
    shell_volume: np.ndarray
    shell_center: np.ndarray
    shell_axes: np.ndarray
    shell_profile: np.ndarray
    division: np.ndarray

    def centers(self, minutes):
        return np.column_stack([np.interp(minutes, self.shell_time, x) for x in self.shell_center.T])

    def shape(self, minutes):
        volume = np.interp(minutes, self.shell_time, self.shell_volume)
        axes = np.column_stack([np.interp(minutes, self.shell_time, x) for x in self.shell_axes.T])
        return volume, axes


def load_model_inputs(out):
    roster = json.loads((out / "roster.json").read_text())
    replay = json.loads((out / "replay.json").read_text())
    events = pd.read_csv(out / "cell_events.csv")
    embryos = {}
    with np.load(out / "observations.npz") as obs, np.load(out / "shells.npz") as shells:
        for embryo in EMBRYOS:
            e = events.query("embryo == @embryo").set_index("cell").reindex(roster["names"])
            values = [obs[f"{embryo}_{key}"] for key in ("position", "voxel", "first", "last", "marks")]
            values.extend(shells[f"{embryo}_{key}"] for key in ("time", "volume", "center", "axes", "profile"))
            embryos[embryo] = Embryo(*values, e.division_min.to_numpy())
            if ((embryos[embryo].marks[3] + replay[embryo]["frame_zero"])
                    != replay[embryo]["stage_frames"]["200"]):
                raise Stop(f"{embryo}: inconsistent stage clock")
    return Tree.read(roster), embryos


@dataclass(frozen=True)
class Radial:
    surface: np.ndarray

    def profile(self, minutes):
        return self.surface

    def axes(self, profile):
        return np.ones(3)


def radial_volume(profile):
    return (2 * np.pi / 3 *
            np.trapezoid(np.mean(profile[..., :-1]**3, axis=-1) * np.sin(level1.PHI),
                         level1.PHI, axis=-1))


@dataclass
class Template:
    profiles: np.ndarray
    volume: np.ndarray
    axes: np.ndarray
    integral: np.ndarray

    def at(self, frames):
        return np.minimum(frames, len(self.volume) - 1)

    def own(self, data, frames):
        minutes = np.asarray(frames) * DT
        own_volume, own_axes = data.shape(minutes)
        return own_axes * np.cbrt(own_volume / (self.integral[self.at(frames)] * own_axes.prod(axis=-1)))[..., None]

    def scaling(self, frames, size):
        ii = self.at(frames)
        axes = self.axes[ii] * np.exp(size[..., 1:])
        volume = self.volume[ii] * np.exp(size[..., 0])
        return axes * np.cbrt(volume / (self.integral[ii] * axes.prod(axis=-1)))[..., None]


def fit_template(training):
    """Average only training profiles on the shared elapsed-time grid."""
    end = max(int(x.shell_time[-1] / DT + .5) for x in training)
    minutes = np.arange(end + 1) * DT
    shapes = []
    for x in training:
        col = np.searchsorted(x.shell_time, minutes, side="right")
        hi = np.clip(col, 1, len(x.shell_time)-1)
        lo = hi - 1
        w = np.clip((minutes - x.shell_time[lo]) / (x.shell_time[hi] - x.shell_time[lo]), 0, 1)
        shapes.append((1 - w[:, None, None]) * x.shell_profile[lo] + w[:, None, None] * x.shell_profile[hi])
    vol, axes = zip(*(x.shape(minutes) for x in training), strict=True)
    mean_shape = np.mean(shapes, axis=0)
    return Template(mean_shape, np.mean(vol, axis=0), np.mean(axes, axis=0), radial_volume(mean_shape))


def elapsed_age(frames, first, last, divides, duration):
    """Both interpolation directions use these same endpoints."""
    absolute = (frames - first) * DT
    span = np.where(divides, (last - first) * DT, duration)
    return np.clip(np.divide(absolute, span, out=np.zeros_like(absolute, dtype=float), where=span > 0), 0., 1.)


def interpolate_nodes(nodes, fraction):
    foot = fraction * (nodes.shape[-2] - 1)
    lower = np.minimum(foot.astype(int), nodes.shape[-2] - 2)
    weight = (foot-lower)[..., None]
    row = np.arange(len(nodes))
    return (1 - weight) * nodes[row, lower] + weight * nodes[row, lower + 1]


def sample_nodes(ages, point, n_nodes):
    return np.column_stack([np.interp(np.linspace(0., 1., n_nodes), ages, x) for x in point.T])


def centered_truth(data, stop=None):
    stop = len(data.position) if stop is None else stop
    return data.position[:stop].astype(float) - data.centers(np.arange(stop) * DT)[:, None]


def encode_truth(data, template):
    x = centered_truth(data)
    active = np.isfinite(x[..., 0])
    frames = np.arange(len(x))
    scale = template.own(data, frames)
    latent = np.full_like(x, np.nan)
    for i in frames:
        radial = Radial(template.profiles[template.at(i)])
        latent[i, active[i]], _, _ = level1b.to_shell(x[i, active[i]] / scale[i], radial, i*DT)
    return x, active, scale, latent


def encode_paths(tree, data, latent, duration, n_nodes):
    """Keep separate clocks for paths that divide and paths still alive at the endpoint."""
    n = len(tree.names)
    paths = np.empty((n + len(tree.internal), n_nodes, 3))
    extensions = 0
    single = 0
    for c in range(n):
        frames = np.flatnonzero(np.isfinite(latent[:, c, 0]))
        if len(frames) == 0:
            raise Stop(f"missing entire nuclear path for {tree.names[c]}")
        # Interpolate in physical time before clipping, so a node at age 1
        # never averages with observations made after the leaf's model horizon.
        times = (frames - frames[0]) * DT
        paths[c] = np.column_stack([np.interp(np.linspace(0., duration[c], n_nodes), times, x)
                                    for x in latent[frames, c].T])
        extensions += int(duration[c] > times[-1] + 1e-9)
        single += int(len(frames) == 1)
    for j, c in enumerate(tree.internal):
        frames = np.flatnonzero(np.isfinite(latent[:, c, 0]))
        age = elapsed_age(frames, frames[0], frames[-1], True, duration[c])
        paths[n+j] = sample_nodes(age, latent[frames, c], n_nodes)
    return paths, extensions, single


def true_splits(tree, data):
    shares = np.full(len(tree.internal), np.nan)
    root_volume = data.voxel[0, tree.roots].astype(float)
    if np.any(root_volume <= 0):
        available = np.where(data.voxel[:, tree.roots] > 0, data.voxel[:, tree.roots], np.nan)
        for j in np.flatnonzero(root_volume <= 0):
            frames = np.flatnonzero(np.isfinite(available[:, j]))
            if len(frames):
                root_volume[j] = available[frames[0], j]
    roots = np.log(root_volume / root_volume.sum())
    for j, mother in enumerate(tree.internal):
        a, b = tree.daughters[mother]
        common = np.flatnonzero((data.voxel[:, a] > 0) & (data.voxel[:, b] > 0))
        if len(common):
            va, vb = data.voxel[common[0], [a, b]].astype(float)
            shares[j] = logit(va/(va+vb))
    return roots, shares


def clock_marks(tree, data):
    raw = data.division.copy()
    child_ids = tree.parents >= 0
    cycle = raw[child_ids] - raw[tree.parents[child_ids]]
    if np.any(cycle[np.isfinite(cycle)] <= 0):
        raise Stop("nonpositive measured cell cycle")
    raw[child_ids] = np.log(cycle)
    return raw


def joint_deviations(training, weights):
    return training.mean(axis=0) + np.tensordot(weights, training - training.mean(axis=0), axes=1)


def discretize_clock(tree, marks):
    """Accumulate continuous log cycles, then set zero at the last four-nucleus frame."""
    n = len(tree.names)
    stamp = np.full((len(marks), n), np.inf)
    stamp[:, tree.roots] = marks[:, tree.roots]
    for c in tree.order[len(tree.roots):]:
        stamp[:, c] = stamp[:, tree.parents[c]] + np.exp(marks[:, c])
    integer = np.where(np.isfinite(stamp), np.floor(stamp / DT + .5 + 1e-10), np.inf)
    shift = integer[:, tree.roots].min(axis=1) - 1
    integer -= shift[:, None]
    birth = np.zeros_like(integer, dtype=int)
    for c in tree.order[len(tree.roots):]:
        p = tree.parents[c]
        birth[:, c] = integer[:, p].astype(int)
        # A quantized one-frame lifetime is the shortest observable cycle.
        integer[:, c] = np.maximum(integer[:, c], birth[:, c] + 1)
    event_order = np.sort(integer[:, tree.internal], axis=1)
    stage = event_order[:, np.asarray(STAGES)-5].astype(int)
    supported_end = np.full_like(integer, np.inf)
    supported_end[:, tree.internal] = integer[:, tree.internal]
    unsupported = (integer < np.inf) & (supported_end == np.inf) & (integer <= stage[:, -1, None])
    return birth, supported_end, stage, unsupported


def propagated_shares(tree, root_logs, split_logits):
    root = np.exp(root_logs - np.max(root_logs, axis=-1, keepdims=True))
    values = np.zeros((len(root), len(tree.names)))
    values[:, tree.roots] = root / root.sum(axis=-1, keepdims=True)
    split_by_mother = np.full(len(tree.names), -1, dtype=int)
    split_by_mother[tree.internal] = np.arange(len(tree.internal))
    for c in tree.order:
        if split_by_mother[c] < 0:
            continue
        a, b = tree.daughters[c]
        share = expit(split_logits[:, split_by_mother[c]])
        values[:, a] = values[:, c] * share
        values[:, b] = values[:, c] * (1. - share)
    return values


@dataclass
class Arrangement:
    tree: Tree
    template: Template
    duration: np.ndarray
    path: np.ndarray
    clocks: np.ndarray
    size: np.ndarray
    root_share: np.ndarray
    split_share: np.ndarray
    training: tuple
    extensions: dict
    missing_splits: int


def fit_arrangement(tree, embryos, ids, *, forbidden=()):
    if set(ids) & set(forbidden) or len(set(ids)) != len(ids) or len(ids) < 2:
        raise Stop("training/held-out overlap or invalid training set")
    training = [embryos[e] for e in ids]
    template = fit_template(training)
    duration = np.maximum(0., np.max([x.marks[-1]*DT + 10 - np.maximum(x.first, 0)*DT
                                      for x in training], axis=0))
    paths, clocks, sizes, roots, splits, extensions = [], [], [], [], [], {}
    for embryo, data in zip(ids, training, strict=True):
        _, _, _, latent = encode_truth(data, template)
        path, extended, single = encode_paths(tree, data, latent, duration, 5)
        extensions[embryo] = {"minute_end_extensions": extended, "single_frame_paths": single}
        paths.append(path)
        clocks.append(clock_marks(tree, data))
        frame = np.arange(data.marks[-1] + 1)
        volume, axes = data.shape(frame*DT)
        sizes.append(np.r_[np.log(volume / template.volume[frame]).mean(),
                           np.log(axes / template.axes[frame]).mean(axis=0)])
        root, split = true_splits(tree, data)
        roots.append(root)
        splits.append(split)
    splits = np.asarray(splits)
    observed = np.isfinite(splits)
    mean_split = np.nan_to_num(np.divide(np.nansum(splits, axis=0), observed.sum(axis=0),
                                         out=np.zeros(splits.shape[1]), where=observed.any(axis=0)))
    clocks = np.asarray(clocks)
    finite = np.isfinite(clocks)
    default = np.divide(np.nansum(clocks, axis=0), finite.sum(axis=0),
                        out=np.zeros(clocks.shape[1]), where=finite.any(axis=0))
    # Partial observations constrain possible cycles of unsupported leaves.
    for i, data in enumerate(training):
        unavailable = ~finite[i] & finite.any(axis=0)
        lower = np.log(np.maximum((data.last - data.first + 1)*DT, DT))
        clocks[i, unavailable] = np.maximum(default[unavailable], lower[unavailable])
    clocks[:, ~finite.any(axis=0)] = 0.
    model = Arrangement(tree, template, duration, np.asarray(paths), clocks, np.asarray(sizes),
                        np.asarray(roots), np.where(observed, splits, mean_split), tuple(ids),
                        extensions, int((~observed).sum()))
    return model, ~finite.any(axis=0)


def roundtrip(tree, data, model):
    position, active, scale, latent = encode_truth(data, model.template)
    stop = data.marks[-1] + 1
    y = position[:stop][active[:stop]]
    result = {}
    for n in (0, 5, 9):
        if n:
            paths, _, _ = encode_paths(tree, data, latent, model.duration, n)
            b, end, _, unsupported = discretize_clock(tree, clock_marks(tree, data)[None])
            present = b[0] <= np.arange(stop)[:, None]
            present &= end[0] > np.arange(stop)[:, None]
            if unsupported.any() or not np.array_equal(present, active[:stop]):
                raise Stop("encoded measured clock did not reproduce its full roster")
        output = []
        for f in range(stop):
            ids = np.flatnonzero(active[f])
            radial = Radial(model.template.profiles[model.template.at(f)])
            points = (latent[f, ids] if not n else
                      lookup_path(tree, model.duration, paths, ids, f, b[0, ids], end[0, ids], stop-1))
            output.append(level1b.from_shell(points, radial, f*DT) * scale[f])
        result[n] = np.linalg.norm(np.concatenate(output) - y, axis=1)
    return result


def lookup_path(tree, duration, paths, ids, frame, born, end, stop):
    divides = end <= stop
    row = np.where(divides, len(tree.names) + np.searchsorted(tree.internal, ids), ids)
    age = elapsed_age(frame, born, end-1, divides, duration[ids])
    return interpolate_nodes(paths[row], age)


def rng_for(fold, purpose):
    return np.random.default_rng(np.random.SeedSequence([SEED, fold, purpose]))


def field_cholesky(model, unknown):
    tree = model.tree
    raw = model.clocks.mean(axis=0)
    raw[unknown] = np.inf
    born, ends, _, _ = discretize_clock(tree, raw[None])
    knots = np.linspace(0., 1., model.path.shape[-2])
    tm = np.concatenate((born[0, :, None]*DT + model.duration[:, None]*knots,
                         born[0, tree.internal, None]*DT
                         + ((ends[0, tree.internal] - born[0, tree.internal] - 1)*DT)[:, None]*knots))
    avg = model.path.mean(axis=0).reshape(-1, 3)
    frames = np.rint(tm.ravel() / DT).astype(int)
    point = np.empty_like(avg)
    size = model.size.mean(axis=0)
    for f in np.unique(frames):
        group = frames == f
        radial = Radial(model.template.profiles[model.template.at(f)])
        point[group] = level1b.from_shell(avg[group], radial, f*DT) * model.template.scaling(f, size)
    dist = cdist(point, point, metric="sqeuclidean").astype(np.float32)
    dist *= -1. / (2 * 9**2)
    times = tm.ravel().astype(np.float32)
    time_dist = np.subtract.outer(times, times)
    np.square(time_dist, out=time_dist)
    dist -= time_dist / (2 * 25**2)
    np.exp(dist, out=dist)
    dist.flat[::len(dist)+1] += 1e-4
    return np.linalg.cholesky(dist)


@dataclass
class Draw:
    paths: np.ndarray
    clocks: np.ndarray
    size: np.ndarray
    roots: np.ndarray
    splits: np.ndarray
    born: np.ndarray
    ends: np.ndarray
    stages: np.ndarray
    unsupported: np.ndarray


def draw_components(model, count, rng, *, independent=False, lower=None):
    n = len(model.training)
    w = rng.normal(size=(count, n)) / np.sqrt(n-1)
    by_embryo = joint_deviations(model.path, w)
    clocks = joint_deviations(model.clocks, w)
    if independent:
        cells = len(model.tree.names)
        wi = rng.normal(size=(count, cells, n)) / np.sqrt(n-1)
        wk = rng.normal(size=(count, cells, n)) / np.sqrt(n-1)
        # A cell keeps its within-path covariance while cells are sampled independently.
        rows = np.r_[np.arange(cells), model.tree.internal]
        by_embryo = (model.path.mean(axis=0)
                     + np.einsum("ban,nakd->bakd", wi[:, rows], model.path - model.path.mean(axis=0)))
        clocks = (model.clocks.mean(axis=0)
                  + np.einsum("ban,na->ba", wk, model.clocks-model.clocks.mean(axis=0)))
    noise = None
    if lower is not None:
        raw = rng.standard_normal((count*3, len(lower)), dtype=np.float32)
        noise = (raw @ lower.T).reshape(count, 3, -1).transpose(0, 2, 1).reshape(by_embryo.shape)
        noise = noise * model.path.std(axis=0, ddof=1)
    return by_embryo, noise, clocks, joint_deviations(model.size, w), \
        joint_deviations(model.root_share, w), joint_deviations(model.split_share, w)


def assemble_draw(model, unknown, components, lam):
    path, field, clocks, size, roots, splits = components
    if lam:
        path = model.path.mean(axis=0) + np.sqrt(1-lam)*(path-model.path.mean(axis=0)) + np.sqrt(lam)*field
    model_clocks = clocks.copy()
    model_clocks[:, unknown] = np.inf
    born, ends, stages, unsupported = discretize_clock(model.tree, model_clocks)
    return Draw(path, np.where(unknown[None], np.nan, clocks), size, roots, splits, born, ends, stages, unsupported)


def decode_frame(model, draw, frames):
    """Decode arbitrary frames from a batch without retaining all decoded volumes."""
    tree = model.tree
    frames = np.broadcast_to(frames, (len(draw.paths),))
    on = (draw.born <= frames[:, None]) & (draw.ends > frames[:, None])
    on &= frames[:, None] <= draw.stages[:, -1, None]
    active_samples, ids = np.nonzero(on)
    f = frames[active_samples]
    born = draw.born[active_samples, ids]
    end = draw.ends[active_samples, ids]
    divides = end <= draw.stages[active_samples, -1]
    row = np.where(divides, len(tree.names) + np.searchsorted(tree.internal, ids), ids)
    age = elapsed_age(f, born, end-1, divides, model.duration[ids])
    latent = interpolate_nodes(draw.paths[active_samples, row], age)
    physical = np.full((*on.shape, 3), np.nan, dtype=np.float32)
    rho = np.full(on.shape, np.nan, dtype=np.float32)
    for frame in np.unique(f):
        sel = f == frame
        i, j = active_samples[sel], ids[sel]
        radial = Radial(model.template.profiles[model.template.at(frame)])
        decoded = level1b.from_shell(latent[sel], radial, frame*DT)
        physical[i, j] = decoded * model.template.scaling(frame, draw.size[i])
        u, length = level1b.unit_direction(decoded)
        rho[i, j] = length / level1.radial_at(radial.surface, u)
    return physical, rho, on


def training_centers(stage_points):
    complete = np.isfinite(stage_points[..., 0]).all(axis=0)
    if not complete.any():
        raise Stop("no common training cell names at a target stage")
    return complete, stage_points[:, complete].mean(axis=0)


def comparable(points, complete, center):
    selected = points[:, complete]
    return np.where(np.isfinite(selected), selected, center)


def fair_energy(samples, truth):
    x = np.asarray(samples).reshape(len(samples), -1)
    y = np.asarray(truth).reshape(len(truth), -1)
    unit = np.sqrt(x.shape[1] / 3)
    return (cdist(x, y).mean() - .5*pdist(x).mean()) / unit


def real_stage_positions(data):
    return centered_truth(data)[data.marks]


def select_lambda(tree, embryos, training, held, fold):
    """Nested leave-one-embryo-out selection with common random numbers."""
    score = []
    for i, validation in enumerate(training):
        ids = tuple(e for e in training if e != validation)
        model, unknown = fit_arrangement(tree, embryos, ids, forbidden=(*held, validation))
        references = np.stack([real_stage_positions(embryos[e]) for e in ids])
        centers = [training_centers(references[:, j]) for j in range(len(STAGES))]
        check = real_stage_positions(embryos[validation])
        lower = field_cholesky(model, unknown)
        components = draw_components(model, LOO_SAMPLES, rng_for(fold, i), lower=lower)
        row = {lam: [] for lam in LAMBDAS}
        for lam in LAMBDAS:
            draw = assemble_draw(model, unknown, components, lam)
            for j, (common, center) in enumerate(centers):
                points, _, _ = decode_frame(model, draw, draw.stages[:, j])
                row[lam].append(fair_energy(comparable(points, common, center),
                                             comparable(check[j][None], common, center)))
        score.append(row)
        print(f"Fold {fold}: inner holdout {validation} complete", flush=True)
    means = {lam: float(np.mean([row[lam] for row in score])) for lam in LAMBDAS}
    winner = min(means, key=means.get)
    limit = means[winner] + .005 * abs(means[winner])
    chosen = min(lam for lam in LAMBDAS if lam == winner or means[lam] < limit)
    return chosen, means, {e: row for e, row in zip(training, score, strict=True)}


RADIAL_LINEAGES = ("E", "P4", "MS", "D", "AB")
ARMS = ("main", "zero", "independent", "copy", "held")


def branch_indices(tree):
    return tuple(np.array([lineage_matches(name, branch) for name in tree.names])
                 for branch in RADIAL_LINEAGES)


def relative_centers(points, active, scale, shape, branches):
    out = np.full((len(points), len(branches)), np.nan)
    for j, branch in enumerate(branches):
        on = active & branch
        count = on.sum(axis=-1)
        ids = np.flatnonzero(count)
        if len(ids):
            center = np.where(on[..., None], points, 0.).sum(axis=1)[ids] / count[ids, None]
            u, length = level1b.unit_direction(center / scale[ids])
            out[ids, j] = length / level1.radial_at(shape, u)
    return out


def accumulate_motion(previous, current, first, frame, totals, counts):
    motion = np.linalg.norm(current - previous, axis=-1)
    known = np.isfinite(motion)
    recent = (frame-1-first >= 0) & (frame-1-first < 2)
    for j, use in enumerate((known, known & recent, known & ~recent)):
        totals[:, j] += np.where(use, motion, 0.).sum(axis=-1)
        counts[:, j] += use.sum(axis=-1)


def root_gap(tree, ends):
    apos = [tree.names.index("ABa"+suffix) for suffix in ("la", "lp", "ra", "rp")]
    ppos = [tree.names.index("ABp"+suffix) for suffix in ("la", "lp", "ra", "rp")]
    return (ends[:, apos].mean(axis=1) - ends[:, ppos].mean(axis=1))*DT


def periods_minutes(tree, clock):
    values = np.exp(clock)
    values[..., tree.roots] = np.nan
    return values


def full_products(model, draw):
    tree = model.tree
    samples = len(draw.paths)
    end = int(draw.stages[:, -1].max())
    stage_points = np.full((samples, len(STAGES), len(tree.names), 3), np.nan, dtype=np.float32)
    radial = np.full((samples, end+1, len(RADIAL_LINEAGES)), np.nan, dtype=np.float32)
    branches = branch_indices(tree)
    shares = propagated_shares(tree, draw.roots, draw.splits)
    total = np.zeros((samples, 3))
    n = np.zeros_like(total)
    within = np.ones(samples, dtype=bool)
    valid_roster = np.ones(samples, dtype=bool)
    conserve = np.ones(samples, dtype=bool)
    previous = None
    motion_birth = draw.born.copy()
    motion_birth[:, tree.roots] = -3
    for f in range(end+1):
        points, rho, active = decode_frame(model, draw, f)
        expected = (draw.ends <= f).sum(axis=1)+4
        use = draw.stages[:, -1] >= f
        valid_roster &= ~use | (active.sum(axis=1) == expected)
        within &= np.all(~active | (np.isfinite(rho) & (rho <= 1. + 1e-7)), axis=1)
        conserve &= ~use | (np.isclose((active*shares).sum(axis=1), 1., rtol=0, atol=1e-10)
                            & np.all(~active | (shares > 0), axis=1))
        i, j = np.nonzero(draw.stages == f)
        stage_points[i, j] = points[i]
        shape = model.template.profiles[model.template.at(f)]
        radial[:, f] = relative_centers(points, active, model.template.scaling(f, draw.size), shape, branches)
        if f > 0:
            accumulate_motion(previous, points, motion_birth, f, total, n)
        previous = points
    invalid = np.column_stack((~valid_roster, ~conserve, ~within, draw.unsupported.any(axis=1)))
    ratio = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
    return dict(stage=stage_points, radial=radial, motion=ratio, checks=invalid,
                stage_frames=draw.stages, gap=root_gap(tree, draw.ends),
                clocks=periods_minutes(tree, draw.clocks), roots=shares[:, tree.roots],
                split=expit(draw.splits), unsupported=draw.unsupported)


def real_products(model, data):
    tree = model.tree
    duration = data.marks[-1]+1
    points = centered_truth(data, duration)
    active = np.isfinite(points[..., 0])
    first = data.first.copy()[None, :]
    first[:, tree.roots] = -3
    time = np.arange(duration)
    scale = model.template.own(data, time)
    branches = branch_indices(tree)
    radial = np.empty((duration, len(branches)))
    outside = False
    total = np.zeros((1, 3))
    n = np.zeros((1, 3))
    for f, coords in enumerate(points):
        shape = model.template.profiles[model.template.at(f)]
        radial[f] = relative_centers(coords[None], active[f][None], scale[f][None], shape, branches)[0]
        direction, length = level1b.unit_direction(coords[active[f]] / scale[f])
        outside |= bool(np.any(length > level1.radial_at(shape, direction) + 1e-7))
        if f > 0:
            accumulate_motion(points[f-1][None], coords[None], first, f, total, n)
    clock = clock_marks(tree, data)
    roots, split = true_splits(tree, data)
    ends = data.division[None] / DT + .5
    return dict(stage=points[data.marks], radial=radial, motion=np.divide(
                    total[0], n[0], out=np.full(3, np.nan), where=n[0] > 0),
                checks=np.array([False, not np.isfinite(roots).all(), outside, False]),
                stage_frames=data.marks, gap=root_gap(tree, ends)[0],
                clocks=periods_minutes(tree, clock), roots=np.exp(roots),
                split=expit(split), unsupported=np.zeros(len(model.tree.names), dtype=bool))


def stack_real_products(model, embryos, ids):
    products = [real_products(model, embryos[e]) for e in ids]
    end = max(len(p["radial"]) for p in products)
    for p in products:
        p["radial"] = np.pad(p["radial"], ((0, end-len(p["radial"])), (0, 0)), constant_values=np.nan)
    return {key: np.stack([p[key] for p in products]) for key in products[0]}


def error_summary(x):
    return {"n": int(len(x)), "median_um": float(np.median(x)),
            "p90_um": float(np.quantile(x, .9)), "p95_um": float(np.quantile(x, .95))}


def run_fold(tree, embryos, fold, n_samples, *, chosen=None, roundtrip_errors=None):
    begin = monotonic()
    held = EMBRYOS[fold::4]
    training = tuple(e for e in EMBRYOS if e not in held)
    model, unknown = fit_arrangement(tree, embryos, training, forbidden=held)
    if roundtrip_errors is None:
        roundtrips = {e: roundtrip(tree, embryos[e], model) for e in held}
        roundtrip_errors = {str(n): error_summary(np.concatenate([x[n] for x in roundtrips.values()]))
                            for n in (0, 5, 9)}
        if roundtrip_errors["0"]["median_um"] > ARRANGEMENT_GATES["roundtrip_median_max_um"]:
            raise Stop(f"fold {fold}: shell roundtrip median exceeds 0.3 µm")
    prepared = monotonic()
    if chosen is None:
        lam, scores, loo = select_lambda(tree, embryos, training, held, fold)
    else:
        lam, scores, loo = chosen
    selected = monotonic()
    print(f"Fold {fold}: selected lambda = {lam}", flush=True)
    lower = field_cholesky(model, unknown) if lam else None
    joint = draw_components(model, n_samples, rng_for(fold, 100), lower=lower)
    independent = draw_components(model, n_samples, rng_for(fold, 101), independent=True)
    outputs = {}
    for arm, components, value in (("main", joint, lam), ("zero", joint, 0.),
                                    ("independent", independent, 0.)):
        draw = assemble_draw(model, unknown, components, value)
        outputs[arm] = full_products(model, draw)
    outputs["copy"] = stack_real_products(model, embryos, training)
    outputs["held"] = stack_real_products(model, embryos, held)
    # Effective rank of the training cloud is at most n_train-1.
    centered = model.path.reshape(len(training), -1) - model.path.reshape(len(training), -1).mean(axis=0)
    _, spectrum, basis = np.linalg.svd(centered, full_matrices=False)
    basis = basis[spectrum > spectrum[0]*1e-10]
    for arm, components, value in (("main", joint, lam), ("zero", joint, 0.),
                                    ("independent", independent, 0.)):
        draw = assemble_draw(model, unknown, components, value)
        d = draw.paths.reshape(n_samples, -1) - model.path.mean(axis=0).ravel()
        residual = d - (d @ basis.T) @ basis
        norm = np.sum(d*d, axis=1)
        outputs[arm]["unspanned"] = np.divide(np.sum(residual**2, axis=1), norm,
                                                out=np.zeros(n_samples), where=norm > 0)
    # A perfect zero distance is intrinsic to replaying each training point.
    outputs["copy"]["unspanned"] = np.zeros(len(training))
    outputs["held"]["unspanned"] = np.full(len(held), np.nan)
    manifest = dict(fold=fold, training=training, held=held, selected_lambda=lam, lambda_mean=scores,
                    lambda_inner=loo, roundtrip=roundtrip_errors, extensions=model.extensions,
                    missing_split_shares=model.missing_splits, clock_no_observed_division=int(unknown.sum()),
                    training_path_rank=len(basis), n_samples=n_samples,
                    preparation_seconds=prepared-begin, selection_seconds=selected-prepared,
                    generation_seconds=monotonic()-selected, random_purposes={"joint": 100, "independent": 101})
    return outputs, manifest


def variance(a):
    if len(a) < 2:
        return float("nan")
    return float(np.var(a, axis=0, ddof=1).mean())


def fold_stage_metrics(train, truth, candidates):
    common, center = training_centers(train)
    t = comparable(train, common, center)
    y = comparable(truth, common, center)
    x = comparable(candidates, common, center)
    distance = cdist(center, center)
    np.fill_diagonal(distance, np.inf)
    nearest = np.median(distance.min(axis=1))
    pairs = np.argwhere(np.triu(distance < 1.6*nearest, 1))
    x_neighbors = np.linalg.norm(x[:, pairs[:, 0]]-x[:, pairs[:, 1]], axis=2)
    y_neighbors = np.linalg.norm(y[:, pairs[:, 0]]-y[:, pairs[:, 1]], axis=2)
    threshold = .5*nearest
    close = []
    denominators = []
    for frame in candidates:
        point = frame[np.isfinite(frame[:, 0])]
        d = cdist(point, point)
        np.fill_diagonal(d, np.inf)
        close.append(int((d.min(axis=1) < threshold).sum()))
        denominators.append(len(point))
    xmat, ymat, tmat = (pos.reshape(len(pos), -1)/np.sqrt(len(center)) for pos in (x, y, t))
    ener = (0. if np.shares_memory(candidates, truth) else
            2*cdist(xmat, ymat).mean() - pdist(xmat).mean() - pdist(ymat).mean())
    actual = np.isfinite(candidates[..., 0])
    observed = np.isfinite(truth[..., 0])
    intersection = actual.astype(np.int16) @ observed.astype(np.int16).T
    union = actual.sum(axis=1)[:, None]+observed.sum(axis=1)-intersection
    return dict(energy=float(ener), neighbor_variance=variance(x_neighbors),
                real_neighbor_variance=variance(y_neighbors), n_neighbor_pairs=len(pairs),
                overlap=[float(v/n) for v, n in zip(close, denominators, strict=True)],
                overlap_cell=float(sum(close)/sum(denominators)), close_threshold_um=float(threshold),
                median_nearest=float(np.median(cdist(xmat, tmat).min(axis=1))),
                real_median_nearest=float(np.median(cdist(ymat, tmat).min(axis=1))),
                real_nearest_by_embryo=cdist(ymat, tmat).min(axis=1).tolist(),
                missing_common=float((~np.isfinite(candidates[:, common, 0])).mean()),
                outside_common=float(np.isfinite(candidates[:, ~common, 0]).sum()
                                     / np.isfinite(candidates[..., 0]).sum()),
                roster_jaccard=float((intersection/union).mean()), common_names=int(common.sum()))


def finite_mean(values):
    a = np.asarray(values, dtype=float)
    good = a[np.isfinite(a)]
    return float(good.mean()) if len(good) else float("nan")


def cycle_variances(values):
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    ave = np.divide(np.where(valid, values, 0.).sum(axis=0), n,
                    out=np.zeros(values.shape[1]), where=n > 0)
    return np.divide(np.where(valid, (values-ave)**2, 0.).sum(axis=0), n-1,
                     out=np.full(values.shape[1], np.nan), where=n > 1)


def measured_mean(values, axis):
    a = np.asarray(values)
    known = np.isfinite(a)
    count = known.sum(axis=axis)
    return np.divide(np.where(known, a, 0.).sum(axis=axis), count,
                     out=np.full(np.shape(count), np.nan), where=count > 0)


def summarize_arm(folds, arm, drop=None):
    fold_rows = []
    for index, fold in enumerate(folds):
        if not fold:
            continue
        train = fold["copy"]
        real = fold["held"]
        if drop and index == drop[0]:
            real = {k: np.delete(v, drop[1], axis=0) for k, v in real.items()}
        data = real if arm == "held" else fold[arm]
        stages = [fold_stage_metrics(train["stage"][:, j], real["stage"][:, j], data["stage"][:, j])
                  for j in range(len(STAGES))]
        fold_rows.append(dict(stages=stages, valid=float((~data["checks"].any(axis=1)).mean()),
                              n=len(data["checks"]), losses=data["checks"].sum(axis=0).tolist(),
                              stage_mean=data["stage_frames"].mean(axis=0),
                              stage_real_mean=real["stage_frames"].mean(axis=0),
                              stage_var=data["stage_frames"].var(axis=0, ddof=1),
                              stage_real_var=real["stage_frames"].var(axis=0, ddof=1),
                              gap_var=variance(data["gap"]), gap_real_var=variance(real["gap"]),
                              motion=np.mean(data["motion"], axis=0), real_motion=np.mean(real["motion"], axis=0),
                              unspanned=finite_mean(data["unspanned"]),
                              cycle=cycle_variances(data["clocks"]), cycle_real=cycle_variances(real["clocks"]),
                              split=cycle_variances(data["split"]), split_real=cycle_variances(real["split"]),
                              root_share=data["roots"].mean(axis=0),
                              split_mean=measured_mean(data["split"], axis=0)))
    def average(key):
        return np.mean([row[key] for row in fold_rows], axis=0)

    def average_measured(key):
        return measured_mean([row[key] for row in fold_rows], axis=0)

    def stages(key):
        return np.asarray([[row[key] for row in fold["stages"]] for fold in fold_rows])

    def stdev_ratio(values, references):
        return np.sqrt(np.divide(values, references, out=np.full(np.shape(values), np.nan),
                                 where=np.asarray(references) > 0))

    return dict(
        legal=average("valid"), n_generated=sum(f["n"] for f in fold_rows),
        failures_by_reason=np.sum([row["losses"] for row in fold_rows], axis=0),
        stage_mean_diff_frames=average("stage_mean")-average("stage_real_mean"),
        stage_sd_ratio=stdev_ratio(average("stage_var"), average("stage_real_var")),
        AB_gap_sd_ratio=stdev_ratio(average("gap_var"), average("gap_real_var")),
        neighbor_sd_ratio=stdev_ratio(stages("neighbor_variance").mean(axis=0), stages("real_neighbor_variance").mean(axis=0)),
        motion_ratio=average("motion")/average("real_motion"),
        motion_um=average("motion"), true_motion_um=average("real_motion"),
        novelty_ratio=float(np.mean(stages("median_nearest").mean(axis=0)/stages("real_median_nearest").mean(axis=0))),
        novelty_stage_ratio=stages("median_nearest").mean(axis=0)/stages("real_median_nearest").mean(axis=0),
        energy_stages=stages("energy").mean(axis=0), energy_fold=stages("energy").mean(axis=1),
        energy=float(stages("energy").mean()), out_of_training_path_space=finite_mean([f["unspanned"] for f in fold_rows]),
        close_cells=stages("overlap_cell").mean(axis=0),
        close_embryos=np.array([[np.mean(row["overlap"]) for row in f["stages"]] for f in fold_rows]).mean(axis=0),
        missing_common=stages("missing_common").mean(axis=0), outside_common=stages("outside_common").mean(axis=0),
        roster_jaccard=stages("roster_jaccard").mean(axis=0),
        cycle_sd_ratio=stdev_ratio(average_measured("cycle"), average_measured("cycle_real")),
        split_sd_ratio=stdev_ratio(average_measured("split"), average_measured("split_real")),
        root_volume_share=average("root_share"), split_mean_share=average_measured("split_mean"),
        fold_details=[f["stages"] for f in fold_rows])


def jsonify(value):
    if isinstance(value, np.ndarray):
        return jsonify(value.tolist())
    if isinstance(value, (list, tuple)):
        return [jsonify(v) for v in value]
    if isinstance(value, dict):
        return {k: jsonify(v) for k, v in value.items()}
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def grade_summary(summary, selected):
    a = summary["main"]
    gates = ARRANGEMENT_GATES

    def bounded(x, key):
        lo, hi = gates[key]
        return bool(np.all((lo <= x) & (x <= hi)))

    better = int((a["energy_fold"] < summary["zero"]["energy_fold"]).sum())
    checks = {
        "legal": bool(a["legal"] >= gates["legal_min"]),
        "AB_gap_sd_ratio": bounded(a["AB_gap_sd_ratio"], "AB_gap_sd_ratio"),
        "stage_mean_frames": bool(np.all(np.abs(a["stage_mean_diff_frames"]) <= gates["stage_mean_max_diff_frames"])),
        "stage_sd_ratio": bounded(a["stage_sd_ratio"], "stage_sd_ratio"),
        "neighbor_sd_ratio": bounded(a["neighbor_sd_ratio"], "neighbor_sd_ratio"),
        "motion_ratio": bounded(a["motion_ratio"][0], "displacement_ratio"),
        "novelty_ratio": bool(a["novelty_ratio"] >= gates["novelty_min"]),
        "energy_vs_independent": bool(a["energy"] < summary["independent"]["energy"]),
        "energy_vs_zero": not any(selected) or better >= gates["energy_zero_min_folds_if_positive"],
    }
    failures = [key for key, passed in checks.items() if not passed]
    return dict(decision="部分" if failures else "过", failed_checks=failures, checks=checks,
                lower_energy_than_zero_folds=better, selected_lambda=selected)


def radial_summary(folds):
    rows = []
    for arm in ARMS:
        max_frames = max(len(item[arm]["radial"][0]) for item in folds if item)
        for f in range(max_frames):
            for j, lineage in enumerate(RADIAL_LINEAGES):
                pools = []
                for item in folds:
                    if item and f < item[arm]["radial"].shape[1]:
                        x = item[arm]["radial"][:, f, j]
                        pools.append(x[np.isfinite(x)])
                valid = [x for x in pools if len(x)]
                if valid:
                    rows.append(dict(arm=arm, frame=f, time_min=f*DT, lineage=lineage,
                                     n=sum(map(len, valid)),
                                     mean=finite_mean([x.mean() for x in valid]),
                                     sd=np.sqrt(finite_mean([x.var(ddof=1) for x in valid if len(x)>1]))))
    return pd.DataFrame(rows)
