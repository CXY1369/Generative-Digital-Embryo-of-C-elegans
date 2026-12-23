"""Leave-one-embryo-out predictors for the CShaper Exam A development trial."""

from dataclasses import dataclass
from itertools import combinations
from math import floor
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import ndimage

from embryo4d.baselines.l2 import _positive_daughter_is_d1, sample_vmf_3d
from embryo4d.eval.three_arm_driver import Schedule
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.geometry.free_power import assign_free, free_power
from embryo4d.geometry.power_formal import filled_domain
from embryo4d.mainline import exam_a_metrics as metrics
from embryo4d.mainline.contact_measurement import measure_grid
from embryo4d.mainline.r1 import FixedShell, ShellPropagator, SPACING, TRAJECTORY_ID
from embryo4d.models import shape_feedback, three_arm
from embryo4d.registration.body_axes import FOUR_CELLS, compute_body_axis_transform

GRID = .25
GAP = .5
THRESHOLD = 2.
ARMS = ("frequency", "lookup_power", "hold", "force_on", "force_off")
MEASURES = ("jaccard", "neighbor_tv", "sphericity", "elongation", "daughter_share",
            "Ea_depth", "Ep_depth")


@dataclass(frozen=True)
class TrainingFrame:
    embryo: str
    frame: int
    count: int
    age: int
    present: set
    areas: dict
    sites: dict


def _rank(row, count, age):
    return abs(row.count - count), abs(row.age - age), row.frame


def contact_lookup(frames, held, names, count, age, threshold=THRESHOLD):
    """Average one nearest-stage read per eligible training embryo, including zeros."""
    edges, support, exact = {}, {}, {}
    ordered = sorted((row for row in frames if row.embryo != held),
                     key=lambda row: _rank(row, count, age))
    for pair in combinations(sorted(names), 2):
        a, b = pair
        reads = {}
        for row in ordered:
            if row.embryo not in reads and a in row.present and b in row.present:
                area = row.areas.get(pair, 0.)
                reads[row.embryo] = area if area >= threshold else 0., row.count == count
        if reads:
            areas, same = zip(*reads.values(), strict=True)
            edges[pair] = float(np.mean(areas)), float(np.mean(np.asarray(areas) > 0))
            support[pair] = len(reads)
            exact[pair] = sum(same)
    return edges, support, exact


def position_lookup(frames, held, names, count, age):
    ordered = sorted((row for row in frames if row.embryo != held),
                     key=lambda row: _rank(row, count, age))
    sites, counts = {}, {}
    for name in names:
        reads = {}
        for row in ordered:
            if row.embryo not in reads and name in row.sites:
                reads[row.embryo] = row.sites[name]
        if reads:
            sites[name] = np.mean(list(reads.values()), axis=0)
            counts[name] = len(reads)
    return sites, counts


def split_region(grid, mother, children, direction, share):
    """Cut a discrete mother region at the fitted split quantile on the R1 axis."""
    box = ndimage.find_objects(grid == mother, max_label=1)[0]
    local = grid[box]
    indices = np.nonzero(local == mother)
    size = len(indices[0])
    if size < 2:
        raise ValueError("mother region has fewer than two voxels")
    projections = sum(axis * component for axis, component in zip(indices, direction, strict=True))
    order = np.argsort(projections, kind="stable")
    first = min(size - 1, max(1, floor(size * share + .5)))
    ordered_indices = tuple(axis[order] for axis in indices)
    local[ordered_indices] = np.repeat(children[::-1], (size - first, first))
    return first, size - first


def daughter_groups(divisions, leaves, frame, *, ancestry=None):
    """Retain a pair of terminal descendant sets for each intra-window division."""
    result = {}
    for event in divisions:
        if event.frame <= frame:
            branch = metrics.root_groups(set(event.daughters), leaves, ancestry if ancestry is not None else divisions, frame)
            if all(daughter in branch for daughter in event.daughters):
                result[event.mother] = tuple(branch[daughter] for daughter in event.daughters)
    return result


def daughter_shares(groups, geometry):
    result = {}
    for mother, (first, second) in groups.items():
        if first | second <= geometry.keys():
            a, b = (sum(geometry[name]["volume"] for name in branch) for branch in (first, second))
            result[mother] = a / (a + b)
    return result


def replay(prop, schedule, stage_start):
    """Use the Step 1 4+4 substeps, anchoring radius lookup at the common stage clock."""
    state = prop.start(list(schedule.t0_names), schedule.t0_pos)
    for frame in range(schedule.frame_t0, schedule.f50):
        time = (frame + 1 - stage_start) * three_arm.DT_MIN
        prop.substeps(state, time, 4)
        batch = schedule.batches.get(frame, ())
        if batch:
            prop.divide(state, list(batch), schedule.embryo, frame, TRAJECTORY_ID)
        prop.substeps(state, time, 4)
        prop.finish_step(state, time)
        if tuple(state.names) != schedule.names_by_frame[frame + 1]:
            raise ValueError(f"R1 roster differs from schedule after frame {frame}")
    return state.pos


def in_body(points_um, transform):
    return ((np.asarray(points_um) - np.asarray(transform["origin_um"]))
            @ np.asarray(transform["rotation_seg_to_body"]).T)


def segmentation_axes(embryo, frame, geometry):
    """Apply the existing anatomical axis convention to the four segmented founders."""
    points = pd.DataFrame([
        dict(frame=frame, cell=name, **{f"seg_{k}": geometry[name][k] for k in "xyz"})
        for name in FOUR_CELLS
    ])
    volumes = np.array([geometry[name]["volume"] for name in FOUR_CELLS])
    x, y, z = np.average(points[["seg_x", "seg_y", "seg_z"]], axis=0, weights=volumes)
    foreground = pd.DataFrame([dict(frame=frame, fg_x=x, fg_y=y, fg_z=z,
                                    fg_n_voxels=round(volumes.sum() / GRID**3))])
    tx = compute_body_axis_transform(embryo, points, foreground, max_axis_frames=1)
    return dict(origin_um=tx.origin_um, rotation_seg_to_body=tx.rotation_3x3)


def crop(raw):
    """Retain a halo around all regions on a 1 µm lattice anchored at voxel zero."""
    box = ndimage.find_objects(raw > 0, max_label=1)[0]
    stride = round(SPACING / GRID)
    low = [max(0, (a.start - 8) // stride * stride) for a in box]
    return tuple(slice(lo, min(n, a.stop + 8)) for lo, a, n in zip(low, box, raw.shape, strict=True))


def raw_sites(raw, codes, names):
    boxes = ndimage.find_objects(raw)
    sites, counts = [], {}
    for name in names:
        code = codes[name]
        box = boxes[code - 1] if code <= len(boxes) else None
        if box is None:
            raise ValueError(f"starting label {name} absent")
        points = np.nonzero(raw[box] == code)
        sites.append([(axis.mean() + dim.start) * GRID for axis, dim in zip(points, box, strict=True)])
        counts[name] = len(points[0])
    return sites, counts


def start_schedule(embryo, window, active, events, sites):
    roster = {frame: tuple(sorted(active[frame])) for frame in range(window.pre, window.post + 1)}
    batches = {}
    for frame, mother, a, b, axis in events:
        if window.pre < frame <= window.post:
            batches.setdefault(frame - 1, []).append((mother, a, b, axis))
    return Schedule(embryo, window.pre, window.post, roster[window.pre], sites, batches, roster)


def hold_grid(raw, schedule, fit, shares, transform, codes):
    grid = raw.copy()
    rotation = np.asarray(transform["rotation_seg_to_body"])
    for frame, batch in sorted(schedule.batches.items()):
        for mother, a, b, axis in batch:
            params = fit.gen._get_div_params(mother, *three_arm.lookup_meta(fit, mother), axis)
            rng = three_arm.event_rng(TRAJECTORY_ID, schedule.embryo, frame, mother, "axis")
            direction = sample_vmf_3d(params["mu"], params["kappa"], rng)
            if not _positive_daughter_is_d1(a, b, axis):
                direction = -direction
            share = shares.get(mother, (np.nan, 0))[0]
            split_region(grid, codes[mother], (codes[a], codes[b]), direction @ rotation,
                         share if np.isfinite(share) else .5)
    return grid


class PowerGeometry:
    """Fit the Step 1 power weights at 1 µm and evaluate the same cells at 0.25 µm."""

    def __init__(self, raw, transform):
        foreground = ndimage.binary_fill_holes(filled_domain(raw))
        self.mask = ndimage.distance_transform_edt(~foreground, sampling=GRID) <= 1.
        stride = round(SPACING / GRID)
        self.projector = FixedShell(self.mask[::stride, ::stride, ::stride], transform)
        self.points = in_body(np.argwhere(self.mask) * GRID, transform)

    def partition(self, names, sites, counts, codes):
        if geom.check_sites(sites):
            return None, dict(status="invalid_sites")
        targets = shape_feedback.solver_targets(
            {name: counts[name] * (GRID / SPACING)**3 for name in names}, names
        )
        weights, _, info = free_power(self.projector.points, sites, targets, SPACING**3, max_iter=60)
        if weights is None:
            return None, info
        assignment = np.concatenate([
            assign_free(self.points[i:i + 200_000], sites, weights)
            for i in range(0, len(self.points), 200_000)
        ])
        grid = geom.pred_label_grid(self.mask.shape, self.mask, assignment, names,
                                   {name: name for name in names}, codes)
        counts_realized = np.bincount(grid.ravel(), minlength=max(codes.values()) + 1)
        desired = np.array([counts[name] for name in names])
        realized = counts_realized[[codes[name] for name in names]]
        info["native_max_rel_volume_error"] = float(np.max(np.abs(realized - desired) / desired))
        info["native_empty_labels"] = int(np.count_nonzero(realized == 0))
        return grid, info


@dataclass
class Prediction:
    present: set
    areas: dict
    geometry: dict | None


def read_prediction(grid, dictionary, depth_shell):
    present, areas = measure_grid(grid, GRID, dictionary, resolution_um=GRID, gaps_um=(GAP,))
    geometry = metrics.cell_geometry(grid, dictionary, GRID, depth_shell)
    if geometry.keys() != present:
        raise ValueError("geometry/contact predicted coverage differs")
    return Prediction(present, {pair: area[0] for pair, area in areas[GAP].items()}, geometry)


def predict_geometry(embryo, window, stage_start, active, events, raw, depth_shell,
                     transform, codes, frames, fit, shares, run_r1):
    """This boundary only accepts held-out geometry from the current start frame."""
    roi = crop(raw)
    raw = raw[roi]
    depth_shell = depth_shell[roi]
    transform = transform | {"origin_um": np.asarray(transform["origin_um"])
                             - np.array([a.start * GRID for a in roi])}
    begin = sorted(active[window.pre])
    sites, initial_counts = raw_sites(raw, codes, begin)
    schedule = start_schedule(embryo, window, active, events, in_body(sites, transform))
    end = schedule.names_by_frame[window.post]
    targets, fallbacks = shape_feedback.propagate_counts(
        initial_counts, schedule.batches, window.pre, window.post, shares
    )
    dictionary = {code: name for name, code in codes.items()}
    predictions, diagnostics = {}, []
    started = perf_counter()
    static = hold_grid(raw, schedule, fit, shares, transform, codes)
    predictions["hold"] = read_prediction(static, dictionary, depth_shell)
    diagnostics.append(dict(arm="hold", status="ok", seconds=perf_counter() - started,
                            n_equal_share=fallbacks))
    started = perf_counter()
    shell = PowerGeometry(raw, transform)
    diagnostics.append(dict(arm="power_shell", status="ok", seconds=perf_counter() - started,
                            n_shell_native=len(shell.points)))
    lookup, coverage = position_lookup(frames, embryo, end, len(end), window.post - stage_start)
    anchor, _ = position_lookup(frames, embryo, begin, len(begin), window.pre - stage_start)
    known = [i for i, name in enumerate(begin) if name in anchor]
    models = {}
    if set(end) <= lookup.keys() and known:
        translate = np.mean([schedule.t0_pos[i] - anchor[begin[i]] for i in known], axis=0)
        models["lookup_power"] = np.array([lookup[name] + translate for name in end])
    else:
        diagnostics.append(dict(arm="lookup_power", status="missing_lookup", seconds=0.,
                                missing_names=";".join(sorted(set(end) - lookup.keys()))))
    if run_r1:
        models |= {"force_on": True, "force_off": False}
    for arm, model in models.items():
        started = perf_counter()
        try:
            positions = (replay(ShellPropagator(fit, shell.projector, model), schedule, stage_start)
                         if arm in {"force_on", "force_off"} else model)
            grid, info = shell.partition(end, positions, targets[window.post], codes)
            if grid is not None:
                predictions[arm] = read_prediction(grid, dictionary, depth_shell)
        except three_arm.Divergence as exc:
            info = dict(status="diverged", reason=str(exc))
        diagnostics.append(dict(arm=arm, seconds=perf_counter() - started, **info,
                                n_equal_share=fallbacks,
                                min_lookup_support=min(coverage.values(), default=0)
                                if arm == "lookup_power" else None))
    return predictions, diagnostics
