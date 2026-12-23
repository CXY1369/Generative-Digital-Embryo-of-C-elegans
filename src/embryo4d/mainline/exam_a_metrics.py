"""Lineage clocks and contact/shape measurements for Exam A development."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import comb, floor, pi, sqrt

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes, mesh_surface_area

from embryo4d.geometry.power_formal import filled_domain


@dataclass(frozen=True)
class Division:
    frame: int
    mother: str
    daughters: tuple[str, str]


@dataclass(frozen=True)
class Window:
    family: str
    index: int
    pre: int
    post: int


NETWORK_METRICS = ("area_change", "jaccard", "neighbor_tv")
SHAPE_METRICS = ("volume_ratio", "sphericity", "elongation", "Ea_depth", "Ep_depth")
DIVISION_METRICS = ("daughter_share", "division_volume_ratio")


def event_schedule(initial, divisions, first, last, target=50):
    """Apply a lineage-only event stream through the first target-size frame."""
    by_frame = {t: list(group) for t, group in groupby(
        sorted(divisions, key=lambda event: event.frame), key=lambda event: event.frame
    )}
    active = set(initial)
    snapshots = {}
    start = None
    applied = []
    for t in range(first, last + 1):
        pending = by_frame.get(t, []).copy()
        while pending:
            ready = [event for event in pending if event.mother in active]
            if not ready:
                raise ValueError(f"unknown dividing mothers in frame {t}: {pending}")
            for event in ready:
                active.remove(event.mother)
                if any(d in active for d in event.daughters):
                    raise ValueError(f"duplicate daughter in frame {t}: {event}")
                active.update(event.daughters)
                applied.append(event)
                pending.remove(event)
        snapshots[t] = frozenset(active)
        if len(active) == 4:
            start = t
        if len(active) >= target and start is not None:
            return snapshots, tuple(applied), start, t
    raise ValueError(f"lineage does not cover the four-to-{target}-cell study")


def plan_windows(active, divisions, start, finish, dt_min):
    """Build complete fixed-clock windows and quiet intervals between rounds."""
    windows = []
    for minutes in (5, 10):
        index = 1
        pre = start
        while True:
            post = start + floor(index * minutes / dt_min + 0.5)
            if post > finish:
                break
            if post > pre:
                windows.append(Window(f"{minutes}min", index, pre, post))
            pre = post
            index += 1
    waves = []
    for t in sorted({event.frame for event in divisions}):
        if not start < t <= finish:
            continue
        if waves and t == waves[-1][1] + 1:
            waves[-1][1] = t
        else:
            waves.append([t, t])
    for index, (wave, next_wave) in enumerate(zip(waves, waves[1:]), 1):
        pre, post = wave[1], next_wave[0] - 1
        if pre < post:
            windows.append(Window("rounds", index, pre, post))
    if any(w.pre not in active or w.post not in active for w in windows):
        raise ValueError("event clock is missing a planned endpoint")
    return windows


def window_shift_status(window, pre, post, start, finish, divisions):
    if pre < start or post > finish:
        return "outside_stage"
    if pre >= post:
        return "endpoint_order"
    if window.family == "rounds" and any(pre < event.frame <= post for event in divisions):
        return "crosses_division"
    return "scored"


def root_groups(roots, leaves, divisions, frame):
    """Map expected live leaves to the reference start roots still ancestral to them."""
    ancestry = {child: event.mother for event in divisions if event.frame <= frame
                for child in event.daughters}
    mapped = defaultdict(set)
    for leaf in leaves:
        node = leaf
        while node not in roots and node in ancestry:
            node = ancestry[node]
        if node in roots:
            mapped[node].add(leaf)
    return dict(mapped)


def covered_roots(groups, observed):
    return {root for root, leaves in groups.items() if leaves <= observed}


def mapped_areas(areas, groups, roots, threshold):
    """Threshold each physical edge before summing it on the root graph."""
    aliases = {leaf: root for root in roots for leaf in groups[root]}
    mapped = defaultdict(float)
    internal = 0.0
    for (a, b), value in areas.items():
        if value >= threshold and a in aliases and b in aliases:
            x, y = aliases[a], aliases[b]
            if x == y:
                internal += value
            else:
                mapped[tuple(sorted((x, y)))] += value
    return dict(mapped), internal


def network_metrics(before, after, nodes):
    """Compute all three network distances and sparse binary decompositions."""
    sums_before = defaultdict(float)
    sums_after = defaultdict(float)
    keys = sorted(before.keys() | after.keys())
    absolute = maximum = switch_area = 0.
    gains = losses = 0
    for a, b in keys:
        p, q = before.get((a, b), 0.), after.get((a, b), 0.)
        absolute += abs(q - p)
        maximum += max(p, q)
        if not p or not q:
            gains += not p and q > 0
            losses += p > 0 and not q
            switch_area += abs(q - p)
        for cell in (a, b):
            sums_before[cell] += p
            sums_after[cell] += q
    total = sum(before.values())
    tv = defaultdict(float)
    for a, b in keys:
        p, q = before.get((a, b), 0.), after.get((a, b), 0.)
        for cell in (a, b):
            u = p / sums_before[cell] if sums_before[cell] else 0.
            v = q / sums_after[cell] if sums_after[cell] else 0.
            tv[cell] += abs(u - v) * 0.5
    for cell in tv:
        if not sums_before[cell] or not sums_after[cell]:
            tv[cell] = 1.
    return dict(area_change=absolute / total if total else None,
                jaccard=absolute / maximum if maximum else None,
                neighbor_tv=float(np.mean(list(tv.values()))) if tv else None,
                start_area=total, end_area=sum(after.values()), union_area=maximum,
                absolute_area=absolute, switch_area=switch_area,
                binary_area_fraction=switch_area / absolute if absolute else None,
                gains=gains, losses=losses, possible_losses=len(before),
                possible_gains=comb(len(nodes), 2) - len(before), neighbor_nodes=len(tv))


def signed_shell(mask, spacing):
    """Signed distance with the zero set halfway between opposite voxel centers."""
    padded = np.pad(mask, 1)
    inside = ndimage.distance_transform_edt(padded, sampling=spacing)[1:-1, 1:-1, 1:-1]
    outside = ndimage.distance_transform_edt(~padded, sampling=spacing)[1:-1, 1:-1, 1:-1]
    return np.where(mask, inside - spacing / 2, -outside + spacing / 2)


def initial_shells(raw, spacings):
    baseline = ndimage.binary_fill_holes(filled_domain(raw))
    shells = {}
    for spacing in spacings:
        stride = round(spacing / 0.25)
        foreground = baseline[::stride, ::stride, ::stride]
        mask = ndimage.distance_transform_edt(~foreground, sampling=spacing) <= 1.
        shells[spacing] = signed_shell(mask, spacing)
    return shells


def cell_geometry(labels, names, spacing, shell, *, shapes=True):
    """Volumes and optional unsmoothed shape reads on the sampled label grid."""
    if not shapes:
        return {names[i]: dict(volume=n*spacing**3) for i, n in enumerate(np.bincount(labels.ravel()))
                if i in names and n}
    records = {}
    for label, region in enumerate(ndimage.find_objects(labels), 1):
        if region is None or label not in names:
            continue
        region_labels = labels[region] == label
        points = np.column_stack(np.nonzero(region_labels)).astype(float)
        volume = len(points) * spacing ** 3
        local_center = points.mean(axis=0)
        center = local_center + [axis.start for axis in region]
        centered = points - local_center
        eigenvalues = np.linalg.eigvalsh(centered.T @ centered / len(points))
        aspect = sqrt(eigenvalues[-1] / eigenvalues[0]) if eigenvalues[0] > 1e-12 else None
        vertices, faces, _, _ = marching_cubes(np.pad(region_labels, 1), 0.5,
                                                spacing=(spacing,) * 3, allow_degenerate=False)
        surface = float(mesh_surface_area(vertices, faces))
        sphere = pi**(1/3) * (6*volume)**(2/3) / surface if surface and aspect is not None else None
        depth = (float(ndimage.map_coordinates(shell, center[:, None], order=1, mode="nearest")[0])
                 if shell is not None and names[label] in {"Ea", "Ep"} else None)
        records[names[label]] = dict(volume=volume, sphericity=sphere, elongation=aspect,
                                    depth=depth, surface=surface, x=center[0]*spacing,
                                    y=center[1]*spacing, z=center[2]*spacing)
    return records


def shape_changes(pre, post, cells):
    changes = {name: {} for name in SHAPE_METRICS}
    for cell in sorted(cells & pre.keys() & post.keys()):
        a, b = pre[cell], post[cell]
        values = dict(volume_ratio=b["volume"] / a["volume"] - 1)
        for feature in ("sphericity", "elongation", "depth"):
            if a[feature] is not None and b[feature] is not None:
                key = f"{cell}_depth" if feature == "depth" else feature
                values[key] = b[feature] - a[feature]
        for key, signed in values.items():
            changes[key][cell] = (abs(signed), signed)
    return changes


def division_changes(mother, first, second):
    if mother is None or first is None or second is None or min(mother, first, second) <= 0:
        return None
    total = first + second
    return first / total, second / total, total / mother


def observed_division_endpoints(event, presence, start, finish):
    """V1 geometry endpoints, with the common birth frame used only as a clock."""
    daughter_names = set(event.daughters)
    relevant = {t: cells for t, cells in presence.items() if start <= t <= finish}
    pre = max((t for t, cells in relevant.items() if event.mother in cells), default=None)
    post = min((t for t, cells in relevant.items() if daughter_names <= cells), default=None)
    if pre is None or post is None:
        return pre, post, "missing_mother" if pre is None else "missing_daughters"
    if max(abs(pre - event.frame), abs(post - event.frame)) > 2:
        return pre, post, "outside_birth_tolerance"
    if pre >= post or daughter_names & relevant[pre] or event.mother in relevant[post]:
        return pre, post, "overlapping_labels"
    return pre, post, "scored"
