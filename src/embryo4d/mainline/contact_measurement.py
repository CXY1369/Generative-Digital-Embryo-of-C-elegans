"""Measure connected interfaces on the same physical label grid for any source."""

from dataclasses import dataclass
from math import floor, isclose, isfinite

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

Pair = tuple[str, str]


@dataclass(frozen=True)
class ContactArea:
    largest_um2: float
    total_um2: float
    present: bool


@dataclass(frozen=True)
class ContactMeasurement:
    cells: frozenset[str]
    contacts: dict[Pair, ContactArea]


@dataclass(frozen=True)
class Faces:
    pairs: np.ndarray
    origins: np.ndarray
    axes: np.ndarray


def _ray_faces(grid, maximum_gap, base):
    """Find opposing labels along grid axes and record the intervening background."""
    shape = grid.shape
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    lattice = np.array([(shape[1] + 1) * (shape[2] + 1), shape[2] + 1, 1])
    direct = []
    bridges = []
    for axis, size in enumerate(shape):
        oriented = np.moveaxis(grid, axis, 0)
        order = [axis, *(a for a in range(3) if a != axis)]
        for gap in range(min(maximum_gap, size - 2) + 1):
            distance = gap + 1
            left, right = oriented[:-distance], oriented[distance:]
            valid = (left > 0) & (right > 0) & (left != right)
            for step in range(1, distance):
                valid &= oriented[step:step + len(left)] == 0
            coords = np.nonzero(valid)
            if not len(coords[0]):
                continue
            a = left[coords].astype(np.int64, copy=False)
            b = right[coords].astype(np.int64, copy=False)
            pairs = np.minimum(a, b) * base + np.maximum(a, b)
            # Snap to the nearest voxel face, choosing the lower coordinate on a tie.
            face_step = 1 + gap // 2
            origins = sum(coords[i] * lattice[k] for i, k in enumerate(order))
            faces = Faces(pairs, origins + face_step * lattice[axis],
                          np.full(len(a), axis, dtype=np.int8))
            if not gap:
                direct.append(faces)
                continue
            first = sum(coords[i] * strides[k] for i, k in enumerate(order))
            sites = first[:, None] + strides[axis] * np.arange(1, distance)
            bridges.append((gap, faces, sites, a, b))
    return direct, bridges, lattice


def _accepted_bridges(grid, bridges, maximum_gap):
    """Reject crossing rays that disagree and rays bordering a third label."""
    selected = [item for item in bridges if item[0] <= maximum_gap]
    if not selected:
        return []
    sites = np.concatenate([sites.ravel() for _, _, sites, _, _ in selected])
    codes = np.concatenate([np.repeat(faces.pairs, gap) for gap, faces, *_ in selected])
    unique, inverse = np.unique(sites, return_inverse=True)
    smallest = np.full(len(unique), np.iinfo(np.int64).max, dtype=np.int64)
    largest = np.zeros(len(unique), dtype=np.int64)
    np.minimum.at(smallest, inverse, codes)
    np.maximum.at(largest, inverse, codes)
    ambiguous = smallest != largest
    flat = grid.ravel()
    coords = np.unravel_index(unique, grid.shape)
    strides = np.array([grid.shape[1] * grid.shape[2], grid.shape[2], 1])
    neighboring_labels = []
    for axis, stride in enumerate(strides):
        for step in (-1, 1):
            inside = (coords[axis] + step >= 0) & (coords[axis] + step < grid.shape[axis])
            neighbor = np.zeros(len(unique), dtype=grid.dtype)
            neighbor[inside] = flat[unique[inside] + step * stride]
            neighboring_labels.append(neighbor)

    accepted = []
    offset = 0
    for gap, faces, sites, a, b in selected:
        indices = inverse[offset:offset + sites.size].reshape(sites.shape)
        blocked = ambiguous[indices]
        for neighbor in neighboring_labels:
            label = neighbor[indices]
            blocked |= (label > 0) & (label != a[:, None]) & (label != b[:, None])
        keep = ~blocked.any(axis=1)
        accepted.append(Faces(faces.pairs[keep], faces.origins[keep], faces.axes[keep]))
        offset += sites.size
    return accepted


def _patch_areas(parts, lattice, shape, base, names, spacing):
    if not parts:
        return {}
    pairs = np.concatenate([part.pairs for part in parts])
    if not len(pairs):
        return {}
    origins = np.concatenate([part.origins for part in parts])
    axes = np.concatenate([part.axes for part in parts])
    codes, pair_index = np.unique(pairs, return_inverse=True)
    # Pair-specific edge IDs connect shared full edges, including perpendicular ones.
    tangents = np.array([[1, 2], [0, 2], [0, 1]])[axes]
    edge_domain = int(np.prod(np.array(shape) + 1))
    prefix = (pair_index * 3 + tangents[:, 0]) * edge_domain + origins
    other = (pair_index * 3 + tangents[:, 1]) * edge_domain + origins
    edges = np.column_stack((prefix, prefix + lattice[tangents[:, 1]],
                             other, other + lattice[tangents[:, 0]])).ravel()
    order = np.argsort(edges)
    linked = edges[order[:-1]] == edges[order[1:]]
    left, right = order[:-1][linked] // 4, order[1:][linked] // 4
    graph = coo_matrix((np.ones(len(left), dtype=np.int8), (left, right)),
                       shape=(len(pairs), len(pairs))).tocsr()
    _, components = connected_components(graph, directed=False)
    component_sizes = np.bincount(components)
    largest = np.zeros(len(codes), dtype=int)
    np.maximum.at(largest, pair_index, component_sizes[components])
    totals = np.bincount(pair_index)
    areas = {}
    for index, code in enumerate(codes):
        a, b = divmod(int(code), base)
        if a in names and b in names:
            key = tuple(sorted((names[a], names[b])))
            area = spacing ** 2
            areas[key] = (float(largest[index] * area), float(totals[index] * area))
    return areas


def measure_grid(labels, voxel_um, names, *, resolution_um, gaps_um):
    """Return sampled cell coverage and largest/total areas for each requested gap."""
    if (not isfinite(voxel_um) or voxel_um <= 0 or not isfinite(resolution_um)
            or resolution_um < voxel_um):
        raise ValueError("resolutions must be finite and at least the native voxel size")
    stride = round(resolution_um / voxel_um)
    if not isclose(stride * voxel_um, resolution_um):
        raise ValueError("sampling resolution must be a native voxel-size multiple")
    gaps = tuple(gaps_um)
    if not gaps or any(not isfinite(gap) or gap < 0 for gap in gaps):
        raise ValueError("gap widths must be finite and nonnegative")
    if labels.ndim != 3 or labels.dtype.kind not in "iu":
        raise ValueError("labels must be a 3D integer array")
    if len(set(names.values())) != len(names):
        raise ValueError("cell names must identify one label each")
    grid = labels[::stride, ::stride, ::stride]
    if not grid.size or not grid.any():
        return frozenset(), {gap: {} for gap in gaps}
    if grid.min() < 0:
        raise ValueError("labels must be nonnegative")
    occupied = grid != 0
    bounding = []
    for axis in range(3):
        indices = np.flatnonzero(occupied.any(axis=tuple(a for a in range(3) if a != axis)))
        bounding.append(slice(indices[0], indices[-1] + 1))
    grid = np.ascontiguousarray(grid[tuple(bounding)])
    labels_present = (np.unique(grid) if grid.max() > 65535
                      else np.flatnonzero(np.bincount(grid.ravel().astype(np.int64, copy=False))))
    cells = frozenset(names[code] for code in labels_present if code > 0 and code in names)
    if grid.max() > np.iinfo(np.int32).max:
        lookup = np.unique(grid)
        grid = np.searchsorted(lookup, grid) + int(lookup[0] != 0)
        names = {int(np.searchsorted(lookup, code)) + int(lookup[0] != 0): names[code]
                 for code in lookup if code > 0 and code in names}
    widths = {gap: floor(gap / resolution_um + 1e-12) for gap in gaps}
    base = int(grid.max()) + 1
    direct, bridges, lattice = _ray_faces(grid, max(widths.values()), base)
    results = {}
    for width in sorted(set(widths.values())):
        patches = direct + _accepted_bridges(grid, bridges, width)
        results[width] = _patch_areas(patches, lattice, grid.shape, base, names, resolution_um)
    return cells, {gap: results[width] for gap, width in widths.items()}


def measure_contacts(labels, voxel_um, names, *, threshold_um2=2.0, gap_um=0.5,
                     resolution_um=None):
    """Return named-pair contact areas and threshold calls on a fixed-origin grid.

    A covered pair absent from contacts has zero area. Pairs with a missing cell
    are uncovered. Gap width is intervening sampled voxels times sample spacing.
    """
    if not isfinite(threshold_um2) or threshold_um2 <= 0:
        raise ValueError("area threshold must be finite and positive")
    spacing = voxel_um if resolution_um is None else resolution_um
    cells, areas = measure_grid(labels, voxel_um, names, resolution_um=spacing, gaps_um=[gap_um])
    return ContactMeasurement(cells, {
        pair: ContactArea(largest, total, largest >= threshold_um2)
        for pair, (largest, total) in areas[gap_um].items()
    })
