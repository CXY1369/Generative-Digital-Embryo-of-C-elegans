"""Deterministic membrane-gap filling on the native CShaper lattice."""

from math import isqrt

import numpy as np
from scipy import ndimage

GRID_UM = .25
CAVITY_RADIUS_UM = .75
MIN_CAVITY_CORE_VOXELS = 64


def _validate_grid(raw, domain):
    labels = np.asarray(raw)
    mask = np.asarray(domain, dtype=bool)
    if (labels.ndim != 3 or not labels.size or labels.shape != mask.shape
            or labels.dtype.kind not in "iu" or np.any(labels < 0)):
        raise ValueError("expected a nonempty three-dimensional integer label grid and matching domain")
    return labels, mask


def _named_ids(labels, dictionary):
    maximum = int(labels.max())
    observed = (np.flatnonzero(np.bincount(labels.ravel().astype(np.intp, copy=False)))
                if maximum <= 65535 else np.unique(labels))
    ids = [int(code) for code in observed if code]
    names = [dictionary[code] for code in ids if code in dictionary]
    if len(names) != len(ids) or len(set(names)) != len(names):
        raise ValueError("the label dictionary must identify every observed cell by a unique name")
    return np.asarray(ids, dtype=labels.dtype)


def _offsets_at_squared_distance(squared):
    radius = isqrt(squared)
    for x in range(-radius, radius + 1):
        yz = squared - x*x
        for y in range(-isqrt(yz), isqrt(yz) + 1):
            z_squared = yz - y*y
            z = isqrt(z_squared)
            if z*z == z_squared:
                yield (x, y, z)
                if z:
                    yield (x, y, -z)


def fill_labels(raw, dictionary, domain, distance_um):
    """Fill in-shell background to the EDT cutoff, with exact name-ordered ties."""
    labels, mask = _validate_grid(raw, domain)
    if not np.isfinite(distance_um) or distance_um < 0:
        raise ValueError("fill distance must be finite and nonnegative")
    if np.any(labels[~mask]):
        raise ValueError("original labels occupy sites outside the fixed domain")
    ids = _named_ids(labels, dictionary)
    result = labels.copy()
    if not len(ids) or distance_um < GRID_UM:
        return result

    possible = np.nonzero(mask & (labels == 0))
    if not len(possible[0]):
        return result
    nearest_points = ndimage.distance_transform_edt(labels == 0, return_distances=False,
                                                    return_indices=True)
    nearest = nearest_points[(slice(None), *possible)]
    squared_distance = np.sum((nearest - np.asarray(possible))**2, axis=0)
    cutoff_squared = (distance_um / GRID_UM)**2
    inside = squared_distance <= np.nextafter(cutoff_squared, np.inf)

    coords = np.asarray(possible)[:, inside]
    squared_distance = squared_distance[inside]
    chosen = labels[tuple(nearest[:, inside])]
    ordered_ids = np.asarray(sorted(map(int, ids), key=dictionary.__getitem__), dtype=ids.dtype)
    ranks = np.zeros(len(ids), dtype=np.intp)
    ranks[np.searchsorted(ids, ordered_ids)] = np.arange(len(ids))
    shape = np.asarray(labels.shape)

    # EDT's chosen site can depend on its axis convention. The only competing
    # labels are on the same integer squared-distance shell, so examine these
    # sites without another volume-wide transform or floating-point tie.
    for squared in np.unique(squared_distance):
        subset = np.flatnonzero(squared_distance == squared)
        points = coords[:, subset]
        best = chosen[subset]
        best_rank = ranks[np.searchsorted(ids, best)]
        for offset in _offsets_at_squared_distance(int(squared)):
            candidate = points + np.asarray(offset)[:, None]
            in_bounds = np.all((candidate >= 0) & (candidate < shape[:, None]), axis=0)
            locations = np.flatnonzero(in_bounds)
            alt = labels[tuple(candidate[:, locations])]
            occupied = alt > 0
            locations = locations[occupied]
            alt = alt[occupied]
            alt_rank = ranks[np.searchsorted(ids, alt)]
            better = alt_rank < best_rank[locations]
            best[locations[better]] = alt[better]
            best_rank[locations[better]] = alt_rank[better]
        chosen[subset] = best
    result[tuple(coords)] = chosen
    return result


def _cavity_cores(labels, domain, radius_um, min_core_voxels):
    """Return large deep components separated from the hard wall by shallow tissue gaps."""
    depth = ndimage.distance_transform_edt(labels == 0, sampling=GRID_UM)
    deep = domain & (labels == 0) & (depth >= radius_um)
    components, n = ndimage.label(deep)
    counts = np.bincount(components.ravel(), minlength=n + 1)
    at_wall = components[deep & ~ndimage.binary_erosion(domain)]
    retained = counts >= min_core_voxels
    retained[0] = False
    retained[np.unique(at_wall)] = False
    return retained[components], counts[retained]


def measure_gaps(raw, domain, *, cavity_radius_um=CAVITY_RADIUS_UM,
                 min_cavity_core_voxels=MIN_CAVITY_CORE_VOXELS):
    """Count background run widths between distinct cells along each positive axis.

    One ray is one prospective interfacial lattice face, not a count of all
    background voxels in the gap. A ray crossing a wall is excluded. Keep a
    separate count of rays whose interval does not cross an interior deep core.
    """
    labels, mask = _validate_grid(raw, domain)
    if np.any(labels[~mask]):
        raise ValueError("original labels occupy sites outside the fixed domain")
    if (not np.isfinite(cavity_radius_um) or cavity_radius_um <= 0
            or not isinstance(min_cavity_core_voxels, (int, np.integer)) or min_cavity_core_voxels < 1):
        raise ValueError("cavity radius and minimum core size must be positive")
    core, core_counts = _cavity_cores(labels, mask, cavity_radius_um, min_cavity_core_voxels)
    total = np.zeros(max(labels.shape), dtype=np.int64)
    membrane = np.zeros_like(total)
    for axis in range(labels.ndim):
        width = labels.shape[axis]
        axis_labels = np.moveaxis(labels, axis, -1).ravel()
        interior = np.moveaxis(mask, axis, -1).ravel()
        axial_core = np.moveaxis(core, axis, -1).ravel()
        occupied = axis_labels > 0

        # A wall site breaks an axial run even when there are labels on both sides.
        endpoints = np.flatnonzero(occupied | ~interior)
        left, right = endpoints[:-1], endpoints[1:]
        valid = ((left // width == right // width) & occupied[left] & occupied[right]
                 & (axis_labels[left] != axis_labels[right]))
        left, right = left[valid], right[valid]
        widths = right - left - 1
        total += np.bincount(widths, minlength=len(total))
        if core_counts.size:
            crossing_counts = np.cumsum(axial_core, dtype=np.int64)
            widths = widths[crossing_counts[right] == crossing_counts[left]]
        membrane += np.bincount(widths, minlength=len(total))
    rows = [dict(gap_voxels=int(k), gap_um=float(k * GRID_UM), faces=int(total[k]),
                 noncavity_faces=int(membrane[k])) for k in np.flatnonzero(total)]
    qc = dict(cavity_core_components=int(len(core_counts)),
              cavity_core_voxels=int(core_counts.sum()),
              largest_cavity_core_voxels=int(core_counts.max(initial=0)),
              cavity_crossing_faces=int((total - membrane).sum()),
              opposing_faces=int(total.sum()), noncavity_faces=int(membrane.sum()),
              domain_background_voxels=int(np.count_nonzero(mask & (labels == 0))))
    return rows, qc


def _direct_face_count(labels):
    total = 0
    for axis in range(labels.ndim):
        ordered = np.moveaxis(labels, axis, 0)
        a, b = ordered[:-1], ordered[1:]
        total += np.count_nonzero((a > 0) & (b > 0) & (a != b))
    return int(total)


def _cell_components(labels, ids):
    if not len(ids):
        return {}
    codes = list(map(int, ids))
    if codes[-1] <= 65535:
        objects = ndimage.find_objects(labels, max_label=codes[-1])
        boxes = (objects[code - 1] for code in codes)
    else:
        # Avoid allocating one bounding-box slot per sparse integer label.
        encoded = np.searchsorted(ids, labels)
        encoded += labels > 0
        boxes = ndimage.find_objects(encoded, max_label=len(ids))
    counts = {}
    for code, box in zip(codes, boxes, strict=True):
        sites = labels[box] == code
        _, pieces = ndimage.label(sites)
        counts[code] = (int(np.count_nonzero(sites)), int(pieces))
    return counts


def quality_rows(raw, filled, dictionary, domain):
    """Return wall, direct-contact, connectedness and volume gains before and after fill."""
    before, mask = _validate_grid(raw, domain)
    after, _ = _validate_grid(filled, mask)
    a = _cell_components(before, _named_ids(before, dictionary))
    b = _cell_components(after, _named_ids(after, dictionary))
    rows = []
    for code in sorted(a.keys() | b.keys(), key=dictionary.__getitem__):
        voxels_before, components_before = a.get(code, (0, 0))
        voxels_after, components_after = b.get(code, (0, 0))
        fraction = (voxels_after - voxels_before) / voxels_before if voxels_before else None
        rows.append(dict(cell=dictionary[code], label_id=code, voxels_before=voxels_before,
                         voxels_after=voxels_after, components_before=components_before,
                         components_after=components_after, volume_add_fraction=fraction))
    qc = dict(direct_faces_before=_direct_face_count(before), direct_faces_after=_direct_face_count(after),
              exterior_occupied_before=int(np.count_nonzero(before[~mask])),
              exterior_occupied_after=int(np.count_nonzero(after[~mask])),
              domain_background_before=int(np.count_nonzero(mask & (before == 0))),
              domain_background_after=int(np.count_nonzero(mask & (after == 0))),
              filled_voxels=int(np.count_nonzero((before == 0) & (after > 0))),
              changed_foreground_voxels=int(np.count_nonzero((before > 0) & (after != before))),
              cells_before=len(a), cells_after=len(b),
              disconnected_cells_before=sum(n > 1 for _, n in a.values()),
              disconnected_cells_after=sum(n > 1 for _, n in b.values()))
    return qc, rows
