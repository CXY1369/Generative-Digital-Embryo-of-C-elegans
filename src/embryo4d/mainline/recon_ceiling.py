"""Reconstruct fixed-domain cell partitions and score against named label volumes."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize

from embryo4d.mainline.contact_measurement import measure_grid
from embryo4d.mainline.contacts import named_areas
from embryo4d.mainline.exam_a_metrics import cell_geometry, network_metrics
from embryo4d.mainline.seamless import (
    CAVITY_RADIUS_UM, GRID_UM as GRID, MIN_CAVITY_CORE_VOXELS,
    _cavity_cores, _cell_components, fill_labels,
)

DISTANCE = .50
THRESHOLD = 2.
POWER_TOL = .02
SETTINGS = ((1, 1), (2, 1), (1, 2), (2, 2))
METHODS = ("V0", "P1", "P2")
READS = ("d050", "old")
SITES = ("centroid", "nucleus")
ACCURACY = ("weighted_jaccard", "neighbor_tv", "binary_jaccard", "sphericity",
            "elongation", "volume", "dice_loss")
LEGALITY = ("overlap", "gap", "disconnected", "roster_error")
MEASURES = ACCURACY + LEGALITY
CALIBRATION = tuple(metric for metric in ACCURACY if metric != "volume")


def ball(radius):
    axes = np.ogrid[-radius:radius+1, -radius:radius+1, -radius:radius+1]
    return sum(axis**2 for axis in axes) <= radius**2


def shell_and_core(raw):
    foreground = raw > 0
    shell = ndimage.binary_fill_holes(foreground | ndimage.binary_closing(foreground, ball(2)))
    # The same implementation that measure_gaps uses for its cavity QC counts.
    core, _ = _cavity_cores(raw, shell, CAVITY_RADIUS_UM, MIN_CAVITY_CORE_VOXELS)
    return shell, core


def fill_truth(raw, names, shell, core):
    result = fill_labels(raw, names, shell, DISTANCE)
    result[core] = 0
    return result


def _winner(costs, weights):
    """Return the argmin and cost of the discrete power distance at each point."""
    best = costs[0] - weights[0]
    labels = np.zeros(best.shape, dtype=np.uint8)
    for code in range(1, len(weights)):
        value = costs[code] - weights[code]
        better = value < best
        np.copyto(labels, code, where=better, casting="unsafe")
        np.minimum(best, value, out=best)
    return labels, best


def _power_costs(indices, sites):
    points = (indices * GRID).T
    return (-2 * sites) @ points + np.sum(sites**2, axis=1)[:, None]


class _FitComplete(Exception):
    """Signal a reached tolerance or budget to the optimizer."""


def _fit_weights(costs, targets, initial, *, tol, limit):
    """Minimize minus the transport dual. The last weight fixes the gauge."""
    best_error = np.inf
    best_labels = best_weights = None
    calls = 0

    def objective(offsets):
        nonlocal best_error, best_weights, best_labels, calls
        weights = np.r_[offsets, 0.]
        labels, minimum = _winner(costs, weights)
        residual = np.bincount(labels, minlength=len(targets)) - targets
        error = float(np.max(np.abs(residual) / targets))
        calls += 1
        if error < best_error:
            best_error, best_weights, best_labels = error, weights, labels
        if error <= tol or calls >= limit:
            raise _FitComplete
        return -(minimum.sum() + weights @ targets) / len(labels), residual[:-1] / len(labels)

    try:
        optimize.minimize(objective, initial[:-1] - initial[-1], jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-14, "gtol": 1e-12})
    except _FitComplete:
        pass
    return best_weights, best_labels, best_error, calls


def partitions(domain, sites, targets):
    """Build V0 and P1 from mask, ordered sites and capacities alone."""
    sites = np.asarray(sites, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if (sites.ndim != 2 or sites.shape[1] != 3 or not 2 <= len(sites) <= 24
            or not np.isfinite(sites).all() or len(np.unique(sites, axis=0)) != len(sites)
            or targets.shape != (len(sites),) or not np.isfinite(targets).all()
            or np.any(targets < 1) or np.any(targets != np.floor(targets))
            or targets.sum() != domain.sum()):
        raise ValueError("expected distinct sites and positive integer capacities partitioning the domain")
    coarse = np.argwhere(domain[::3, ::3, ::3]) * 3
    weights = np.zeros(len(sites))
    coarse_calls = 0
    if len(coarse) >= len(sites):
        coarse_targets = targets * (len(coarse) / targets.sum())
        weights, _, _, coarse_calls = _fit_weights(
            _power_costs(coarse, sites), coarse_targets, weights, tol=.01, limit=80)
    costs = _power_costs(np.argwhere(domain), sites)
    voronoi, _ = _winner(costs, np.zeros(len(sites)))
    _, fitted, error, calls = _fit_weights(costs, targets, weights, tol=POWER_TOL, limit=32)
    v0 = np.zeros(domain.shape, dtype=np.uint8)
    p1 = np.zeros_like(v0)
    v0[domain] = voronoi + 1
    p1[domain] = fitted + 1
    return v0, p1, dict(converged=error <= POWER_TOL, max_target_error=error,
                        fine_evals=calls, coarse_evals=coarse_calls)


def interface_faces(labels):
    """Return in-frame flat indices for both sides of every positive unlike face."""
    shape = labels.shape
    first, second = [], []
    for axis in range(3):
        oriented = np.moveaxis(labels, axis, 0)
        a, b = oriented[:-1], oriented[1:]
        coords = np.nonzero((a > 0) & (b > 0) & (a != b))
        original_axes = [axis, *(i for i in range(3) if i != axis)]
        left = np.ravel_multi_index(tuple(coords[original_axes.index(i)] for i in range(3)), shape)
        first.append(left)
        second.append(left + int(np.prod(shape[axis+1:])))
    return np.concatenate(first), np.concatenate(second)


def _diffusion_values(labels, boundary, n, sigma):
    radius = 3 * sigma
    values = np.zeros((n + 1, len(boundary)), dtype=np.float32)
    coords = np.asarray(np.unravel_index(boundary, labels.shape)).T
    for code, box in enumerate(ndimage.find_objects(labels, max_label=n), 1):
        if box is None:
            continue
        lower = np.maximum(0, [axis.start - radius for axis in box])
        upper = np.minimum(labels.shape, [axis.stop + radius for axis in box])
        region = tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))
        support = np.all((coords >= lower) & (coords < upper), axis=1)
        diffuse = ndimage.gaussian_filter((labels[region] == code).astype(np.float32),
                                          sigma, radius=radius, mode="constant")
        values[code, support] = diffuse[tuple((coords[support] - lower).T)]
    return values


def smooth(labels, n, *, sigma, steps):
    """Apply balanced diffusion swaps between adjacent cells, conserving volume exactly."""
    output = labels.copy()
    flat = output.ravel()
    swap_count = 0
    for _ in range(steps):
        a, b = interface_faces(output)
        boundary, inverse = np.unique(np.r_[a, b], return_inverse=True)
        first, second = np.split(inverse, 2)
        old = flat[boundary].copy()
        pairs = old[first].astype(np.intp) * (n + 1) + old[second]
        reverse = old[second].astype(np.intp) * (n + 1) + old[first]
        pair_codes = np.minimum(pairs, reverse)
        grouped = np.argsort(pair_codes, kind="stable")
        split = np.flatnonzero(np.diff(pair_codes[grouped])) + 1
        values = _diffusion_values(output, boundary, n, sigma)
        available = np.ones(len(boundary), dtype=bool)
        for group in np.split(grouped, split):
            if not len(group):
                continue
            low, high = divmod(pair_codes[group[0]], n + 1)
            flip = old[first[group]] != low
            x = np.unique(np.where(flip, second[group], first[group]))
            y = np.unique(np.where(flip, first[group], second[group]))
            x, y = x[available[x]], y[available[y]]
            gain_x = values[high, x] - values[low, x]
            gain_y = values[low, y] - values[high, y]
            ix = np.argsort(-gain_x, kind="stable")
            iy = np.argsort(-gain_y, kind="stable")
            n_pairs = min(len(ix), len(iy))
            take = int(np.count_nonzero(gain_x[ix[:n_pairs]] + gain_y[iy[:n_pairs]] > 0))
            x, y = x[ix[:take]], y[iy[:take]]
            flat[boundary[x]], flat[boundary[y]] = high, low
            available[x], available[y] = False, False
            swap_count += take
    return output, swap_count


@dataclass
class Observation:
    labels: np.ndarray
    names: dict
    origin: tuple
    geometry: dict
    contacts: dict
    qc: dict


def observe(labels, names, origin, shell, core, *, use_reads=READS, shared=None):
    """Read geometry, contacts and legality; share geometry between contact readouts."""
    if shared is None:
        geometry = cell_geometry(labels, names, GRID, None)
        codes = np.asarray([code for code, name in names.items() if name in geometry],
                           dtype=labels.dtype)
        components = _cell_components(labels, codes)
        tissue = shell & ~core
        qc = dict(overlap=0., gap=np.count_nonzero(tissue & (labels == 0)) / tissue.sum(),
                  disconnected=1 - sum(n == 1 for _, n in components.values()) / len(names),
                  roster_error=float(set(geometry) != set(names.values())),
                  cavity_occupied=int(np.count_nonzero(labels[core])),
                  exterior_occupied=int(np.count_nonzero(labels[~shell])))
    else:
        geometry, qc = shared.geometry, shared.qc
    contacts = {}
    if "d050" in use_reads:
        contacts["d050"] = named_areas(labels, names, GRID)
    if "old" in use_reads:
        _, legacy = measure_grid(labels, GRID, names, resolution_um=GRID, gaps_um=(DISTANCE,))
        contacts["old"] = {edge: largest for edge, (largest, _) in legacy[DISTANCE].items()}
    return Observation(labels, names, origin, geometry, contacts, qc)


def contact_errors(first, second, nodes):
    allowed = set(nodes)
    a, b = ({pair: area for pair, area in areas.items()
             if area >= THRESHOLD and allowed.issuperset(pair)} for areas in (first, second))
    network = network_metrics(a, b, allowed)
    union = a.keys() | b.keys()
    return dict(weighted_jaccard=network["jaccard"], neighbor_tv=network["neighbor_tv"],
                binary_jaccard=len(a.keys() ^ b.keys()) / len(union) if union else None)


def named_intersections(first, second, origin_a, origin_b, names_a, names_b):
    low = np.maximum(origin_a, origin_b)
    high = np.minimum(np.asarray(origin_a) + first.shape, np.asarray(origin_b) + second.shape)
    if np.any(high <= low):
        return {}
    ids = {name: i for i, name in enumerate(sorted(set(names_a.values()) & set(names_b.values())), 1)}
    matrices = []
    for grid, origin, names in ((first, origin_a, names_a), (second, origin_b, names_b)):
        region = tuple(slice(a, b) for a, b in zip(low - origin, high - origin, strict=True))
        cropped = grid[region]
        lookup = np.zeros(max(names, default=0) + 1, dtype=np.uint8)
        for code, name in names.items():
            lookup[code] = ids.get(name, 0)
        matrices.append(lookup[cropped])
    a, b = matrices
    counts = np.bincount(a[(a == b) & (a > 0)], minlength=len(ids) + 1)
    return {name: int(counts[code]) for name, code in ids.items()}


def compare(first, second, read, cells, *, temporal=False):
    """Return frame metrics and named per-cell evidence, in lower-is-better form."""
    intersections = named_intersections(first.labels, second.labels, first.origin, second.origin,
                                        first.names, second.names)
    per_cell = []
    for name in sorted(cells):
        old = first.geometry[name]
        new = second.geometry.get(name, {})
        row = dict(cell=name, truth_voxels=round(old["volume"] / GRID**3),
                   pred_voxels=round(new.get("volume", 0.) / GRID**3),
                   truth_sphericity=old["sphericity"], pred_sphericity=new.get("sphericity"),
                   truth_elongation=old["elongation"], pred_elongation=new.get("elongation"))
        for metric in ("sphericity", "elongation"):
            a, b = old[metric], new.get(metric)
            row[metric] = abs(a - b) if a is not None and b is not None else None
        row["volume"] = abs(row["pred_voxels"] - row["truth_voxels"]) / row["truth_voxels"]
        row["dice_loss"] = 1 - 2 * intersections.get(name, 0) / (row["truth_voxels"] + row["pred_voxels"])
        per_cell.append(row)
    result = contact_errors(first.contacts[read], second.contacts[read], cells)
    for metric in ("sphericity", "elongation", "volume", "dice_loss"):
        values = [row[metric] for row in per_cell if row[metric] is not None]
        result[metric] = float(np.median(values)) if values else None
    result.update({name: abs(first.qc[name] - second.qc[name]) if temporal else second.qc[name]
                   for name in LEGALITY})
    return result, per_cell


def edge_context(truth, shell, core, names):
    a, b = interface_faces(truth)
    labels = truth.ravel()
    base = len(names) + 1
    pairs = np.minimum(labels[a], labels[b]).astype(np.intp) * base + np.maximum(labels[a], labels[b])
    wall = ndimage.binary_dilation(~shell, ball(2), border_value=1).ravel()
    cavity = ndimage.binary_dilation(core, ball(4)).ravel() if core.any() else core.ravel()
    sets = [set(pairs[field[a] | field[b]]) for field in (wall, cavity)]
    return tuple({tuple(sorted((names[code // base], names[code % base]))) for code in codes}
                 for codes in sets)


def grade(error, adjacent, ten_min):
    if not np.isfinite([error, adjacent, ten_min]).all():
        return "不可判"
    if error <= adjacent:
        return "合格"
    if error >= ten_min:
        return "不合格"
    return "可用"
