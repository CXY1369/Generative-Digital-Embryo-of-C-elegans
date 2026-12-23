"""Connected reconstruction, anisotropic metrics and embryo-level comparisons."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage, optimize
from scipy.spatial.distance import cdist

from embryo4d.mainline import recon_ceiling as rc

SEED = 20261221
STRENGTHS = (0., .25, .5, 1.)
SIX = ndimage.generate_binary_structure(3, 1)
EIGHTEEN = ndimage.generate_binary_structure(3, 2)
TWENTY_SIX = ndimage.generate_binary_structure(3, 3)
TEMPORAL = ("weighted_jaccard", "neighbor_tv", "miss_ratio", "false_ratio")
FAMILIES = ("contact", "shape", "temporal", "embryo")
BINS = ("all", "2-10", "10-50", "50+")


@dataclass(frozen=True)
class Fragment:
    cell: int
    size: int
    total: int
    attachment: int
    indices: np.ndarray


def fragment_census(grid, n):
    rows, fragments = [], []
    for code, box in enumerate(ndimage.find_objects(grid, max_label=n), 1):
        if box is None:
            rows.append(dict(code=code, voxels=0, fragments=0, fragment_voxels=0, fraction=0.))
            continue
        pieces, count = ndimage.label(grid[box] == code, SIX)
        sizes = np.bincount(pieces.ravel(), minlength=count + 1)
        total = sizes[1:].sum()
        main = sizes[1:].argmax() + 1
        start = np.array([axis.start for axis in box])
        secondary = [label for label in range(1, count+1) if label != main]
        if secondary:
            edge = ndimage.binary_dilation(pieces == main, EIGHTEEN)
            corner = ndimage.binary_dilation(pieces == main, TWENTY_SIX)
            for label in secondary:
                mask = pieces == label
                kind = 18 if np.any(mask & edge) else 26 if np.any(mask & corner) else 0
                indices = np.ravel_multi_index(tuple((np.argwhere(mask)+start).T), grid.shape)
                fragments.append(Fragment(code, int(sizes[label]), int(total), kind, indices))
        fragment_voxels = int(total - sizes[main])
        rows.append(dict(code=code, voxels=int(total), fragments=len(secondary),
                         fragment_voxels=fragment_voxels, fraction=fragment_voxels / total))
    return rows, fragments


def _recipient(grid, block, n):
    coords = np.array(np.unravel_index(block.indices, grid.shape))
    faces = np.zeros(n+1, dtype=np.int64)
    for axis in range(3):
        for direction in (-1, 1):
            valid = (coords[axis] + direction >= 0) & (coords[axis] + direction < grid.shape[axis])
            neighbor = coords[:, valid].copy()
            neighbor[axis] += direction
            faces += np.bincount(grid[tuple(neighbor)], minlength=n+1)
    faces[[0, block.cell]] = 0
    return int(faces.argmax()) if faces.any() else 0


def _bounds(target):
    return np.ceil(target * .98 - 1e-9).astype(int), np.floor(target * 1.02 + 1e-9).astype(int)


def _overrun(counts, lower, upper):
    return int(max(np.maximum(counts-upper, 0).sum(), np.maximum(lower-counts, 0).sum()))


def _flows(counts, lower, upper, pairs):
    """Minimize transfers on the current directed adjacency graph."""
    n = len(counts)
    columns = np.arange(len(pairs))
    influence = np.zeros((n, len(pairs)))
    influence[pairs[:, 0]-1, columns] = -1
    influence[pairs[:, 1]-1, columns] = 1
    result = optimize.linprog(np.ones(len(pairs)), A_ub=np.r_[influence, -influence],
                              b_ub=np.r_[upper - counts, counts - lower], method="highs-ds")
    if not result.success:
        return np.zeros(len(pairs), dtype=int)
    flow = np.rint(result.x).astype(int)
    if np.max(np.abs(flow-result.x), initial=0.) > 1e-6:
        raise ValueError("unexpected noninteger optimal flow")
    return flow


def _balance(grid, target, protected):
    n = len(target)
    lower, upper = _bounds(target)
    counts = np.bincount(grid.ravel(), minlength=n+1)[1:]
    lower_bound = _overrun(counts, lower, upper)
    moved = rounds = 0
    blocked = set()
    flat = grid.ravel()
    while _overrun(counts, lower, upper) and rounds < 120:
        rounds += 1
        first, second = rc.interface_faces(grid)
        a, b = np.r_[first, second], np.r_[second, first]
        base = n + 1
        pair_code = flat[a].astype(int) * base + flat[b]
        order = np.argsort(pair_code, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(pair_code[order]))+1)
        groups = [g for g in groups if len(g) and pair_code[g[0]] not in blocked]
        if not groups:
            break
        codes = np.array([pair_code[g[0]] for g in groups])
        pairs = np.column_stack(np.divmod(codes, base))
        flow = _flows(counts, lower, upper, pairs)
        if not flow.any():
            break
        # Recompute each interface next round after actual transfers. Never
        # donate a voxel acquired during this round or reuse a moved neighbor.
        donormap = flat.copy()
        boxes = ndimage.find_objects(grid, max_label=n)
        touched = np.zeros(grid.size, dtype=bool)
        for index in np.argsort(-flow, kind="stable"):
            want = flow[index]
            if want <= 0:
                break
            source, dest = pairs[index]
            edges = groups[index]
            src, dst = a[edges], b[edges]
            valid = (~protected[src] & ~touched[src] & ~touched[dst]
                     & (flat[src] == source) & (flat[dst] == dest))
            voxels, faces = np.unique(src[valid], return_counts=True)
            priority = np.argsort(-faces, kind="stable")
            voxels = voxels[priority]
            box = tuple(slice(max(0, s.start-1), min(dim, s.stop+1))
                        for s,dim in zip(boxes[source-1], grid.shape, strict=True))
            pieces_before = ndimage.label(grid[box] == source, SIX)[1]
            take = min(int(want), len(voxels), int(counts[source-1])-1)
            while take > 0:
                selected = voxels[:take]
                flat[selected] = dest
                if ndimage.label(grid[box] == source, SIX)[1] <= pieces_before:
                    touched[selected] = True
                    counts[source-1] -= take
                    counts[dest-1] += take
                    moved += take
                    break
                flat[selected] = source
                take //= 2
            if take <= 0:
                blocked.add(codes[index])
        if not np.array_equal(flat, donormap):
            blocked.clear()
    return moved, lower_bound, rounds


def clean(grid, target, blocks):
    target = np.asarray(target, dtype=int)
    output = np.array(grid, order="C", copy=True)
    protected = np.zeros(grid.size, dtype=bool)
    n = len(target)
    removed = large = unassigned = 0
    for block in blocks:
        if 1000 * block.size >= block.total:
            large += 1
            protected[block.indices] = True
            continue
        dest = _recipient(grid, block, n)
        if not dest:
            unassigned += 1
            continue
        output.ravel()[block.indices] = dest
        removed += block.size
    moves, lower_bound, rounds = _balance(output, target, protected)
    rows, _ = fragment_census(output, n)
    exists = all(row["voxels"] > 0 for row in rows)
    error = float(np.max(np.abs(np.array([r["voxels"] for r in rows])-target)/target))
    return output, dict(connected=exists and not any(row["fragments"] for row in rows),
                        roster_ok=exists, volume_ok=error <= .02, max_target_error=error,
                        large_fragment_failed=bool(large), large_blocks=large,
                        no_recipient_blocks=unassigned, moved_fragment_voxels=removed,
                        balance_moves=moves, balance_lower_bound=lower_bound, balance_rounds=rounds)


def root_mapping(early, late, parents):
    result = {}
    for label in late:
        ancestor = label
        visited = set()
        while ancestor not in early and ancestor in parents and ancestor not in visited:
            visited.add(ancestor)
            ancestor = parents[ancestor]
        if ancestor not in early:
            return None
        result[label] = ancestor
    return result if set(result.values()) == set(early) else None


def threshold(areas):
    return {pair: area for pair, area in areas.items() if area >= rc.THRESHOLD}


def root_areas(areas, mapping):
    result = defaultdict(float)
    for (a, b), area in threshold(areas).items():
        if mapping[a] != mapping[b]:
            result[tuple(sorted((mapping[a], mapping[b])))] += area
    return dict(result)


def area_band(area):
    return "2-10" if area < 10 else "10-50" if area < 50 else "50+"


def wrong_area(truth, pred, band="all"):
    a, b = threshold(truth), threshold(pred)
    truth_total = pred_total = miss = false = 0.
    for pair, area in a.items():
        if band == "all" or area_band(area) == band:
            truth_total += area
            if pair not in b:
                miss += area
    for pair, area in b.items():
        if band == "all" or area_band(area) == band:
            pred_total += area
            if pair not in a:
                false += area
    return dict(truth_total=truth_total, pred_total=pred_total, miss_area=miss, false_area=false,
                miss_ratio=miss/truth_total if truth_total else None,
                false_ratio=false/pred_total if pred_total else None)


def network(truth, pred, nodes):
    row = rc.contact_errors(truth, pred, nodes)
    return row | wrong_area(truth, pred)


def a1_metrics(sites, target, strength):
    delta = sites[None, :, :] - sites[:, None, :]
    radius = np.cbrt(3 * np.asarray(target) * rc.GRID**3 / (4*np.pi))
    weight = np.exp(-.5 * (delta**2).sum(axis=2) / radius[:, None]**2)
    moment = np.einsum("ij,ijx,ijy->ixy", weight, delta, delta)
    trace = np.trace(moment, axis1=1, axis2=2)
    normalized = np.divide(moment, trace[:, None, None], out=np.zeros_like(moment),
                           where=trace[:, None, None] > 0)
    values, vectors = np.linalg.eigh(normalized - np.eye(3)/3)
    return (vectors * np.exp(strength*values)[:, None, :]) @ vectors.swapaxes(1, 2)


def a2_metrics(axes, ratios, strength):
    ratios = np.asarray(ratios)
    normalized = np.log(ratios)
    normalized -= normalized.mean(axis=1, keepdims=True)
    return (axes[None, :, :] * np.exp(-2*strength*normalized)[:, None, :]) @ axes.T


def _costs(coords, sites, metrics):
    # Expand the quadratic into six shared monomials, three linear terms
    # and one constant. Relative physical coordinates avoid cancellation.
    x, y, z = (coords * rc.GRID).T
    poly = np.asarray([x*x, y*y, z*z, x*y, x*z, y*z, x, y, z])
    linear = -2 * np.einsum("ijk,ik->ij", metrics, sites)
    c = np.column_stack((metrics[:,0,0], metrics[:,1,1], metrics[:,2,2],
                        2*metrics[:,0,1], 2*metrics[:,0,2], 2*metrics[:,1,2], linear))
    constant = np.einsum("ij,ijk,ik->i", sites, metrics, sites)
    return c @ poly + constant[:, None]


def anisotropic(domain, sites, targets, metrics):
    if np.max(np.abs(metrics-np.eye(3))) < 1e-12:
        _, power, diagnostic = rc.partitions(domain, sites, targets)
        return power, diagnostic
    coarse = np.argwhere(domain[::3, ::3, ::3]) * 3
    initial = np.zeros(len(targets))
    coarse_calls = 0
    if len(coarse) >= len(targets):
        initial, _, _, coarse_calls = rc._fit_weights(
            _costs(coarse, sites, metrics), targets * (len(coarse)/targets.sum()), initial, tol=.01, limit=80)
    _, fit, error, calls = rc._fit_weights(
        _costs(np.argwhere(domain), sites, metrics), targets, initial, tol=rc.POWER_TOL, limit=32)
    labels = np.zeros(domain.shape, dtype=np.uint8)
    labels[domain] = fit + 1
    return labels, dict(converged=error <= .02, max_target_error=error,
                        fine_evals=calls, coarse_evals=coarse_calls)


def cell_moments(raw, names):
    result = {}
    for code, box in enumerate(ndimage.find_objects(raw, max_label=len(names)), 1):
        coords = (np.argwhere(raw[box] == code) + [x.start for x in box]) * rc.GRID
        center = coords.mean(axis=0)
        x = coords - center
        result[names[code]] = (len(coords), center, x.T @ x / len(x))
    return result


def shell_axes(moments):
    n = np.array([item[0] for item in moments.values()])
    positions = np.array([item[1] for item in moments.values()])
    center = np.average(positions, weights=n, axis=0)
    cov = np.average([item[2] for item in moments.values()], weights=n, axis=0)
    v = positions - center
    cov += (v.T*n) @ v / n.sum()
    values, axes = np.linalg.eigh(cov)
    axes, values = axes[:, ::-1], values[::-1]
    signs = np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(3)])
    return center, axes * signs, np.sqrt(np.maximum(values, 1e-10))


def raster_ellipsoid(center, axes, radius, n, origin):
    """Return a cropped ellipsoid with exactly n lattice centers."""
    volume = (4*np.pi/3)*np.prod(radius)
    radius = radius * np.cbrt(n*rc.GRID**3/volume)
    extent = np.sqrt((axes**2) @ (radius**2))
    grown = 1.10
    while True:
        low = np.floor((center - grown*extent)/rc.GRID).astype(int)-2
        high = np.ceil((center + grown*extent)/rc.GRID).astype(int)+3
        shape = tuple(high-low)
        coords = [np.arange(a,b)*rc.GRID-c for a,b,c in zip(low,high,center,strict=True)]
        x, y, z = np.ix_(*coords)
        cost = np.zeros(shape)
        for i in range(3):
            q = (x*axes[0,i] + y*axes[1,i] + z*axes[2,i])/radius[i]
            cost += q*q
        selected = np.argpartition(cost.ravel(), n-1)[:n]
        if float(cost.ravel()[selected].max()) < grown**2:
            break
        grown *= 1.2
    mask = np.zeros(shape, dtype=bool)
    maximum = cost.ravel()[selected].max()
    inside = np.flatnonzero(cost.ravel() < maximum)
    ties = np.flatnonzero(cost.ravel() == maximum)
    mask.ravel()[np.r_[inside, ties[:n-len(inside)]]] = True
    return mask, tuple(np.asarray(origin)+low)


def splits(n):
    rng = np.random.default_rng(SEED)
    size = n//2
    order = np.asarray([rng.permutation(n) for _ in range(512)])
    return order[:, :size], order[:, size:2*size]


def distribution(truth, pred, partition):
    scale = np.sqrt(truth.shape[1])
    truth_dist = cdist(truth, truth) / scale
    pred_dist = cdist(pred, pred) / scale
    cross = cdist(pred, truth) / scale
    a,b = partition
    intra_a = a[...,None], a[:,None,:]
    intra_b = b[...,None], b[:,None,:]
    across = a[...,None], b[:,None,:]
    axis = (1,2)
    ref = 2*truth_dist[across].mean(axis) - truth_dist[intra_a].mean(axis) - truth_dist[intra_b].mean(axis)
    energy = 2*cross[across].mean(axis) - pred_dist[intra_a].mean(axis) - truth_dist[intra_b].mean(axis)
    i,j = np.triu_indices(len(truth),1)
    return (pd.DataFrame(dict(reference=np.maximum(ref,0), energy_scaled=np.maximum(energy,0))),
            pd.DataFrame(dict(i=i,j=j, reference=truth_dist[i,j], reconstructed=pred_dist[i,j],
                              delta=pred_dist[i,j]-truth_dist[i,j])))
