"""Nine-knot radial coordinates and registered diagnostics for level 1b."""

from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial.distance import pdist
from scipy.special import expit, logsumexp

from . import level1 as prior

AGES = np.linspace(0., 1., 9)
RADIUS_CAP = .995


def unit_direction(values):
    """Find unit vectors without overflowing on large finite latent values."""
    scale = np.max(np.abs(values), axis=1)
    safe = np.where(scale > 0., scale, 1.)
    scaled = values / safe[:, None]
    length = np.linalg.norm(scaled, axis=1)
    unit = np.divide(scaled, length[:, None], out=np.zeros_like(scaled), where=length[:, None] > 0)
    with np.errstate(over="ignore"):
        return unit, scale * length


def to_shell(points, shell, minutes):
    profile = shell.profile(minutes)
    unit, length = unit_direction(points / shell.axes(profile))
    radius = prior.radial_at(profile, unit)
    rho = length / radius
    latent = radius * np.arctanh(np.minimum(rho, RADIUS_CAP))
    return unit * latent[:, None], rho > RADIUS_CAP, rho


def from_shell(points, shell, minutes):
    profile = shell.profile(minutes)
    unit, length = unit_direction(points)
    radius = prior.radial_at(profile, unit)
    fraction = np.minimum(np.tanh(length / radius), 1. - 8 * np.finfo(float).eps)
    return unit * (radius * fraction)[:, None] * shell.axes(profile)


def sample_path(values):
    return np.stack([np.interp(AGES, np.linspace(0., 1., len(values)), x) for x in values.T], axis=1)


def interpolate(values, length):
    return PchipInterpolator(AGES, values)(np.linspace(0., 1., length))


def shell_marks(skeleton):
    mark = skeleton.shell.mean(axis=0)
    return np.r_[mark[0], mark[1:3] - mark[3]]


def transform_paths(skeleton, shell, dt):
    latent = np.full_like(skeleton.position, np.nan)
    clipping = []
    for j, frame in enumerate(skeleton.frames):
        ids = np.flatnonzero(skeleton.active[j])
        values, clipped, rho = to_shell(skeleton.position[j, ids], shell, frame * dt)
        latent[j, ids] = values
        clipping.extend((int(frame), int(cell), float(r)) for cell, r in zip(ids[clipped], rho[clipped], strict=True))
    return latent, clipping


def center_frames(points, shares):
    shift = np.nansum(points * shares[..., None], axis=1)
    return points - shift[:, None]


def reconstruct_truth(skeleton, shell, dt):
    latent, clipping = transform_paths(skeleton, shell, dt)
    decoded = np.full_like(latent, np.nan)
    for i in range(latent.shape[1]):
        seen = skeleton.visible(i)
        decoded[seen, i] = interpolate(sample_path(latent[seen, i]), len(seen))
    for j, frame in enumerate(skeleton.frames):
        active = skeleton.active[j]
        decoded[j, active] = from_shell(decoded[j, active], shell, frame * dt)
    return replace(skeleton, position=center_frames(decoded, skeleton.share)), clipping


def dispersion_controls(training):
    center = training.mean(axis=0)
    distance = np.median(pdist(training))
    return {k: prior.ratio(np.median(pdist(center + k * (training - center))), distance)
            for k in (0., .5, 1., 1.5)}


def variation_grade(ratio):
    if ratio < .80:
        return "small"
    if ratio > 1.25:
        return "large"
    return "pass"


def safe_divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def correlation_matrix(centered, loadings, sd):
    n = len(centered)
    positions = centered.transpose(1, 3, 2, 0).reshape(-1, len(AGES), n)
    factors = loadings.transpose(0, 2, 1, 3).reshape(-1, len(AGES), 2)
    scales = sd.transpose(0, 2, 1).reshape(-1, len(AGES))
    cov = positions @ positions.transpose(0, 2, 1) / (n - 1) - factors @ factors.transpose(0, 2, 1)
    denom = scales[:, :, None] * scales[:, None]
    valid = denom > 0
    pooled = safe_divide(safe_divide(cov, denom).sum(axis=0), valid.sum(axis=0))
    eig, basis = np.linalg.eigh(pooled)
    regularized = (basis * np.maximum(eig, 1e-3)) @ basis.T
    norm = np.sqrt(np.diag(regularized))
    return regularized / (norm[:, None] * norm[None, :])


def bridge_parameters(tree, center, loadings, sd, fraction):
    result = []
    for i, mother in enumerate(tree.events):
        a, b = tree.children[mother]
        f = fraction[i]
        mids = f * center[:, a, 0] + (1 - f) * center[:, b, 0]
        mid_load = f * loadings[a, 0] + (1 - f) * loadings[b, 0]
        separation = center[:, a, 0] - center[:, b, 0]
        sep_load = loadings[a, 0] - loadings[b, 0]

        def cov(x, y, lx, ly):
            return np.sum(x * y, axis=0) / (len(center) - 1) - np.sum(lx * ly, axis=-1)

        dm = np.sqrt(np.maximum(0., cov(mids, mids, mid_load, mid_load)))
        dp = np.sqrt(np.maximum(0., cov(separation, separation, sep_load, sep_load)))
        mp = np.clip(safe_divide(cov(mids, separation, mid_load, sep_load), dm * dp), -1., 1.)
        related = cov(mids, center[:, mother, -1], mid_load, loadings[mother, -1])
        parent = np.clip(safe_divide(related, dm * sd[mother, -1]).mean(), 0., .98)
        # P is independent of the parent innovation. Its covariance with M is
        # required for unequal daughter marginal variances to be preserved.
        coefficient = np.where(sd[mother, -1] > 0,
                               np.minimum(parent, np.sqrt(np.maximum(0., 1. - mp**2))), 0.)
        result.append((dm, dp, mp, coefficient, np.full(3, parent)))
    return np.stack(result)


def parent_clock(center, loads, sd, parents):
    covariance = center.T @ center / (len(center) - 1) - loads @ loads.T
    family = [(i, p) for i, p in enumerate(parents) if p >= 0 and sd[i] > 0 and sd[p] > 0]
    if not family:
        return 0.
    return float(np.clip(np.mean([covariance[i, p] / (sd[i] * sd[p]) for i, p in family]), -1., 1.))


@dataclass(frozen=True)
class Residual:
    path_sd: np.ndarray
    path_corr: np.ndarray
    bridge: np.ndarray
    mark_sd: np.ndarray
    clock_corr: float


@dataclass(frozen=True)
class Model:
    tree: prior.Lineage
    factors: prior.Factors
    noise: dict
    parents: tuple
    fraction: np.ndarray
    balance: np.ndarray
    splits: np.ndarray
    tail: np.ndarray
    dt: float
    shape_times: np.ndarray
    radial: np.ndarray
    start: int

    def draw_marks(self, arm, rng, *, size=1):
        """Generate the joint marks in latent units before geometric constraints."""
        error = self.noise[arm]
        n = len(self.tree.names)
        width = n * len(AGES) * 3
        coeff = self.factors.loadings if arm == "J" else np.zeros_like(self.factors.loadings)
        factor = rng.normal(size=(size, 2)) @ coeff.T
        marks = rng.normal(size=(size, len(error.mark_sd))) * error.mark_sd
        shared = rng.normal(size=(size, len(self.parents)))
        for i, parent in enumerate(self.parents):
            if parent >= 0:
                corr = error.clock_corr
                shared[:, i] = corr * shared[:, parent] + np.sqrt(1 - corr**2) * shared[:, i]
        marks[:, :len(self.parents)] = shared * error.mark_sd[:len(self.parents)]
        path = np.empty((size, n, len(AGES), 3))
        corr = error.path_corr[1:, 0]
        conditional = error.path_corr[1:, 1:] - np.outer(corr, corr)
        lower = np.linalg.cholesky(conditional)

        def draw_path(cell, birth):
            sd = error.path_sd[cell]
            path[:, cell, 0] = birth
            z = safe_divide(birth, sd[0])
            innovations = rng.normal(size=(size, len(AGES) - 1, 3))
            path[:, cell, 1:] = (corr[:, None] * z[:, None] + lower @ innovations) * sd[1:]

        for root in self.tree.roots:
            draw_path(root, error.path_sd[root, 0] * rng.normal(size=(size, 3)))
        for j, mother in enumerate(self.tree.events):
            a, b = self.tree.children[mother]
            dm, dp, mp, coefficient, _ = error.bridge[j]
            parent = safe_divide(path[:, mother, -1], error.path_sd[mother, -1])
            independent_p = rng.normal(size=(size, 3))
            other = rng.normal(size=(size, 3))
            midpoint = dm * (coefficient * parent + mp * independent_p
                             + np.sqrt(np.maximum(0., 1. - coefficient**2 - mp**2)) * other)
            separation = dp * independent_p
            f = self.fraction[j]
            draw_path(a, midpoint + (1 - f) * separation)
            draw_path(b, midpoint - f * separation)
        result = self.factors.mean + factor + np.concatenate((path.reshape(size, width), marks), axis=1)
        tail = rng.normal(*self.tail, size=size)
        return result, tail

    def generate(self, arm, rng):
        marks, tail = self.draw_marks(arm, rng)
        return realize(self, marks[0], float(tail[0]))


def fit(tree, training, template, dt):
    times, profiles, start = template
    path, other, fractions, balance, splits, tail = [], [], [], [], [], []
    r1_layout = prior.MarkLayout.for_tree(tree).slices
    for data in training:
        geom = shell_marks(data)
        latent, _ = transform_paths(data, prior.Shell(times, profiles, geom), dt)
        path.append(np.stack([sample_path(latent[data.visible(i), i]) for i in range(len(tree.names))]))
        existing, _, curves, root = prior.extract_marks(tree, data, dt)
        share = np.r_[existing[r1_layout["root_share"]], existing[r1_layout["split_share"]]]
        fractions.append(expit(existing[r1_layout["split_share"]]))
        other.append(np.r_[data.events * dt, share, geom])
        balance.append(root)
        splits.append(curves)
        tail.append(data.tail * dt)
    path, other = np.stack(path), np.stack(other)
    vals = np.c_[path.reshape(len(training), -1), other]
    n_clock = len(tree.events)
    n_shares = len(tree.roots) - 1 + n_clock
    blocks = ["centroid"] * (path[0].size) + ["time"] * n_clock + ["share"] * n_shares + ["shell"] * 3
    factor = prior.fit_factors(vals, blocks, [0] * len(blocks))
    w = path[0].size
    index = {cell: i for i, cell in enumerate(tree.events)}
    parents = tuple(index[tree.parents[i]] if i in tree.parents else -1 for i in tree.events)
    center, time_center = path - path.mean(axis=0), other[:, :n_clock] - other[:, :n_clock].mean(axis=0)
    marker_sd = other.std(axis=0, ddof=1)
    frac = np.mean(fractions, axis=0)
    residuals = {}
    for arm in ("J", "B"):
        load = factor.loadings[:w].reshape(path.shape[1:] + (2,))
        sd = factor.residual[:w].reshape(path.shape[1:])
        sd_marks = factor.residual[w:]
        load_marks = factor.loadings[w:w + n_clock]
        if arm == "B":
            load, load_marks = np.zeros_like(load), np.zeros_like(load_marks)
            sd, sd_marks = path.std(axis=0, ddof=1), marker_sd
        residuals[arm] = Residual(sd, correlation_matrix(center, load, sd),
                                  bridge_parameters(tree, center, load, sd, frac), sd_marks,
                                  parent_clock(time_center, load_marks, sd_marks[:n_clock], parents))
    return Model(tree, factor, residuals, parents, frac, np.mean(balance, axis=0),
                 np.mean(splits, axis=0), np.array([np.mean(tail), np.std(tail, ddof=1)]),
                 dt, times, profiles, start)


def sample_shares(tree, frames, born, end, stop, root_mark, split_mark, balance, dynamics):
    root_age = (frames - frames[0]) / max(1, stop - frames[0] - 1) if len(frames) else frames
    roots = np.c_[root_mark + PchipInterpolator(prior.AGES, balance)(root_age), np.zeros(len(frames))]
    mass = np.zeros((len(frames), len(tree.names)))
    mass[:, list(tree.roots)] = np.exp(roots - logsumexp(roots, axis=1, keepdims=True))
    closure = np.empty((len(tree.events), 1))
    for j, parent in enumerate(tree.events):
        a, b = tree.children[parent]
        duration = max(1, stop - end[parent] - 1)
        age = np.clip((frames - end[parent]) / duration, 0., 1.)
        fraction = expit(split_mark[j] + PchipInterpolator(prior.AGES, dynamics[j])(age))
        mass[:, a] = fraction * mass[:, parent]
        mass[:, b] = (1 - fraction) * mass[:, parent]
        closure[j, 0] = np.abs(mass[:, a] + mass[:, b] - mass[:, parent]).max(initial=0.)
    active = (frames[:, None] >= born) & (frames[:, None] < end)
    return np.where(active, mass, np.nan), closure


def realize(fitted, marks, duration):
    tree = fitted.tree
    n = len(tree.names)
    width = n * len(AGES) * 3
    n_clock = len(tree.events)
    paths = marks[:width].reshape(n, len(AGES), 3)
    clock, share, geom = np.split(marks[width:], [n_clock, len(marks) - width - 3])
    events = np.rint((clock - np.sort(clock)[3]) / fitted.dt).astype(int)
    tail = int(np.rint(duration / fitted.dt))
    stop = int(events.max()) + tail
    frames = np.arange(fitted.start, stop)
    born, end = tree.bounds(events, fitted.start, stop)
    root, split = np.split(share, [len(tree.roots) - 1])
    shares, closure = sample_shares(tree, frames, born, end, stop, root, split, fitted.balance, fitted.splits)
    shell = prior.Shell(fitted.shape_times, fitted.radial, geom)
    points = np.full((len(frames), n, 3), np.nan)
    for i in range(n):
        visible = np.flatnonzero(np.isfinite(shares[:, i]))
        if len(visible):
            ages = (frames[visible] - born[i]) / max(1, end[i] - born[i] - 1)
            points[visible, i] = PchipInterpolator(AGES, paths[i])(ages)
    scales = np.empty((len(frames), 3))
    for i, frame in enumerate(frames):
        t = frame * fitted.dt
        active = np.isfinite(shares[i])
        points[i, active] = from_shell(points[i, active], shell, t)
        scales[i] = shell.axes(shell.profile(t))
    data = prior.Skeleton(frames, center_frames(points, shares), shares,
                          np.c_[np.full(len(frames), geom[0]), np.log(scales)], events, tail)
    return data, shell, closure


def shell_six():
    return ndimage.generate_binary_structure(3, 1)


def connected_shell(mask):
    labels, size = ndimage.label(mask, structure=shell_six())
    if size == 0:
        raise ValueError("empty level set")
    largest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    return ndimage.binary_fill_holes(labels == largest, structure=shell_six())


def fixed_capacity(values, target):
    shape = values.shape
    linear = values.ravel()
    if target <= 0 or target >= len(linear):
        raise ValueError("target must fit inside nonempty raster with exterior padding")
    initial = np.zeros(len(linear), dtype=bool)
    initial[np.argpartition(linear, target - 1)[:target]] = True
    mask = connected_shell(initial.reshape(shape))
    difference = target - int(mask.sum())
    if not difference:
        return mask, 0
    # Filling an internal void or dropping a disconnected island can change
    # volume. Adjust only at the boundary, in increasing level-set penalty.
    grow = difference > 0
    structure = shell_six()

    surface = ((ndimage.binary_dilation(mask, structure) & ~mask) if grow
               else (mask & ~ndimage.binary_erosion(mask, structure)))
    priorities = (values if grow else -values).ravel()
    initial_candidates = np.flatnonzero(surface)
    pending = set(initial_candidates)
    queue = [(priorities[i], i) for i in initial_candidates]
    heapify(queue)
    offsets = tuple(np.asarray(x) for x in product((-1, 0, 1), repeat=3))
    changed = 0
    upper = np.asarray(shape) - 1
    while queue and changed < abs(difference):
        _, index = heappop(queue)
        pending.remove(index)
        point = np.asarray(np.unravel_index(index, shape))
        if np.any(point == 0) or np.any(point == upper) or mask[tuple(point)] == grow:
            continue
        box = tuple(slice(i - 1, i + 2) for i in point)
        region = mask[box].copy()
        # This condition also rejects subsequently invalidated candidates.
        face = region[structure].copy()
        face[3] = not grow
        if not np.any(face == grow):
            continue
        region[1, 1, 1] = grow
        if ndimage.label(region, structure)[1] != 1 or ndimage.label(~region, structure)[1] != 1:
            continue
        mask[tuple(point)] = grow
        changed += 1
        for offset in offsets:
            neighbor = point + offset
            if np.any(neighbor == 0) or np.any(neighbor == upper) or mask[tuple(neighbor)] == grow:
                continue
            key = np.ravel_multi_index(neighbor, shape)
            if key not in pending:
                heappush(queue, (priorities[key], key))
                pending.add(key)
    if changed != abs(difference):
        raise ValueError("no topology-preserving boundary voxel available")
    assert int(mask.sum()) == target and ndimage.label(mask, structure)[1] == 1
    assert np.array_equal(ndimage.binary_fill_holes(mask, structure), mask)
    return mask, difference


def q_shell(shell, minutes, center, axes, sites, shares, metric, step, volume=None):
    profile = shell.profile(minutes)
    scales = shell.axes(profile)
    if volume is None:
        volume = float(np.exp(shell.log_volume_ratio[0]))
    target = int(np.rint(volume / step**3))
    share = shares / shares.sum()
    radii = np.cbrt(3 * volume * share / (4 * np.pi))
    metrics = metric / np.cbrt(np.linalg.det(metric))[:, None, None]
    rim = (prior.DIRECTIONS * profile[..., None] * scales) @ axes.T
    bounds_low = np.minimum((1.5 * rim).min(axis=(0, 1)) + center, sites.min(axis=0))
    bounds_high = np.maximum((1.5 * rim).max(axis=(0, 1)) + center, sites.max(axis=0))
    low = np.floor(bounds_low / step).astype(int) - 2
    high = np.ceil(bounds_high / step).astype(int) + 3
    lanes = [np.arange(a, b) * step for a, b in zip(low, high, strict=True)]
    score = np.empty(tuple(high - low), dtype=float)
    # Evaluate the formula on the actual decoder grid. One slab at a time
    # avoids a temporary array of size cells × voxels.
    yz = np.stack(np.meshgrid(*lanes[1:], indexing="ij"), axis=-1)
    for start in range(0, len(lanes[0]), 8):
        block = lanes[0][start:start + 8]
        points = np.empty((len(block), *yz.shape[:2], 3))
        points[..., 0] = block[:, None, None]
        points[..., 1:] = yz
        flat = points.reshape(-1, 3)
        local = (flat - center) @ axes / scales
        radial = prior.radial_at(profile, local)
        m = np.linalg.norm(local, axis=1) / radial
        acc = np.full(len(flat), -np.inf)
        for site, tensor, radius in zip(sites, metrics, radii, strict=True):
            relative = flat - site
            squared = np.einsum("ij,jk,ik->i", relative, tensor, relative)
            acc = np.logaddexp(acc, -8 * np.sqrt(np.maximum(0., squared)) / radius)
        score[start:start + len(block)] = (.7 * m - .3 * acc / 8).reshape(points.shape[:-1])
    mask, adjustment = fixed_capacity(score, target)
    assert all(not mask.take(edge, axis=k).any() for k in range(3) for edge in (0, -1)), "Q reached raster bounds"
    return mask, low, adjustment
