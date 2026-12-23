"""Lineage-constrained stochastic skeletons and the registered first-round scores."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import expit, logsumexp

SEED = 20261221
SAMPLES = 256
GROUPS = 512
BANDS = ("4–8", "9–16", "17–24")
BLOCKS = ("centroid", "share", "time", "shell")
STAGES = (4, 8, 14, 24)
AGES = np.array([0., .5, 1.])


def random_stream(fold, number, purpose=0):
    return np.random.default_rng(np.random.SeedSequence([SEED, fold, number, purpose]))


@dataclass(frozen=True)
class Lineage:
    names: tuple
    roots: tuple
    events: tuple
    children: dict
    parents: dict
    branches: tuple
    tips: tuple

    @classmethod
    def from_rosters(cls, rosters, mothers, *, roots=4, tips=24, divisions=20):
        names = tuple(sorted(set.union(*map(set, rosters))))
        ids = {name: i for i, name in enumerate(names)}
        first, last = set(rosters[0]), set(rosters[-1])
        assert len(first) == roots and len(last) == tips, "wrong boundary rosters"
        assert len(names) == roots + 2 * divisions, "wrong number of named cells"
        children = defaultdict(list)
        births, ends = {}, {}
        for name in names:
            visible = [i for i, r in enumerate(rosters) if name in r]
            births[name], ends[name] = visible[0], visible[-1] + 1
            assert visible == list(range(visible[0], visible[-1] + 1)), f"discontinuous cell {name}"
            if name not in first:
                mother = mothers.get(name)
                assert mother in ids, f"missing mother of {name}"
                children[mother].append(name)
        assert set(children) == set(names) - last and len(children) == divisions, "wrong set of mothers"
        for name, pair in children.items():
            assert len(pair) == 2, f"wrong number of daughters of {name}"
            assert all(births[d] == ends[name] for d in pair), f"unsynchronized split of {name}"
        root_of = {}
        for name in sorted(names, key=lambda n: births[n]):
            root_of[name] = name if name in first else root_of[mothers[name]]
        root_ids = tuple(ids[n] for n in sorted(first))
            # Use parent depth, independent of the spelling of lineage names.
        depth = {name: 0 for name in first}
        for name in sorted(names, key=lambda n: births[n]):
            if name not in first:
                depth[name] = depth[mothers[name]] + 1
        events = tuple(ids[n] for n in sorted(children, key=lambda n: (depth[n], n)))
        indexed = {ids[n]: tuple(ids[d] for d in pair) for n, pair in children.items()}
        return cls(names, root_ids, events, indexed, {d: m for m, pair in indexed.items() for d in pair},
                   tuple(ids[root_of[n]] for n in names), tuple(ids[n] for n in sorted(last)))

    def bounds(self, event_frames, start, stop):
        born = np.full(len(self.names), start)
        end = np.full(len(self.names), stop)
        for mother, t in zip(self.events, event_frames, strict=True):
            end[mother] = t
            born[list(self.children[mother])] = t
        return born, end

    def roster(self, event_frames, frame):
        born, end = self.bounds(event_frames, -np.inf, np.inf)
        return np.flatnonzero((born <= frame) & (frame < end))

    def waiting(self, event_frames, mother):
        return event_frames[self.events.index(self.names.index(mother))]


def split(center, separation, share):
    portion = np.array([share, 1 - share])
    offsets = np.array([portion[1], -portion[0]])[:, None] * separation
    return center + offsets, portion


@dataclass(frozen=True)
class Factors:
    mean: np.ndarray
    loadings: np.ndarray
    residual: np.ndarray
    groups: tuple
    correlated: tuple

    def draw(self, arm, rng, *, size=None):
        count = 1 if size is None else size
        noise = rng.normal(size=(count, len(self.mean)))
        for columns, lower in self.correlated:
            noise[:, columns] = noise[:, columns] @ lower.T
        # The two arms have the same marginal covariance within each group.
        common = rng.normal(size=(count, self.loadings.shape[1]))
        perturb = noise * self.residual + common @ self.loadings.T
        if arm == "B":
            for columns in self.groups:
                independent = rng.normal(size=common.shape)
                perturb[:, columns] = (noise[:, columns] * self.residual[columns]
                                        + independent @ self.loadings[columns].T)
        elif arm != "J":
            raise ValueError(f"unknown arm: {arm}")
        draws = self.mean + perturb
        return draws[0] if size is None else draws


def fit_factors(values, modules, branches, trajectories=()):
    values = np.asarray(values)
    mean = values.mean(axis=0)
    variance = values.var(axis=0, ddof=1)
    scale = np.ones_like(mean)
    for module in dict.fromkeys(modules):
        selected = np.asarray([m == module for m in modules]) & (variance >= 1e-12)
        scale[selected] = np.sqrt(variance[selected] * selected.sum())
    _, singular, directions = np.linalg.svd((values - mean) / scale, full_matrices=False)
    loadings = (directions[:2].T * scale[:, None]) * (singular[:2] / np.sqrt(2 * (len(values) - 1)))
    # Small roundoff can make an otherwise zero coordinate variance negative.
    remaining = np.maximum(0., variance - np.sum(loadings**2, axis=1))
    groups = defaultdict(list)
    for i, pair in enumerate(zip(modules, branches, strict=True)):
        groups[pair].append(i)
    correlated = []
    for columns in trajectories:
        delta = AGES[:len(columns), None] - AGES[None, :len(columns)]
        lower = np.linalg.cholesky(np.exp(-delta**2 / (2 * .5**2)))
        correlated.append((columns, lower))
    return Factors(mean, loadings, np.sqrt(remaining), tuple(groups.values()), tuple(correlated))


def nearest(candidates, training):
    return cdist(candidates, training).min(axis=1)


def copy_check(distance, reference):
    exact = int(np.count_nonzero(distance <= 1e-12))
    fraction = float(np.mean(distance < np.min(reference)))
    return fraction, exact, fraction <= .10 and exact == 0


def knots(values):
    last = len(values) - 1
    lower, upper = last // 2, (last + 1) // 2
    return np.stack((values[0], (values[lower] + values[upper]) / 2, values[-1]))


def band_index(count):
    return int(count >= 9) + int(count >= 17)


@dataclass(frozen=True)
class Skeleton:
    frames: np.ndarray
    position: np.ndarray
    share: np.ndarray
    shell: np.ndarray
    events: np.ndarray
    tail: int

    @property
    def active(self):
        return np.isfinite(self.share)

    def visible(self, index):
        return np.flatnonzero(self.active[:, index])

    def sites(self, index):
        return self.position[self.visible(index), index]


PHI = np.linspace(0., np.pi, 65)
THETA = np.linspace(-np.pi, np.pi, 129)
DIRECTIONS = np.stack(np.broadcast_arrays(
    np.sin(PHI[:, None]) * np.cos(THETA),
    np.sin(PHI[:, None]) * np.sin(THETA),
    np.cos(PHI[:, None])), axis=-1)


def angles(x):
    xy = np.hypot(x[..., 0], x[..., 1])
    return np.stack((np.arctan2(xy, x[..., 2]), np.arctan2(x[..., 1], x[..., 0])), axis=-1)


def radial_at(profile, x):
    return RegularGridInterpolator((PHI, THETA), profile)(angles(x))


@dataclass(frozen=True)
class Shell:
    times: np.ndarray
    radial: np.ndarray
    log_volume_ratio: np.ndarray

    def profile(self, minutes):
        right = int(np.searchsorted(self.times, minutes))
        if right == 0 or right == len(self.times):
            return self.radial[0 if right == 0 else -1]
        left = right - 1
        a = (minutes - self.times[left]) / (self.times[right] - self.times[left])
        return (1. - a) * self.radial[left] + a * self.radial[right]

    def axes(self, profile):
        raw = np.exp(np.r_[self.log_volume_ratio[1:], 0.])
        radial_cube = np.mean(profile[:, :-1]**3, axis=1)
        volume = 2 * np.pi / 3 * np.trapezoid(radial_cube * np.sin(PHI), PHI) * raw.prod()
        return raw * np.cbrt(np.exp(self.log_volume_ratio[0]) / volume)

    def contains(self, points, minutes):
        shape = self.profile(minutes)
        normalized = points / self.axes(shape)
        return np.linalg.norm(normalized, axis=1) <= radial_at(shape, normalized)

    def rasterize(self, minutes, center, axes, step):
        radial = self.profile(minutes)
        scales = self.axes(radial)
        surface = (DIRECTIONS * radial[..., None] * scales) @ axes.T
        low = np.floor((center + surface.min(axis=(0, 1))) / step).astype(int) - 2
        high = np.ceil((center + surface.max(axis=(0, 1))) / step).astype(int) + 3
        lattice = np.indices(high - low, dtype=float).reshape(3, -1).T + low
        normalized = (lattice * step - center) @ axes / scales
        mask = np.linalg.norm(normalized, axis=1) <= radial_at(radial, normalized)
        return mask.reshape(high - low), low


def fit_shell(profiles, times):
    return np.mean(times, axis=0), np.mean(profiles, axis=0)


def _subtrees(tree, skeleton):
    weight = np.nan_to_num(skeleton.share).copy()
    for mother in reversed(tree.events):
        weight[:, mother] += weight[:, list(tree.children[mother])].sum(axis=1)
    return weight


def log_share(share):
    return np.log(share[:-1] / share[-1])


@dataclass(frozen=True)
class MarkLayout:
    labels: tuple
    modules: tuple
    branches: tuple
    trajectories: tuple
    slices: dict

    @classmethod
    def for_tree(cls, tree):
        names = tree.names
        labels, modules, branches, paths, slices = [], [], [], [], {}

        def add(group, keys, roots, module=None):
            end = len(labels) + len(keys)
            slices[group] = slice(len(labels), end)
            labels.extend(f"{group}/{key}" for key in keys)
            modules.extend([module or group] * len(keys))
            branches.extend(roots)
            return end - len(keys)

        samples = tuple(tree.roots)
        add("shell", ("volume", "axis0_over2", "axis1_over2"), [-1] * 3)
        add("clock", tuple(names[i] for i in tree.events) + ("tail",),
            [tree.branches[i] for i in tree.events] + [-1])
        add("root_share", tuple(names[i] for i in samples[:-1]), [-1] * (len(samples) - 1), "share")
        add("split_share", tuple(names[i] for i in tree.events), [tree.branches[i] for i in tree.events], "share")
        add("site", tuple(f"{names[i]}/{axis}" for i in samples for axis in range(3)),
            np.repeat(samples, 3), "centroid")
        add("separation", tuple(f"{names[i]}/{axis}" for i in tree.events for axis in range(3)),
            np.repeat([tree.branches[i] for i in tree.events], 3), "centroid")
        base = add("displacement", tuple(f"{name}/{axis}/{age}" for name in names for axis in range(3)
                                          for age in (.5, 1.)),
                   np.repeat(tree.branches, 6), "centroid")
        # Start is fixed at zero. The other two coordinates span ages .5 and 1.
        paths.extend([base + i, base + i + 1] for i in range(0, 6 * len(names), 2))
        return cls(tuple(labels), tuple(modules), tuple(branches), tuple(paths), slices)


def extract_marks(tree, skeleton, dt):
    first = {cell: skeleton.visible(cell)[0] for cell in range(len(tree.names))}
    last = {cell: skeleton.visible(cell)[-1] for cell in first}
    event_row = {i: first[tree.children[i][0]] for i in tree.events}
    weights = _subtrees(tree, skeleton)
    clock, share, separation, bridge, dynamics = [], [], [], [], []
    for mother in tree.events:
        row = event_row[mother]
        a, b = tree.children[mother]
        child_share = skeleton.share[row, [a, b]]
        share.append(np.log(child_share[0] / child_share[1]))
        child_x = skeleton.position[row, [a, b]]
        separation.append(child_x[0] - child_x[1])
        bridge.append(np.average(child_x, weights=child_share, axis=0) - skeleton.position[last[mother], mother])
        clock.append(skeleton.frames[row] * dt if mother in tree.roots else np.log((row - first[mother]) * dt))
        future = weights[row:, [a, b]]
        curve = knots(np.log(future[:, 0] / future[:, 1])) - share[-1]
        dynamics.append(curve)
    start = skeleton.position[0, list(tree.roots)]
    drift = knots(np.stack([log_share(row) for row in weights[:, list(tree.roots)]]))
    displacements = np.stack([knots(skeleton.sites(i)).T for i in first])
    displacements = displacements[:, :, 1:] - displacements[:, :, :1]
    mean_shell = skeleton.shell.mean(axis=0)
    log_volume_ratio = np.r_[mean_shell[0], mean_shell[1:3] - mean_shell[3]]
    values = np.r_[log_volume_ratio, clock, np.log(skeleton.tail * dt),
                   log_share(skeleton.share[0, list(tree.roots)]), share, start.ravel(),
                   np.ravel(separation), displacements.ravel()]
    return values, np.asarray(bridge), np.asarray(dynamics), drift - drift[0]


def clock_variance(values, capacity, tree):
    covariance = np.cov(values, rowvar=False)
    cycles = [i for i, cell in enumerate(tree.events) if cell not in tree.roots]
    unrelated = [covariance[a, b] for a, b in combinations(cycles, 2)
                 if tree.branches[tree.events[a]] != tree.branches[tree.events[b]]]
    whole = min(max(0., float(np.mean(unrelated))) if unrelated else 0., min(capacity[cycles], default=0.))
    sisters = [(a, b) for a, b in combinations(cycles, 2)
               if tree.parents[tree.events[a]] == tree.parents[tree.events[b]]]
    excess = [covariance[a, b] - whole for a, b in sisters]
    common = max(0., float(np.mean(excess))) if excess else 0.
    shared = tuple((a, b, min(common, capacity[a] - whole, capacity[b] - whole)) for a, b in sisters)
    return cycles, whole, shared


@dataclass(frozen=True)
class Model:
    tree: Lineage
    layout: MarkLayout
    clock: tuple
    factors: Factors
    bridge: np.ndarray
    ratios_curve: np.ndarray
    root_curve: np.ndarray
    start: int
    shape_time: np.ndarray
    radial: np.ndarray
    dt: float

    def generate(self, arm, rng):
        marks = self.factors.draw(arm, rng)
        fields = self.layout.slices
        event_mark = marks[fields["clock"]]
        cycles, whole, sisters = self.clock
        event_mark[cycles] += rng.normal() * np.sqrt(whole)
        for a, b, variance in sisters:
            event_mark[[a, b]] += rng.normal() * np.sqrt(variance)
        return generate(self, marks)


def fit_model(tree, training, shape_time, radial, dt):
    layout = MarkLayout.for_tree(tree)
    values, bridge, curves, root_curves = map(np.stack, zip(
        *(extract_marks(tree, sample, dt) for sample in training), strict=True))
    factor = fit_factors(values, layout.modules, layout.branches, layout.trajectories)
    clock = layout.slices["clock"]
    cycles, whole, shared = clock_variance(values[:, clock], factor.residual[clock]**2, tree)
    residual = factor.residual**2
    clock_residual = residual[clock]
    clock_residual[cycles] -= whole
    for a, b, variance in shared:
        clock_residual[[a, b]] -= variance
    factor = Factors(factor.mean, factor.loadings, np.sqrt(np.maximum(0., residual)),
                     factor.groups, factor.correlated)
    return Model(tree, layout, (cycles, whole, shared), factor, bridge.mean(axis=0),
                 curves.mean(axis=0), root_curves.mean(axis=0),
                 int(np.rint(np.median([s.frames[0] for s in training]))), shape_time, radial, dt)


def generate(model, marks):
    tree, sl, dt = model.tree, model.layout.slices, model.dt
    clock, tail = marks[sl["clock"]][:-1], float(np.exp(marks[sl["clock"]][-1]))
    raw = np.full(len(tree.names), np.nan)
    for i, value in zip(tree.events, clock, strict=True):
        raw[i] = value if i in tree.roots else raw[tree.parents[i]] + np.exp(value)
    # Each split increases the active roster by one, including ties on the grid.
    zero = np.sort(raw[list(tree.events)])[3]
    events = np.rint((raw[list(tree.events)] - zero) / dt).astype(int)
    tail = int(np.rint(tail / dt))
    stop = int(events.max()) + tail
    frames = np.arange(model.start, stop)
    born, end = tree.bounds(events, model.start, stop)
    shares = np.full((len(frames), len(tree.names)), np.nan)
    positions = np.full((*shares.shape, 3), np.nan)
    shell = Shell(model.shape_time, model.radial, marks[sl["shell"]])
    difference = marks[sl["displacement"]].reshape(-1, 3, 2).transpose(0, 2, 1)
    difference = np.concatenate((np.zeros_like(difference[:, :1]), difference), axis=1)
    starts = np.zeros_like(difference[:, 0])
    starts[list(tree.roots)] = marks[sl["site"]].reshape(-1, 3)
    sep = marks[sl["separation"]].reshape(-1, 3)
    log_split = marks[sl["split_share"]]
    frac = expit(log_split)
    terminal_offset = difference[:, -1] * ((end - born) > 1)[:, None]
    for j, i in enumerate(tree.events):
        center = starts[i] + terminal_offset[i] + model.bridge[j]
        starts[list(tree.children[i])], _ = split(center, sep[j], frac[j])
    root_age = (frames - model.start) / max(1, stop - model.start - 1)
    log_root = np.c_[marks[sl["root_share"]] + PchipInterpolator(AGES, model.root_curve)(root_age),
                     np.zeros(len(frames))]
    mass = np.zeros_like(shares)
    mass[:, list(tree.roots)] = np.exp(log_root - logsumexp(log_root, axis=1, keepdims=True))
    closure = np.empty((len(events), 2))
    for j, i in enumerate(tree.events):
        a, b = tree.children[i]
        duration = max(1, stop - end[i] - 1)
        age = np.clip((frames - end[i]) / duration, 0, 1)
        log_odds = log_split[j] + PchipInterpolator(AGES, model.ratios_curve[j])(age)
        first = expit(log_odds)
        mass[:, a] = first * mass[:, i]
        mass[:, b] = (1 - first) * mass[:, i]
        row = end[i] - model.start
        if 0 <= row < len(frames):
            closure[j, 0] = abs(mass[row, a] + mass[row, b] - mass[row, i])
        else:
            closure[j, 0] = np.nan
        center = starts[i] + terminal_offset[i] + model.bridge[j]
        closure[j, 1] = np.linalg.norm(frac[j] * starts[a] + (1 - frac[j]) * starts[b] - center)
    for i in range(len(tree.names)):
        selected = (born[i] <= frames) & (frames < end[i])
        age = (frames[selected] - born[i]) / max(1, end[i] - born[i] - 1)
        positions[selected, i] = starts[i] + PchipInterpolator(AGES, difference[i])(age)
        shares[selected, i] = mass[selected, i]
    translation = np.nansum(shares[..., None] * positions, axis=1)
    positions -= translation[:, None]
    scales = [shell.axes(shell.profile(frame * dt)) for frame in frames]
    summary = np.column_stack((np.full(len(frames), marks[sl["shell"]][0]), np.log(np.asarray(scales).reshape(-1, 3))))
    result = Skeleton(frames, positions, shares, summary, events, tail)
    return result, shell, closure


def min_distance(skeleton):
    return min((pdist(row[np.isfinite(row[:, 0])]).min(initial=np.inf) for row in skeleton.position),
               default=np.inf)


def legality(tree, skeleton, shell, closure, threshold, dt):
    frames, events = skeleton.frames, skeleton.events
    if not len(frames):
        return None, "empty_window", "", False
    born, end = tree.bounds(events, frames[0], frames[-1] + 1)
    repeated = []
    for j, mother in enumerate(tree.events):
        if events[j] <= born[mother]:
            repeated.append((int(events[j]), "split_at_or_before_birth", tree.names[mother]))
    if skeleton.tail < 1:
        repeated.append((int(events.max()), "empty_24_cell_segment", ""))
    for j, t in enumerate(events):
        if np.any(closure[j] > 1e-10):
            repeated.append((int(t), "split_conservation", tree.names[tree.events[j]]))
    if tuple(np.flatnonzero(skeleton.active[0])) != tree.roots:
        repeated.append((int(frames[0]), "wrong_initial_roster", ""))
    if tuple(np.flatnonzero(skeleton.active[-1])) != tree.tips:
        repeated.append((int(frames[-1]), "wrong_terminal_roster", ""))
    near = False
    for j, frame in enumerate(frames):
        active = skeleton.active[j]
        points, volume = skeleton.position[j, active], skeleton.share[j, active]
        distance = pdist(points).min(initial=np.inf)
        near |= bool(distance < threshold)
        if not 4 <= len(points) <= 24:
            repeated.append((int(frame), "wrong_roster_size", ""))
        if (volume <= 0).any() or abs(volume.sum() - 1) > 1e-10:
            repeated.append((int(frame), "invalid_volume_share", ""))
        if distance <= 1e-12:
            repeated.append((int(frame), "coincident_centroids", ""))
        outside = ~shell.contains(points, frame * dt)
        if outside.any():
            names = np.asarray(tree.names)[active][outside]
            repeated.append((int(frame), "centroid_outside_shell", ";".join(names)))
    if not repeated:
        return None, "", "", near
    return (*min(repeated, key=lambda row: row[0]), near)


def feature_labels(tree):
    names = tree.names
    return dict(centroid=[f"{name}/{u}/{axis}" for name in names for u in AGES for axis in range(3)],
                share=[f"split/{names[i]}" for i in tree.events] +
                [f"root/{names[i]}" for i in tree.roots[:-1]],
                time=[names[i] for i in tree.events] + ["tail"],
                shell=["log_volume", "log_axis0", "log_axis1", "log_axis2"])


def features(tree, skeleton, dt):
    centroid = np.full((len(tree.names), 3, 3), np.nan)
    shares = np.full(len(tree.events) + len(tree.roots) - 1, np.nan)
    for i in range(len(tree.names)):
        points = skeleton.sites(i)
        if len(points):
            centroid[i] = knots(points)
    for j, (mother, t) in enumerate(zip(tree.events, skeleton.events, strict=True)):
        hit = np.searchsorted(skeleton.frames, t)
        if hit < len(skeleton.frames) and skeleton.frames[hit] == t:
            with np.errstate(divide="ignore", invalid="ignore"):
                shares[j] = log_share(skeleton.share[hit, list(tree.children[mother])])[0]
    if len(skeleton.frames):
        shares[len(tree.events):] = log_share(skeleton.share[0, list(tree.roots)])
    return dict(centroid=centroid.ravel(), share=shares, time=np.r_[skeleton.events, skeleton.tail] * dt,
                shell=skeleton.shell.mean(axis=0) if len(skeleton.frames) else np.full(4, np.nan))


def branches_at_stages(tree):
    pairs = [(a, b) for a, b in combinations(range(len(tree.names)), 2)
             if tree.branches[a] != tree.branches[b]]
    return [(stage, a, b) for stage in STAGES for a, b in pairs]


def sister_events(tree):
    return [(a, b) for a, b in combinations(tree.events, 2)
            if a in tree.parents and b in tree.parents and tree.parents[a] == tree.parents[b]]


def joint(tree, skeleton, dt, stage_pairs, sister_pairs):
    counts = skeleton.active.sum(axis=1)
    by_stage = {}
    for stage in STAGES:
        index = np.flatnonzero(counts >= stage)
        by_stage[stage] = skeleton.position[index[0]] if len(index) else np.full((len(tree.names), 3), np.nan)
    cross = np.asarray([by_stage[stage][a] - by_stage[stage][b] for stage, a, b in stage_pairs])
    directions = []
    for mother, t in zip(tree.events, skeleton.events, strict=True):
        a, b = tree.children[mother]
        j = np.searchsorted(skeleton.frames, t)
        pos = skeleton.position[j] if j < len(counts) and skeleton.frames[j] == t else None
        vec = pos[a] - pos[b] if pos is not None else np.full(3, np.nan)
        length = np.linalg.norm(vec)
        directions.extend(vec / length if length > 0 else np.full(3, np.nan))
    event = dict(zip(tree.events, skeleton.events, strict=True))
    cycles = [(event[a] - event[b]) * dt for a, b in sister_pairs]  # Sisters have a common birth.
    axes = skeleton.shell[:, 1:].mean(axis=0) if len(counts) else np.full(3, np.nan)
    return dict(branch_distance=np.linalg.norm(cross, axis=1),
                split_shell=np.r_[directions, axes[:2] - axes[2]],
                sister_period=np.asarray(cycles))


TIME_METRICS = ("displacement_1", "displacement_3", "displacement_7", "acceleration",
                "residual_correlation_7", "division_jump")
TIME_GATE = ("displacement_3", "displacement_7", "residual_correlation_7", "division_jump")


def time_scores(tree, skeleton, dt, order=None):
    position = skeleton.position if order is None else skeleton.position[order]
    parts = defaultdict(list)
    for i in range(len(tree.names)):
        x = position[:, i]
        for lag in (1, 3, 7):
            parts[f"displacement_{lag}"].extend(np.linalg.norm(x[lag:] - x[:-lag], axis=1))
        parts["acceleration"].extend(np.linalg.norm(np.diff(x, n=2, axis=0), axis=1) / dt**2)
        good = np.flatnonzero(np.isfinite(x[:, 0]))
        if len(good) > 7:
            y = x[good]
            u = np.linspace(0, 1, len(y))
            k = knots(y)
            trend = np.stack([np.interp(u, AGES, k[:, j]) for j in range(3)], axis=1)
            residual = np.full_like(x, np.nan)
            residual[good] = y - trend
            ok = np.isfinite(residual[7:, 0]) & np.isfinite(residual[:-7, 0])
            parts["residual_early"].extend(residual[:-7][ok].ravel())
            parts["residual_late"].extend(residual[7:][ok].ravel())
    # Traverse real transitions in the order under test, including absence of a synchronized pair.
    weights = skeleton.share if order is None else skeleton.share[order]
    for i, j in enumerate(range(1, len(position))):
        for mother in tree.events:
            a, b = tree.children[mother]
            if (np.isfinite(weights[i, mother]) and not np.isfinite(weights[j, mother])
                    and np.isfinite(weights[j, [a, b]]).all()):
                midpoint = np.average(position[j, [a, b]], weights=weights[j, [a, b]], axis=0)
                parts["division_jump"].append(np.linalg.norm(midpoint - position[i, mother]))
    left, right = np.asarray(parts["residual_early"]), np.asarray(parts["residual_late"])
    correlated = len(left) > 1 and left.std() > 0 and right.std() > 0
    result = {}
    for metric in TIME_METRICS:
        if metric == "residual_correlation_7":
            result[metric] = float(np.corrcoef(left, right)[0, 1]) if correlated else np.nan
        else:
            values = np.asarray(parts[metric])
            result[metric] = float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else np.nan
    return result


@dataclass(frozen=True)
class Standardization:
    mean: np.ndarray
    sd: np.ndarray
    keep: np.ndarray
    support: np.ndarray

    @classmethod
    def fit(cls, rows):
        rows = np.asarray(rows)
        support = np.isfinite(rows).sum(axis=0)
        mean, sd = np.full(rows.shape[1], np.nan), np.zeros(rows.shape[1])
        observed = support >= 1
        estimable = support >= 2
        mean[observed] = np.nanmean(rows[:, observed], axis=0)
        sd[estimable] = np.nanstd(rows[:, estimable], axis=0, ddof=1)
        return cls(mean, sd, estimable & (sd >= 1e-6), support)

    def apply(self, rows):
        if not self.keep.any():
            raise ValueError("no nonconstant training coordinates")
        z = (np.asarray(rows)[..., self.keep] - self.mean[self.keep]) / self.sd[self.keep]
        return np.where(np.isfinite(z), z, 0.) / np.sqrt(self.keep.sum())


def train_groups(fold, n, m):
    if 2 * m > n:
        raise ValueError("not enough training embryos for two disjoint groups")
    rng = random_stream(fold, 0, 1)
    return np.stack([rng.permutation(n)[:2*m].reshape(2, m) for _ in range(GROUPS)])


def energy_from_distances(left, right, cross):
    return 2 * cross.mean(axis=(-2, -1)) - left.mean(axis=(-2, -1)) - right.mean(axis=(-2, -1))


def group_energy(training, held, candidates, groups):
    distance = squareform(pdist(training))
    a, b = groups[:, 0], groups[:, 1]
    truth = energy_from_distances(distance[a[:, :, None], a[:, None]],
                                  distance[b[:, :, None], b[:, None]],
                                  distance[a[:, :, None], b[:, None]])
    m = len(held)
    k = len(candidates) // m
    draws = candidates[:k*m].reshape(k, m, -1)
    train_within = np.asarray([squareform(pdist(group)) for group in draws])
    cross = cdist(candidates[:k*m], held).reshape(k, m, m)
    comparison = energy_from_distances(train_within, squareform(pdist(held)), cross)
    return truth, comparison


def ratio(value, denominator):
    return float(value / denominator) if denominator > 0 else (0. if value == 0 else np.inf)


def scores(training, held, candidates, groups):
    ref, proposed = group_energy(training, held, candidates, groups)
    cutoff = np.quantile(ref, .95)
    variation = ratio(np.median(pdist(candidates)), np.median(pdist(training)))
    alpha = np.quantile(candidates, [.05, .95], axis=0)
    coverage = np.mean((held >= alpha[0]) & (held <= alpha[1]))
    return dict(rho=ratio(np.median(proposed), cutoff), energy=np.median(proposed),
                reference_p95=cutoff, variation=variation, coverage=coverage), ref, proposed


def selection(gates, joint_rho, hard_failure=False):
    if hard_failure:
        return 1, None
    j, b = joint_rho
    if gates["J"] and sum(x < y for x, y in zip(j, b, strict=True)) >= 3 and np.median(j) < np.median(b):
        return 2, "J"
    if gates["B"]:
        return 3, "B"
    if gates["J"]:
        return 4, "J"
    return 5, None
