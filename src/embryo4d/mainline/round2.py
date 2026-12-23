"""Fold-matched metrics for the round-two diagnostic."""
from collections import defaultdict
from itertools import combinations, groupby

import numpy as np
from scipy.spatial.distance import cdist

from .recon_v2 import root_mapping
from .recon_v4 import collapse, network
from .recon_ceiling import THRESHOLD


def distance(x, y, *, paired):
    """Unbiased within-group distance, with an optional cross-group diagonal exclusion."""
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not x.shape[1]:
        raise ValueError("distance requires rows with a shared nonempty coordinate set")
    if min(len(x), len(y)) < 2 or (paired and len(x) != len(y)):
        raise ValueError("distance requires at least two rows per group and aligned paired rows")
    cross = cdist(x, y)
    cross_mean = off_diagonal(cross) if paired else cross.mean()
    return (2 * cross_mean - off_diagonal(cdist(x, x)) -
            off_diagonal(cdist(y, y))) / np.sqrt(x.shape[1])


def off_diagonal(square):
    return square[~np.eye(len(square), dtype=bool)].mean()


def bias_spread(x, y):
    """Compute coordinate-weighted bias and spread in units of held-out SD."""
    x, y = np.asarray(x), np.asarray(y)
    vy = np.var(y, axis=0, ddof=1).mean()
    if not vy > 0:
        return np.nan, np.nan
    return (np.sqrt(np.mean((x.mean(axis=0) - y.mean(axis=0)) ** 2) / vy),
            np.sqrt(np.var(x, axis=0, ddof=1).mean() / vy))


def shuffle_frames(rosters, rng):
    order = {}
    for _, segment in groupby(sorted(rosters), key=rosters.__getitem__):
        frames = list(segment)
        order.update(zip(frames, rng.permutation(frames), strict=True))
    return order


def time_metrics(rosters, normal, orthogonal, parents, order=None):
    """Aggregate windows within one embryo before averaging across embryos."""
    order = {t: t for t in rosters} if order is None else order
    contacts = {t: {p for p, v in orthogonal.get(src, {}).items() if v >= THRESHOLD}
                for t, src in order.items()}
    flickers = ever_in_three = turnovers = ever_in_two = retained = first_contacts = 0
    changes = defaultdict(list)
    for t, first in sorted(rosters.items()):
        if t + 1 not in rosters:
            continue
        second = rosters[t + 1]
        a, b = normal.get(order[t], {}), normal.get(order[t + 1], {})
        x, y = contacts[t], contacts[t + 1]
        if first == second:
            turnovers += len(x ^ y)
            ever_in_two += len(x | y)
        else:
            mapping = root_mapping(first, second, parents)
            if mapping is None:
                raise ValueError(f"no lineage mapping for frames {t}–{t + 1}: {first} → {second}")
            b = collapse(b, mapping)
        if a or b:
            changes[first == second].append(network(a, b, first)["weighted_jaccard"])
        if first == second == rosters.get(t + 2):
            z = contacts[t + 2]
            flickers += len((x & z) - y) + len(y - x - z)
            ever_in_three += len(x | y | z)
            retained += len(x & y & z)
            first_contacts += len(x)
    return dict(flicker=ratio(flickers, ever_in_three), turnover=ratio(turnovers, ever_in_two),
                retained3=ratio(retained, first_contacts),
                change_nodiv=np.mean(changes[True]) if changes[True] else np.nan,
                change_div=np.mean(changes[False]) if changes[False] else np.nan)


def ratio(num, den):
    return num / den if den else np.nan


def share_donors(embryos):
    ordered = sorted(embryos)
    if len(ordered) < 2:
        raise ValueError("the fold needs at least two scored embryos for share rotation")
    return dict(zip(ordered, ordered[1:] + ordered[:1], strict=True))


def q_scale(mark):
    """Decode the explicit volume override and the two stored log axis ratios."""
    return float(np.exp(mark[0])), tuple(mark[1:])


def primary_source(folds, deleted, noise):
    folds, deleted = np.asarray(folds), np.asarray(deleted)
    mean = folds.mean(axis=0)
    if not (np.isfinite(folds).all() and np.isfinite(deleted).all()):
        return None
    k = int(mean.argmax())
    others = np.arange(len(mean)) != k
    if mean[k] <= 0 or np.any(mean[k] <= mean[others]) or (folds[:, k] > 0).sum() < 3:
        return None
    if np.any(deleted[:, k] <= 0) or np.any(deleted[:, k, None] <= deleted[:, others]):
        return None
    if k == len(mean) - 1 and not mean[k] > noise[1]:
        return None
    return k


def cancellation(spread_e, spread_q, bias_e, bias_q, bias_noise_high):
    return 0.80 <= spread_e <= 1.25 and (spread_q < 0.80 or
        (bias_e > bias_q and bias_e - bias_q > bias_noise_high))


def stage_row(body, size):
    return int(np.flatnonzero(body.active.sum(axis=1) >= size)[0])


def pairs(roster):
    return list(combinations(sorted(roster), 2))
