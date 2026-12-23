"""Voxel-face contact measurements and descriptive survivor transitions."""

from collections import Counter
from itertools import combinations

import numpy as np

from embryo4d.geometry.power import contact_areas


def named_areas(grid, names, spacing, *, bridge=False):
    """Measure unlike positive faces and optionally span one background voxel."""
    face_area = spacing ** 2
    areas = Counter(contact_areas(grid, face_area))
    if bridge:
        for axis in range(3):
            oriented = np.moveaxis(grid, axis, 0)
            left, mid, right = oriented[:-2], oriented[1:-1], oriented[2:]
            valid = (left > 0) & (mid == 0) & (right > 0) & (left != right)
            edges = np.sort(np.column_stack((left[valid], right[valid])), axis=1)
            pairs, counts = np.unique(edges, axis=0, return_counts=True)
            for (label_a, label_b), count in zip(pairs.tolist(), counts.tolist(), strict=True):
                areas[label_a, label_b] += count * face_area
    named = Counter()
    for (a, b), area in areas.items():
        if a in names and b in names and names[a] != names[b]:
            named[tuple(sorted((names[a], names[b])))] += area
    return dict(named)


def describe_transition(old, new, old_cells, new_cells, threshold):
    survivors = old_cells & new_cells
    pairs = set(combinations(sorted(survivors), 2))
    old_edges = {pair for pair in pairs if old.get(pair, 0.) >= threshold}
    new_edges = {pair for pair in pairs if new.get(pair, 0.) >= threshold}
    return dict(surviving_cells=len(survivors), candidate_pairs=len(pairs),
                possible_gains=len(pairs - old_edges), possible_losses=len(old_edges),
                gains=sorted(new_edges - old_edges), losses=sorted(old_edges - new_edges))
