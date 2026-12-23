"""Division-safe endpoint reads and observational controls for Exam A."""

from itertools import combinations, pairwise
from math import floor
from statistics import median

from . import exam_a_arms as arms, exam_a_metrics as metrics
from .exam_a_collection import DT

WIDTHS = (1, 3, 5)
DURATIONS = (10, 20)
SHAPES = {'sphericity': 'sphericity', 'elongation': 'elongation',
          'Ea_depth': 'depth', 'Ep_depth': 'depth'}


def fixed_windows(start, finish, minutes):
    """Use the v2 origin and rounding for both sets of complete windows."""
    windows = []
    pre, index = start, 1
    while (post := start + floor(index * minutes / DT + .5)) <= finish:
        windows.append(metrics.Window(f'{minutes}min', index, pre, post))
        pre, index = post, index + 1
    return windows


def endpoint_frames(active, center, width):
    """Stay in the contiguous division-free segment containing the endpoint."""
    selected = [center]
    for direction in (-1, 1):
        for offset in range(1, width // 2 + 1):
            frame = center + direction * offset
            if active.get(frame) != active[center]:
                break
            selected.append(frame)
    return tuple(sorted(selected))


def median_read(reads, frames, names, *, geometry, width=3):
    """Reduce one arm or observation, with absent labels distinct from zero areas."""
    minimum = 1 if width == 1 else 2
    used = tuple(t for t in frames if t in reads)
    samples = [reads[t] for t in used]
    support = {name: {i for i, read in enumerate(samples) if name in read.present}
               for name in sorted(names)}
    covered = {name for name, indices in support.items() if len(indices) >= minimum}
    areas, incomplete = {}, set()
    n_joint_missing = 0
    for pair in combinations(sorted(covered), 2):
        indices = support[pair[0]] & support[pair[1]]
        if len(indices) < minimum:
            incomplete.update(pair)
            n_joint_missing += 1
        else:
            area = median(samples[i].areas.get(pair, 0.) for i in indices)
            if area:
                areas[pair] = area
    contact = covered - incomplete
    areas = {pair: area for pair, area in areas.items() if set(pair) <= contact}
    resolved = None
    if geometry:
        resolved = {}
        for name in sorted(names):
            values = [read.geometry[name] for read in samples if name in read.geometry]
            if len(values) < minimum:
                continue
            record = {}
            for field in values[0]:
                valid = [row[field] for row in values if row[field] is not None]
                record[field] = median(valid) if len(valid) >= minimum else None
            if record['volume'] is not None:
                resolved[name] = record
    info = dict(frames=';'.join(map(str, frames)), used_frames=';'.join(map(str, used)),
                n_selected=len(frames), n_used=len(used), n_expected_cells=len(names),
                n_cells_missing=len(names - contact), n_edges_missing=(len(names)*(len(names)-1)
                - len(contact)*(len(contact)-1))//2, n_edges_jointly_missing=n_joint_missing,
                status=('insufficient_same_roster_frames' if len(frames) < minimum else
                        'insufficient_reads' if len(used) < minimum else 'ok'))
    if geometry:
        info['n_volume_missing'] = len(names - resolved.keys())
        for metric, field in SHAPES.items():
            eligible = names & {metric.removesuffix('_depth')} if field == 'depth' else names
            info[f'n_{metric}_missing'] = sum(resolved.get(name, {}).get(field) is None for name in eligible)
    prediction = arms.Prediction(contact, areas, resolved) if len(used) >= minimum else None
    return prediction, info


def _network_pair(roots, a, b, leaves_a, leaves_b, divisions, pre, post):
    ga = metrics.root_groups(roots, leaves_a, divisions, pre)
    gb = metrics.root_groups(roots, leaves_b, divisions, post)
    return ga, gb, metrics.covered_roots(ga, a.present) & metrics.covered_roots(gb, b.present)


def _network_distance(a, b, ga, gb, roots):
    before = metrics.mapped_areas(a.areas, ga, roots, arms.THRESHOLD)[0]
    after = metrics.mapped_areas(b.areas, gb, roots, arms.THRESHOLD)[0]
    return metrics.network_metrics(before, after, roots)


def adjacent_reference(window, neighbor, active, divisions, center, other):
    """Report the adjacent-window secant scaled to one frame of elapsed time."""
    result = dict.fromkeys(arms.MEASURES, (None, None, 0))
    if center is None or other is None:
        return result
    pre, post = window.post, neighbor
    ga, gb, nodes = _network_pair(active[window.pre], center, other, active[pre], active[post],
                                  divisions, pre, post)
    net = _network_distance(center, other, ga, gb, nodes)
    gap = abs(post - pre)
    for metric in arms.MEASURES[:2]:
        value = net[metric]
        result[metric] = (value, value / gap if value is not None else None, len(nodes))

    survivors = active[window.pre] & active[pre] & active[post] & center.geometry.keys() & other.geometry.keys()
    for metric, field in SHAPES.items():
        cells = survivors & {metric.removesuffix('_depth')} if field == 'depth' else survivors
        diffs = [abs(center.geometry[name][field] - other.geometry[name][field]) for name in sorted(cells)
                 if center.geometry[name].get(field) is not None and other.geometry[name].get(field) is not None]
        if diffs:
            value = sum(diffs) / len(diffs)
            result[metric] = (value, value / gap, len(diffs))
    events = tuple(event for event in divisions if window.pre < event.frame <= min(pre, post))
    shares = [arms.daughter_shares(arms.daughter_groups(events, active[t], t, ancestry=divisions), read.geometry)
              for t, read in ((pre, center), (post, other))]
    diffs = [abs(shares[0][name] - shares[1][name]) for name in sorted(shares[0].keys() & shares[1].keys())]
    if diffs:
        value = sum(diffs) / len(diffs)
        result['daughter_share'] = (value, value / gap, len(diffs))
    return result


def jitter_rows(active, divisions, reads):
    """Score adjacent frames using lineage mapping and identical roots for paired reads."""
    raw = reads[1]
    for pre, post in pairwise(sorted(active)):
        a, b = raw.get(pre), raw.get(post)
        raw_nodes, raw_jaccard = set(), None
        ga, gb = {}, {}
        if a is not None and b is not None:
            ga, gb, raw_nodes = _network_pair(active[pre], a, b, active[pre], active[post], divisions, pre, post)
            raw_jaccard = _network_distance(a, b, ga, gb, raw_nodes)['jaccard']
        for width in sorted(reads.keys() - {1}):
            smooth = reads[width]
            c, d = smooth.get(pre), smooth.get(post)
            matched = set()
            matched_raw = matched_smooth = None
            if raw_jaccard is not None and c is not None and d is not None:
                matched = raw_nodes & metrics.covered_roots(ga, c.present) & metrics.covered_roots(gb, d.present)
                matched_raw = _network_distance(a, b, ga, gb, matched)['jaccard']
                matched_smooth = _network_distance(c, d, ga, gb, matched)['jaccard']
                if matched_raw is None or matched_smooth is None:
                    matched_raw = matched_smooth = None
            yield dict(pre=pre, post=post, width=width, pre_cells=len(active[pre]), post_cells=len(active[post]),
                       n_divisions=sum(event.frame == post for event in divisions),
                       raw_jaccard=raw_jaccard, n_raw_roots=len(raw_nodes), n_matched_roots=len(matched),
                       raw_matched_jaccard=matched_raw, smoothed_matched_jaccard=matched_smooth)
