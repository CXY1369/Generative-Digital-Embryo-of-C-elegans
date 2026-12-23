"""Event windows and repeatability diagnostics for observed CShaper interfaces."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import comb, isfinite

from embryo4d.events.lineage import parse_cell_name


@dataclass(frozen=True)
class Division:
    mother: str
    daughters: tuple[str, str]
    anchor: int
    pre: int | None
    post: int | None
    endpoint_reason: str
    simultaneous: tuple[str, ...]
    nearby: tuple[str, ...]

    def status(self, start, end):
        if not start < self.anchor <= end:
            return "outside_stage"
        if self.simultaneous:
            return "batch"
        if self.endpoint_reason:
            return "endpoint_invalid"
        if self.pre < start or self.post > end:
            return "endpoint_invalid"
        if self.nearby:
            return "other_division"
        return "scored"


def window_bounds(frames, target):
    """Last four-cell frame before the first frame with at least the target count."""
    end = next(t for t in sorted(frames) if len(frames[t]) >= target)
    start = max(t for t in frames if t < end and len(frames[t]) == 4)
    return start, end


def _endpoint_qc(mother, daughters, pre, post, frames):
    if pre not in frames or post not in frames or pre >= post:
        return False
    return (mother in frames[pre] and not set(daughters) & frames[pre]
            and mother not in frames[post] and set(daughters) <= frames[post])


def find_divisions(frames, start, end):
    """Use the first observed daughter as the SegCell-only division-time proxy."""
    observations = defaultdict(set)
    for t, cells in frames.items():
        for cell in cells:
            observations[cell].add(t)
    branches = defaultdict(list)
    for name, times in observations.items():
        cell = parse_cell_name(name)
        if cell.inferred_mother:
            daughters = tuple(sorted((name, cell.inferred_sister)))
            branches[cell.inferred_mother, daughters].append(min(times))
    division_times = {key: min(times) for key, times in branches.items()}
    candidates = []
    for (mother, daughters), anchor in sorted(division_times.items(), key=lambda kv: (kv[1], kv[0])):
        if not start < anchor <= end:
            continue
        both = observations[daughters[0]] & observations[daughters[1]]
        post = min(both, default=None)
        pre = max(observations[mother], default=None)
        if pre is None:
            reason = "missing_mother"
        elif post is None:
            reason = "missing_daughters"
        elif pre >= anchor or not _endpoint_qc(mother, daughters, pre, post, frames):
            reason = "endpoint_qc"
        elif pre < anchor - 2 or post > anchor + 2:
            reason = "endpoint_delay"
        else:
            reason = ""
        same, nearby = [], []
        for (other, other_daughters), other_time in division_times.items():
            if (other, other_daughters) == (mother, daughters):
                continue
            identity = other if other != mother else "/".join(other_daughters)
            if other_time == anchor:
                same.append(identity)
            elif abs(other_time - anchor) <= 2:
                nearby.append(identity)
        candidates.append(Division(mother, daughters, anchor, pre, post, reason,
                                   tuple(sorted(same)), tuple(sorted(nearby))))
    return candidates


def candidate_pairs(event, frames):
    survivors = (frames[event.pre] & frames[event.post]) - {event.mother, *event.daughters}
    return list(combinations(sorted(survivors), 2))


def shift_status(event, frames, pre, post, start, end):
    if pre < start or post > end:
        return "outside_stage"
    if not (event.anchor - 2 <= pre < event.anchor <= post <= event.anchor + 2):
        return "outside_anchor"
    if not _endpoint_qc(event.mother, event.daughters, pre, post, frames):
        return "endpoint_qc"
    return "scored"


def stat_areas(table):
    """Read the sparse publication matrix, keyed by available frame and named pair."""
    cell_pairs = [tuple(sorted(pair)) for pair in zip(table.cell1, table.cell2, strict=True)]
    if len(set(cell_pairs)) != len(cell_pairs):
        raise ValueError("duplicate unordered pairs in DataSet G Stat")
    return {
        int(column): {pair: area for pair, area in zip(cell_pairs, table[column], strict=True)
                      if isfinite(area) and area > 0}
        for column in table.columns[2:]
    }


def sensitivity_counts(baseline, variant):
    """Partition each reference change into retained, reversed, lost or uncovered."""
    counts = {direction: dict(retained=0, reversed=0, disappeared=0, missing=0)
              for direction in (-1, 1)}
    for observed, altered in zip(baseline, variant, strict=True):
        if not observed:
            continue
        if altered is None:
            key = "missing"
        elif altered == observed:
            key = "retained"
        elif altered == -observed:
            key = "reversed"
        else:
            key = "disappeared"
        counts[observed][key] += 1
    return counts


def transition_confusion(reference, alternative, direction):
    true_positive = false_positive = false_negative = 0
    for a, b in zip(reference, alternative, strict=True):
        if a is None or b is None:
            continue
        true_positive += a == b == direction
        false_positive += a != direction and b == direction
        false_negative += a == direction and b != direction
    return true_positive, false_positive, false_negative


def balanced_accuracy(confusion):
    tp, fp, fn, tn = confusion
    return (tp / (tp + fn) + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None


def flicker_counts(cells, contacts, start, *, return_rows=False):
    """Count 0–1–0 and 1–0–1 runs of one or two consecutive middle frames."""
    counts = {}
    rows = []
    for length in (1, 2):
        counts[length] = totals = dict(eligible=0, onsets=0, on_then_off=0, off_then_on=0)
        for t in range(start, max(cells) - length):
            window = range(t, t + length + 2)
            if not all(f in cells and f in contacts for f in window):
                continue
            covered = set.intersection(*(set(cells[f]) for f in window))
            left = contacts[t]
            middle = [contacts[f] for f in range(t + 1, t + length + 1)]
            right = contacts[t + length + 1]
            union = set.union(*middle)
            intersection = set.intersection(*middle)

            def count(pairs):
                return sum(a in covered and b in covered for a, b in pairs)

            row = dict(eligible=comb(len(covered), 2), onsets=count(left ^ middle[0]),
                       on_then_off=count(intersection - left - right),
                       off_then_on=count((left & right) - union))
            rows.append(dict(frame=t, length=length, **row))
            for key, value in row.items():
                totals[key] += value
    return rows if return_rows else counts


def agreement_rows(rows):
    """One direction vote per embryo, retaining unchanged and mixed histories."""
    by_key = defaultdict(lambda: defaultdict(set))
    for context, a, b, embryo, change in rows:
        by_key[context, a, b][embryo].add(change)
    for (context, a, b), embryos in sorted(by_key.items()):
        votes = Counter()
        for changes in embryos.values():
            changed = changes - {0}
            votes[next(iter(changed)) if len(changed) == 1 else "mixed" if changed else 0] += 1
        yield dict(context=context, cell1=a, cell2=b, covered_embryos=len(embryos),
                   embryo_ids=";".join(sorted(embryos)), gain=votes[1], loss=votes[-1],
                   unchanged=votes[0], mixed=votes["mixed"],
                   same_direction=comb(votes[1], 2) + comb(votes[-1], 2),
                   any_change=comb(len(embryos), 2) - comb(votes[0], 2),
                   both_change=comb(len(embryos) - votes[0], 2))
