"""Read the whitelisted SegCell data and export independently recomputable evidence."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.io import cshaper
from embryo4d.mainline.contact_measurement import measure_grid
from embryo4d.mainline import contact_reliability as rel

EMBRYOS = tuple(f"Sample{i:02d}" for i in range(4, 21))
THRESHOLDS = (1.0, 2.0, 4.0)
GAPS = (0.0, 0.25, 0.5)
RESOLUTIONS = (0.25, 0.5)
REFERENCE = (2.0, 0.5, 0.25)
SHIFTS = tuple(offset for offset in product((-1, 0, 1), repeat=2) if offset != (0, 0))


def area_tag(gap, spacing):
    return f"g{round(100 * gap):02d}_r{round(100 * spacing):02d}"


def shift_tag(pre, post):
    return f"shift_{pre:+d}_{post:+d}"


def pair_area(measured, frame, spacing, gap, pair):
    covered, areas = measured[frame][spacing]
    if not set(pair) <= covered:
        return None, None
    return areas[gap].get(pair, (0, 0))


def path_counts(pre_area, post_area, stat_pre_area, stat_post_area, covered, threshold):
    pre = pre_area[covered] >= threshold
    post = post_area[covered] >= threshold
    stat_pre = stat_pre_area[covered] >= threshold
    stat_post = stat_post_area[covered] >= threshold
    first = post.astype(np.int8) - pre
    second = stat_post.astype(np.int8) - stat_pre
    values = dict(covered=int(covered.sum()), endpoint_agreement=int(
        (pre == stat_pre).sum() + (post == stat_post).sum()
    ), transition_agreement=int((first == second).sum()))
    for direction, label in ((1, "gain"), (-1, "loss")):
        tp, fp, fn = rel.transition_confusion(first.tolist(), second.tolist(), direction)
        values.update({f"{label}_tp": tp, f"{label}_fp": fp, f"{label}_fn": fn})
    for source, start, reference, alternative in (
        ("ref", pre, first != 0, second != 0), ("stat", stat_pre, second != 0, first != 0)
    ):
        for initial in (0, 1):
            strata = start == initial
            pos, call = reference[strata], alternative[strata]
            metrics = dict(tp=int((pos & call).sum()), fp=int((~pos & call).sum()),
                           fn=int((pos & ~call).sum()), tn=int((~pos & ~call).sum()))
            prefix = f"{source}{initial}"
            for key, count in metrics.items():
                values[f"{prefix}_{key}"] = count
            values[f"ba_{prefix}_stat"] = rel.balanced_accuracy(tuple(metrics.values()))
            values[f"ba_{prefix}_baseline"] = rel.balanced_accuracy(
                (0, 0, int(pos.sum()), int((~pos).sum()))
            )
    return values


def _observe_frames(g_dir, embryo, cells, start, end, needed, names):
    paths = cshaper.list_segcell_files(g_dir, embryo)
    measurements = {}
    for t in range(start, end + 1):
        if t not in paths:
            if t in cells:
                raise FileNotFoundError(f"{embryo} frame {t} is in the derived table but missing on disk")
            continue
        raw = cshaper.read_segcell_labels(paths[t])
        gaps = GAPS if t in needed else (REFERENCE[1],)
        native = measure_grid(raw, 0.25, names, resolution_um=0.25, gaps_um=gaps)
        if native[0] != cells.get(t, set()):
            raise ValueError(f"{embryo} frame {t}: raw versus derived SegCell names differ: "
                             f"{sorted(native[0] ^ cells.get(t, set()))}")
        measurements[t] = {0.25: native}
        if t in needed:
            measurements[t][0.5] = measure_grid(raw, 0.25, names, resolution_um=0.5, gaps_um=GAPS)
    return measurements


def _export_candidates(event, embryo, cells, measured, stat, shifts, early):
    for pair in rel.candidate_pairs(event, cells):
        row = dict(embryo=embryo, mother=event.mother, daughter1=event.daughters[0],
                   daughter2=event.daughters[1], anchor=event.anchor, frame_pre=event.pre,
                   frame_post=event.post, cell1=pair[0], cell2=pair[1], eligible_50=early)
        for when, frame in (("pre", event.pre), ("post", event.post)):
            for spacing, gap in product(RESOLUTIONS, GAPS):
                tag = area_tag(gap, spacing)
                largest, total = pair_area(measured, frame, spacing, gap, pair)
                row[f"{when}_{tag}"] = largest
                row[f"{when}_total_{tag}"] = total
            row[f"{when}_stat"] = stat[frame].get(pair, 0) if frame in stat else None
            for (dp, dq), status in shifts.items():
                tag = shift_tag(dp, dq)
                t = event.pre + dp if when == "pre" else event.post + dq
                row[f"{when}_{tag}"] = (
                    pair_area(measured, t, 0.25, 0.5, pair)[0] if status == "scored" else None
                )
        yield row


def run_embryo(embryo, cells, g_dir, names, out):
    if embryo not in EMBRYOS:
        raise ValueError("only CShaper Sample04–20 are supported")
    started = perf_counter()
    start, end50 = rel.window_bounds(cells, 50)
    start100, end100 = rel.window_bounds(cells, 100)
    if start != start100:
        raise ValueError(f"{embryo}: the two windows do not share their four-cell start")
    events = rel.find_divisions(cells, start, end100)
    needed = {t for event in events if event.status(start, end100) == "scored"
              for t in (event.pre, event.post)}
    measured = _observe_frames(g_dir, embryo, cells, start, end100, needed, names)
    stat_table = cshaper.read_stat_csv(g_dir / embryo / f"{embryo}_Stat.csv")
    stat = rel.stat_areas(stat_table[["cell1", "cell2", *(str(t) for t in sorted(needed)
                                                        if str(t) in stat_table)]])
    event_rows, candidate_rows, shift_rows, flash_rows = [], [], [], []
    for event in events:
        status50, status100 = event.status(start, end50), event.status(start, end100)
        endpoint50 = event.endpoint_reason
        endpoint100 = event.endpoint_reason
        if event.pre is not None and event.post is not None:
            if not endpoint50 and (event.pre < start or event.post > end50):
                endpoint50 = "outside_stage"
            if not endpoint100 and (event.pre < start or event.post > end100):
                endpoint100 = "outside_stage"
        event_rows.append(dict(
            embryo=embryo, mother=event.mother, daughter1=event.daughters[0],
            daughter2=event.daughters[1], anchor=event.anchor, frame_pre=event.pre, frame_post=event.post,
            endpoint_reason=event.endpoint_reason, endpoint_reason_50=endpoint50,
            endpoint_reason_100=endpoint100, batch_with=";".join(event.simultaneous),
            nearby_divisions=";".join(event.nearby), status_50=status50, status_100=status100,
        ))
        if status100 != "scored":
            continue
        shifts = {}
        for dp, dq in SHIFTS:
            pre, post = event.pre + dp, event.post + dq
            status = rel.shift_status(event, cells, pre, post, start, end100)
            shifts[dp, dq] = status
            shift_rows.append(dict(
                embryo=embryo, mother=event.mother, daughter1=event.daughters[0],
                daughter2=event.daughters[1], anchor=event.anchor, variant=shift_tag(dp, dq),
                delta_pre=dp, delta_post=dq, frame_pre=pre, frame_post=post, status_100=status,
                status_50=(rel.shift_status(event, cells, pre, post, start, end50)
                           if status50 == "scored" else "event_not_scored"),
            ))
        candidate_rows.extend(_export_candidates(
            event, embryo, cells, measured, stat, shifts, status50 == "scored"
        ))

    for threshold in THRESHOLDS:
        contacts = {t: {pair for pair, (largest, _) in ms[0.25][1][0.5].items() if largest >= threshold}
                    for t, ms in measured.items()}
        for row in rel.flicker_counts(cells, contacts, start, return_rows=True):
            flash_rows.append(dict(embryo=embryo, threshold=threshold,
                                   eligible_50=row["frame"] + row["length"] + 1 <= end50, **row))

    def save(name, rows):
        pd.DataFrame(rows).to_csv(out / f"{embryo}_{name}.csv.gz", index=False)

    save("events", event_rows)
    save("candidates", candidate_rows)
    save("shifts", shift_rows)
    save("flicker", flash_rows)
    save("frames", [dict(embryo=embryo, frame=t, count=len(ms[0.25][0]),
                         cells=";".join(sorted(ms[0.25][0]))) for t, ms in measured.items()])
    save("frame_contacts", [
        dict(embryo=embryo, frame=t, cell1=a, cell2=b, largest_um2=largest, total_um2=total)
        for t, ms in measured.items() for (a, b), (largest, total) in ms[0.25][1][0.5].items()
    ])
    elapsed = perf_counter() - started
    print(f"{embryo}: {len(measured)} frames, {len(events)} events, "
          f"{len(candidate_rows)} candidate pairs, {elapsed:.2f}s", flush=True)
    return dict(embryo=embryo, start=start, end50=end50, end100=end100, cells50=len(cells[end50]),
                cells100=len(cells[end100]), frames_measured=len(measured),
                variant_frames=len(needed), seconds=elapsed)


def collect(repo, g_dir, output, *, workers):
    if (not g_dir.is_dir() or set(EMBRYOS) - {p.name for p in g_dir.glob("Sample*") if p.is_dir()}):
        raise ValueError("DataSet G is missing one or more of Sample04–20")
    derived = pd.read_csv(repo / "data/derived/seg_centroids.csv",
                          usecols=["embryo", "frame", "cell", "n_voxels"])
    if set(derived.embryo) != set(EMBRYOS) or derived.duplicated(["embryo", "frame", "cell"]).any():
        raise ValueError("expected unique SegCell rows for exactly Sample04–20")
    derived = derived[derived.n_voxels > 0]
    names = cshaper.read_name_dictionary(g_dir / "name_dictionary.csv")
    evidence = output / "evidence"
    evidence.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_embryo, embryo, {
            int(t): set(group.cell) for t, group in frame.groupby("frame")
        }, g_dir, names, evidence) for embryo, frame in derived.groupby("embryo")]
        metadata = [future.result() for future in futures]
    pd.DataFrame(metadata).to_csv(output / "window_bounds.csv", index=False)
