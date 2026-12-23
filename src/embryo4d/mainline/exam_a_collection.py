"""Collect only CShaper Sample04–20 geometry and lineage-clock evidence."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import pandas as pd

from embryo4d.io import cshaper
from embryo4d.mainline import exam_a_metrics as metrics
from embryo4d.mainline.contact_measurement import measure_grid
from embryo4d.mainline.contact_reliability import stat_areas
from embryo4d.mainline.contact_study import EMBRYOS, REFERENCE, RESOLUTIONS, SHIFTS

GAPS = (0.25, 0.5)
DT = 1.39


def save(output, name, rows, columns=None):
    with (output / name).open("xb") as dest:
        table = pd.DataFrame(rows, columns=columns)
        table.to_csv(dest, index=False, compression="gzip" if name.endswith(".gz") else None)


def _read_derived(repo):
    derived = repo / "data" / "derived"
    cells = pd.read_csv(derived / "cells.csv", usecols=["embryo", "cell", "birth_frame", "end_frame"])
    events = pd.read_csv(derived / "events.csv", usecols=[
        "embryo", "birth_frame", "mother", "daughter_1", "daughter_2",
    ])
    seg = pd.read_csv(derived / "seg_centroids.csv", usecols=["embryo", "frame", "cell", "n_voxels"])
    for table in (cells, events, seg):
        if set(table.embryo) != set(EMBRYOS):
            raise ValueError("expected exactly the CShaper Sample04–20 derived rows")
    if (cells.duplicated(["embryo", "cell"]).any() or events.duplicated(["embryo", "mother"]).any()
            or events.duplicated(["embryo", "daughter_1"]).any()
            or seg.duplicated(["embryo", "frame", "cell"]).any()):
        raise ValueError("duplicate lineage or segmentation rows")
    return cells, events, seg


def collect_embryo(embryo, roster, events, seg, source, names, evidence):
    if embryo not in EMBRYOS:
        raise ValueError("outside CShaper Sample04–20")
    started = perf_counter()
    first = int(roster.birth_frame.min())
    initial = roster.loc[roster.birth_frame.eq(first), "cell"]
    divisions = [metrics.Division(int(r.birth_frame), r.mother, (r.daughter_1, r.daughter_2))
                 for r in events.itertuples()]
    active, divisions, start, finish = metrics.event_schedule(
        initial, divisions, first, int(roster.end_frame.max())
    )
    windows = metrics.plan_windows(active, divisions, start, finish, DT)
    nominal = {t for w in windows for t in (w.pre, w.post)}
    shifted = {t for w in windows for dp, dq in SHIFTS
               if metrics.window_shift_status(w, w.pre+dp, w.post+dq, start, finish, divisions) == "scored"
               for t in (w.pre+dp, w.post+dq)}
    needed_geometry = nominal | shifted
    needed_volume = set(range(start, finish + 1))

    files = cshaper.list_segcell_files(source, embryo)
    expected = {int(t): set(g.cell) for t, g in seg[seg.n_voxels > 0].groupby("frame")}
    initial_raw = cshaper.read_segcell_labels(files[start])
    shells = metrics.initial_shells(initial_raw, RESOLUTIONS)

    o_frames, o_edges, o_shapes = [], [], []
    for frame in sorted(needed_geometry | needed_volume):
        if frame not in files:
            if frame in expected:
                raise FileNotFoundError(f"{embryo} frame {frame} missing from SegCell")
            continue
        raw = initial_raw if frame == start else cshaper.read_segcell_labels(files[frame])
        for spacing in RESOLUTIONS:
            stride = round(spacing / 0.25)
            grid = raw[::stride, ::stride, ::stride]
            geom = metrics.cell_geometry(grid, names, spacing, shells[spacing], shapes=frame in needed_geometry)
            if spacing == 0.25 and geom.keys() != expected.get(frame, set()):
                raise ValueError(f"{embryo}:{frame}: SegCell names disagree with derived segmentation table")
            o_shapes.extend(dict(frame=frame, spacing_um=spacing, cell=cell, **data)
                            for cell, data in geom.items())
            if frame not in needed_geometry or (frame not in nominal and spacing != 0.25):
                continue
            gaps = GAPS if frame in nominal else (REFERENCE[1],)
            covered, areas = measure_grid(raw, 0.25, names, resolution_um=spacing, gaps_um=gaps)
            if covered != geom.keys():
                raise ValueError(f"{embryo}:{frame}: contact and geometry cell coverage differ")
            for gap, interfaces in areas.items():
                o_frames.append(dict(frame=frame, spacing_um=spacing, gap_um=gap,
                                     cells=";".join(sorted(covered))))
                o_edges.extend(dict(frame=frame, spacing_um=spacing, gap_um=gap,
                                    cell1=a, cell2=b, largest_um2=largest, total_um2=total)
                               for (a, b), (largest, total) in interfaces.items())

    stat_table = cshaper.read_stat_csv(source / embryo / f"{embryo}_Stat.csv")
    columns = [str(t) for t in sorted(nominal) if str(t) in stat_table]
    stat = stat_areas(stat_table[["cell1", "cell2", *columns]])
    o_stat = [dict(frame=t, cell1=a, cell2=b, area_um2=area)
              for t, areas in stat.items() for (a, b), area in areas.items()]

    target = evidence / embryo
    target.mkdir()
    save(target, "windows.csv", [vars(w) | {
        "pre_cells": len(active[w.pre]), "post_cells": len(active[w.post]),
        "minutes": (w.post-w.pre)*DT, "n_divisions": sum(w.pre < d.frame <= w.post for d in divisions),
    } for w in windows])
    save(target, "lineage.csv", [dict(frame=t, cells=";".join(sorted(s))) for t, s in active.items()])
    save(target, "divisions.csv", [dict(frame=d.frame, mother=d.mother,
         daughter1=d.daughters[0], daughter2=d.daughters[1]) for d in divisions if d.frame > start])
    save(target, "contact_frames.csv", o_frames)
    save(target, "contact_edges.csv.gz", o_edges)
    save(target, "geometry.csv.gz", o_shapes)
    save(target, "stat_frames.csv", [dict(frame=t) for t in stat], columns=["frame"])
    save(target, "stat_edges.csv.gz", o_stat, columns=["frame", "cell1", "cell2", "area_um2"])
    seconds = perf_counter() - started
    print(f"{embryo}: stage {start}–{finish}, {len(windows)} windows, "
          f"{len(needed_geometry | needed_volume)} frames, {seconds:.2f}s", flush=True)
    return dict(embryo=embryo, start=start, finish=finish, target_cells=len(active[finish]),
                dt_min=DT, raw_frames=len(needed_geometry | needed_volume),
                geometry_frames=len(needed_geometry), n_windows=len(windows),
                shell_voxels_native=int((shells[0.25] > 0).sum()),
                shell_voxels_coarse=int((shells[0.5] > 0).sum()), seconds=seconds)


def collect(repo, source, output, *, workers):
    cells, events, seg = _read_derived(repo)
    names = cshaper.read_name_dictionary(source / "name_dictionary.csv")
    evidence = output / "evidence"
    evidence.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(collect_embryo, embryo, cells[cells.embryo == embryo],
                           events[events.embryo == embryo], seg[seg.embryo == embryo],
                           source, names, evidence) for embryo in EMBRYOS]
        rows = [job.result() for job in jobs]
    save(output, "stage_bounds.csv", rows)
