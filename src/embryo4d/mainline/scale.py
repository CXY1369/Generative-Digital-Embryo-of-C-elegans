"""Describe scale, clock and nuclear-centroid offsets without applying a transform."""

from itertools import pairwise

import numpy as np
import pandas as pd

from embryo4d.audit.dataset_diff import WHITELIST
from embryo4d.events.lineage import parse_cell_name

SOURCES = ("CS", "SD1", "DUc", "DUu", "ZD")
CS = tuple(f"Sample{i:02d}" for i in range(4, 21))
XYZ = ["ap", "lr", "dv"]
KEYS = ["embryo", "frame", "cell"]
BANDS = {50: (25, 75), 100: (75, 150), 200: (150, 250)}
CONVERTIBLE = ("span_ap", "span_lr", "span_dv", "stage_t_min", "division_interval_min")


def read_open_source(directory, source):
    if source not in SOURCES:
        raise ValueError(f"source outside mainline scope: {source}")
    data = pd.read_csv(directory / f"traj_{source}.csv",
                       converters=dict.fromkeys(["t_min", *XYZ], float.fromhex))
    if set(data.source) != {source} or set(data.embryo) - set(WHITELIST[source]):
        raise ValueError(f"{source}: records outside the open cohort")
    expected_unit = "normalized_um" if source == "SD1" else "um"
    if set(data.unit) != {expected_unit} or data.duplicated(KEYS).any():
        raise ValueError(f"{source}: unexpected units or duplicate trajectory keys")
    return data


def division_intervals(embryo):
    """Return intervals between confirmed division batches at adjacent, observed times."""
    frames = embryo.groupby("frame", sort=True).agg(names=("cell", set), t=("t_min", "first"))
    last_batch = None
    intervals = []
    for before, after in pairwise(frames.itertuples()):
        if after.Index != before.Index + 1 or not np.isfinite([before.t, after.t]).all():
            last_batch = None
            continue
        lost = before.names - after.names
        born = after.names - before.names
        if not lost or not born:
            continue
        complete = False
        for daughter in born:
            try:
                info = parse_cell_name(daughter)
            except ValueError:
                continue
            if info.inferred_mother in lost and info.inferred_sister in born:
                complete = True
                break
        if not complete:
            continue
        batch = (0.5 * (before.t + after.t), len(after.names))
        if last_batch is not None:
            intervals.append((last_batch[1], batch[1], batch[0] - last_batch[0]))
        last_batch = batch
    return pd.DataFrame(intervals, columns=["previous_count", "next_count", "minutes"])


def stage_measurements(embryo, bands=BANDS):
    sizes = embryo.groupby("frame").cell.size()
    intervals = division_intervals(embryo)
    result = []
    for stage, (low, high) in bands.items():
        eligible = sizes[sizes >= stage]
        row = dict(stage=stage, frame=None, n_cells=None, n_intervals=0)
        if not eligible.empty:
            frame = int(eligible.index[0])
            sample = embryo.loc[embryo.frame.eq(frame)]
            spans = sample[XYZ].max() - sample[XYZ].min()
            minutes = intervals.loc[(intervals.previous_count >= low)
                                    & (intervals.next_count < high), "minutes"]
            row.update(frame=frame, n_cells=len(sample), stage_t_min=sample.t_min.iloc[0],
                       division_interval_min=minutes.median() if len(minutes) else np.nan,
                       n_intervals=len(minutes), **{f"span_{key}": value for key, value in spans.items()})
        result.append(row)
    return result


def leave_one_out(stages, metrics=CONVERTIBLE):
    """Ratios of source medians relative to CS, dropping one embryo on either side."""
    summary, folds = [], []
    for stage, group in stages.loc[stages.unit.eq("um")].groupby("stage"):
        sources = {key: rows.set_index("embryo") for key, rows in group.groupby("source")}
        for source, values in sources.items():
            if source == "CS":
                continue
            for metric in metrics:
                ref, donor = (rows[metric].dropna() for rows in (sources["CS"], values))
                prefix = dict(source=source, stage=stage, metric=metric)
                params = []
                if len(ref) and len(donor) and min(ref.median(), donor.median()) > 0:
                    full = ref.median() / donor.median()
                    for group_name, base, other in (("CS", ref, donor), (source, donor, ref)):
                        if len(base) < 2:
                            continue
                        for omitted in base.index:
                            reduced = base.drop(omitted).median()
                            factor = (reduced / other.median() if group_name == "CS"
                                      else other.median() / reduced) if reduced > 0 else np.nan
                            params.append(factor)
                            folds.append(dict(**prefix, omitted_source=group_name,
                                              omitted_embryo=omitted, factor=factor))
                else:
                    full = np.nan
                valid = [value for value in params if np.isfinite(value)]
                summary.append(dict(**prefix, full_factor=full, n_cs=len(ref), n_source=len(donor),
                                    n_loo=len(valid), loo_min=min(valid, default=np.nan),
                                    loo_max=max(valid, default=np.nan)))
    return pd.DataFrame(summary), pd.DataFrame(folds)


def centroid_offsets(nuclei, centroids):
    offsets = nuclei.merge(centroids, on=KEYS, how="left", suffixes=("_nuc", "_seg"),
                            validate="one_to_one")
    delta = (offsets[[f"{axis}_nuc" for axis in XYZ]].to_numpy()
             - offsets[[f"{axis}_seg" for axis in XYZ]].to_numpy())
    offsets[["delta_ap_um", "delta_lr_um", "delta_dv_um"]] = delta
    offsets["offset_um"] = np.linalg.norm(delta, axis=1)
    offsets["n_nuclei_frame"] = offsets.groupby(["embryo", "frame"]).cell.transform("size")
    offsets["stage"] = pd.cut(offsets.n_nuclei_frame, [0, 3, 11, 23, 49, 74, 149, 249, 349, np.inf],
                              labels=["1–3", "4–11", "12–23", "24–49", "50–74", "75–149", "150–249",
                                      "250–349", "350+"])
    offsets["lineage"] = offsets.cell.map({
        name: ("P" if name in {"P0", "P1", "P2", "P3", "P4", "Z2", "Z3"}
               else parse_cell_name(name).founder or "early")
        for name in offsets.cell.unique()
    })
    offsets["frames_since_first_seen"] = (
        offsets.frame - offsets.groupby(["embryo", "cell"]).frame.transform("min")
    )
    extra = offsets.loc[offsets.cell.isin(["Ea", "Ep"])].assign(lineage=lambda d: d.cell)
    subsets = pd.concat([offsets, extra], ignore_index=True)
    grouped = subsets.groupby(["stage", "lineage"], observed=True).offset_um
    summary = grouped.agg(n_nuclei="size", n_matched="count", minimum="min", median="median", maximum="max")
    summary[["p10", "p90"]] = grouped.quantile([.10, .90]).unstack()
    summary = summary.reset_index().rename(columns={"lineage": "group"})
    counts = subsets.loc[subsets.offset_um.notna()].groupby(["stage", "lineage"], observed=True).embryo.nunique()
    summary["n_embryos_matched"] = [
        counts.get((row.stage, row.group), 0) for row in summary.itertuples(index=False)
    ]
    return offsets, summary


def run(derived, output):
    measurements = []
    for source in SOURCES:
        data = read_open_source(derived / "harmonized", source)
        for embryo, group in data.groupby("embryo"):
            measurements.extend(dict(source=source, embryo=embryo, unit=group.unit.iloc[0], **row)
                                for row in stage_measurements(group))
    stages = pd.DataFrame(measurements)
    long = stages.melt(id_vars=["source", "stage", "unit"], value_vars=CONVERTIBLE)
    summary = long.groupby(["source", "stage", "unit", "variable"]).value.agg(
        n="count", total_embryos="size", minimum="min", median="median", maximum="max"
    ).reset_index()
    leave_ranges, leave_folds = leave_one_out(stages)
    nuclei, centroids = (pd.read_csv(derived / f"{name}.csv", usecols=[*KEYS, *XYZ])
                         for name in ("trajectories", "seg_centroids"))
    if any(set(data.embryo) - set(CS) for data in (nuclei, centroids)):
        raise ValueError("offset inputs contain records outside CShaper Sample04–20")
    offsets, offset_summary = centroid_offsets(nuclei, centroids)
    ea_ep = offsets.loc[offsets.cell.isin(["Ea", "Ep"])]
    by_age = ea_ep.groupby(["cell", "frames_since_first_seen"]).offset_um.agg(
        n_nuclei="size", n_matched="count", minimum="min", median="median", maximum="max"
    ).reset_index()
    for stem, table in {
        "per_embryo_stage": stages, "by_source_stage": summary, "loo_ranges": leave_ranges,
        "loo_folds": leave_folds, "centroid_offsets": offsets, "offsets_by_stage_lineage": offset_summary,
        "ea_ep_by_age": by_age,
    }.items():
        table.to_csv(output / f"{stem}.csv", index=False)
