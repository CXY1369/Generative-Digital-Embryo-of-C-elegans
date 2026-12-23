import pandas as pd
import pytest

from embryo4d.mainline import scale


def test_stage_uses_first_crossing_and_intervals_between_confirmed_batches():
    rows = []
    for frame, names in enumerate((
        ("AB", "P1"), ("ABa", "ABp", "P1"), ("ABa", "ABp", "EMS", "P2"),
        ("ABa", "ABp", "EMS", "C", "P3"), ("ABp", "EMS", "C", "P3"),
    )):
        for i, name in enumerate(names):
            rows.append(dict(frame=frame, cell=name, t_min=2 * frame, ap=i, lr=2*i, dv=-i))
    embryo = pd.DataFrame(rows)
    bands = {4: (2, 6), 50: (6, 75)}
    near_four, missing = scale.stage_measurements(embryo, bands)
    assert (near_four["frame"], near_four["n_cells"], near_four["stage_t_min"]) == (2, 4, 4)
    assert [near_four[f"span_{axis}"] for axis in ("ap", "lr", "dv")] == [3, 6, 3]
    assert near_four["division_interval_min"] == 2
    assert near_four["n_intervals"] == 2
    assert missing["frame"] is None


def test_division_intervals_do_not_bridge_missing_acquisition_frames():
    sample = pd.DataFrame([
        (0, 0., "AB"), (0, 0., "P1"),
        (1, 2., "ABa"), (1, 2., "ABp"), (1, 2., "P1"),
        (3, 6., "ABa"), (3, 6., "ABp"), (3, 6., "P1"),
        (4, 8., "ABa"), (4, 8., "ABp"), (4, 8., "EMS"), (4, 8., "P2"),
    ], columns=["frame", "t_min", "cell"])
    result = scale.division_intervals(sample)
    assert result.empty


def test_leave_one_embryo_out_on_either_side_leaves_original_values_unchanged():
    tidy = pd.DataFrame([
        dict(source="CS", embryo="a", unit="um", stage=50, span_ap=8),
        dict(source="CS", embryo="b", unit="um", stage=50, span_ap=12),
        dict(source="ZD", embryo="c", unit="um", stage=50, span_ap=4),
        dict(source="ZD", embryo="d", unit="um", stage=50, span_ap=6),
        dict(source="SD1", embryo="e", unit="normalized_um", stage=50, span_ap=10),
    ])
    summary, folds = scale.leave_one_out(tidy, metrics=["span_ap"])
    assert list(summary.source) == ["ZD"]
    assert list(folds.factor) == pytest.approx([2.4, 1.6, 10/6, 2.5])
    assert summary.full_factor.iloc[0] == 2
    assert summary.loo_min.iloc[0] == 1.6
    assert summary.loo_max.iloc[0] == 2.5
    assert list(tidy.span_ap) == [8, 12, 4, 6, 10]


def test_offsets_use_exact_keys_and_keep_unmatched_denominators():
    nuclei = pd.DataFrame([
        ("Sample05", 1, "P2", 0, 0, 0), ("Sample05", 1, "Ea", 3, 2, 1),
        ("Sample05", 1, "Ep", 3, 2, 1), ("Sample05", 2, "Ea", 3, 2, 1),
        ("Sample05", 2, "Eal", 3, 2, 1),
    ], columns=["embryo", "frame", "cell", "ap", "lr", "dv"])
    seg = pd.DataFrame([
        ("Sample05", 1, "P2", 3, 4, 0), ("Sample05", 1, "Ea", 3, 2, 1),
        ("Sample05", 2, "Eal", 3, 2, 1),
    ], columns=nuclei.columns)
    offsets, totals = scale.centroid_offsets(nuclei, seg)
    assert list(offsets.lineage) == ["P", "E", "E", "E", "E"]
    assert list(offsets.frames_since_first_seen) == [0, 0, 0, 1, 0]
    assert offsets.offset_um.dropna().tolist() == [5, 0, 0]
    by_group = totals.set_index("group")
    assert by_group.loc["Ea", "n_nuclei"] == 2
    assert by_group.loc["Ea", "n_matched"] == 1
    assert by_group.loc["Ep", "n_matched"] == 0
    assert by_group.loc["E", "n_matched"] == 2


def test_harmonized_loader_rejects_rows_outside_allowlist(tmp_path):
    (tmp_path / "traj_DUc.csv").write_text(
        "source,embryo,cell,frame,t_min,ap,lr,dv,unit\nDUc,EMB07,AB,1,0,1,2,3,um\n"
    )
    with pytest.raises(ValueError, match="outside the open cohort"):
        scale.read_open_source(tmp_path, "DUc")
    with pytest.raises(ValueError, match="scope"):
        scale.read_open_source(tmp_path, "CMm")


def test_open_export_decodes_the_repository_hex_format(tmp_path):
    (tmp_path / "traj_SD1.csv").write_text(
        "source,embryo,cell,frame,t_min,ap,lr,dv,unit\n"
        "SD1,Sample04,ABa,1,nan,-0x1.0p+1,0x1.0p-1,0x0.0p+0,normalized_um\n"
    )
    row = scale.read_open_source(tmp_path, "SD1").iloc[0]
    assert list(row[["ap", "lr", "dv"]]) == [-2., .5, 0.]
    assert pd.isna(row.t_min)
