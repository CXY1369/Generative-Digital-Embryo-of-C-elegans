from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from embryo4d.mainline import contact_measurement as measurement
from embryo4d.mainline import contact_reliability as reliability


def test_named_contact_keeps_largest_connected_patch_and_total():
    grid = np.zeros((7, 4, 4), dtype=np.int32)
    grid[0:2, 0:2, 0] = 9
    grid[0:2, 0:2, 1] = 2
    grid[5, 0, 0:2] = [9, 2]
    result = measurement.measure_contacts(grid, 0.5, {2: "A", 9: "B"}, threshold_um2=1.1)
    area = result.contacts["A", "B"]
    assert result.cells == {"A", "B"}
    assert (area.largest_um2, area.total_um2, area.present) == (1, 1.25, False)


def test_perpendicular_faces_join_across_a_full_edge():
    grid = np.array([[[1], [2]], [[2], [2]]])
    result = measurement.measure_contacts(grid, 0.5, {1: "A", 2: "B"}, threshold_um2=0.5)
    assert result.contacts["A", "B"].largest_um2 == 0.5
    assert result.contacts["A", "B"].present


def test_corner_touch_does_not_join_patches():
    grid = np.zeros((4, 4, 2), dtype=int)
    grid[1, 1] = grid[2, 2] = [1, 2]
    result = measurement.measure_contacts(grid, 0.5, {1: "A", 2: "B"}, threshold_um2=0.5)
    assert result.contacts["A", "B"].largest_um2 == 0.25


@pytest.mark.parametrize("gap, expected", [(0, 0), (0.25, 0.125), (0.5, 0.25)])
def test_physical_gap_and_non_bridging_exterior(gap, expected):
    grid = np.zeros((6, 5, 1), dtype=int)
    grid[0:2, 1:3, 0] = [1, 0]
    grid[0:2, 3, 0] = 2
    grid[4:6, 1, 0] = 1
    grid[4:6, 4, 0] = 2
    result = measurement.measure_contacts(grid, 0.25, {1: "A", 2: "B"}, gap_um=gap)
    area = result.contacts.get(("A", "B"))
    assert (area.total_um2 if area else 0) == expected


def test_third_label_blocks_even_if_not_named():
    grid = np.zeros((3, 3, 3), dtype=int)
    grid[1, 0, 1], grid[1, 2, 1], grid[0, 1, 1] = 1, 2, 3
    result = measurement.measure_contacts(grid, 0.25, {1: "A", 2: "B"}, gap_um=0.5)
    assert result.cells == {"A", "B"}
    assert not result.contacts


def test_conflicting_rays_through_same_background_are_excluded():
    grid = np.zeros((5, 5, 1), dtype=int)
    grid[2, 0, 0], grid[2, 3, 0] = 1, 2
    grid[0, 2, 0], grid[3, 2, 0] = 3, 4
    result = measurement.measure_contacts(grid, 0.25, dict(enumerate("ABCD", 1)), gap_um=0.5)
    assert ("A", "B") not in result.contacts
    assert ("C", "D") not in result.contacts


def test_downsample_preserves_fixed_origin_spacing_and_reports_missing_label():
    grid = np.zeros((4, 4, 4), dtype=int)
    grid[:2] = 1
    grid[2:] = 2
    grid[1, 1, 1] = 3
    result = measurement.measure_contacts(
        grid, 0.25, {1: "A", 2: "B", 3: "C"}, resolution_um=0.5, threshold_um2=1
    )
    assert result.cells == {"A", "B"}
    assert result.contacts["A", "B"].largest_um2 == 1


@pytest.mark.parametrize("kwargs", [
    {"threshold_um2": 0}, {"gap_um": -1}, {"resolution_um": 0.3}, {"resolution_um": 0.125},
])
def test_invalid_physical_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        measurement.measure_contacts(np.zeros((3, 3, 3), dtype=int), 0.25, {}, **kwargs)


def test_windows_and_lineage_endpoint_selection_and_pair_denominators():
    frames = {t: {"ABa", "EMS", "P2", "ABp"} for t in range(1, 8)}
    for t in (5, 6, 7):
        frames[t] -= {"ABa"}
        frames[t] |= {"ABal", "ABar"}
    frames[5].remove("ABar")
    frames[5].remove("P2")
    start, end = reliability.window_bounds(frames, 5)
    assert (start, end) == (4, 6)
    event, = reliability.find_divisions(frames, start, end)
    assert (event.mother, event.anchor, event.pre, event.post, event.status(start, end)) == (
        "ABa", 5, 4, 6, "scored",
    )
    assert reliability.candidate_pairs(event, frames) == list(combinations(["ABp", "EMS", "P2"], 2))
    assert reliability.shift_status(event, frames, 4, 5, start, 7) == "endpoint_qc"
    assert reliability.shift_status(event, frames, 4, 7, start, 7) == "scored"
    assert reliability.shift_status(event, frames, 4, 7, start, 6) == "outside_stage"


def test_simultaneous_batch_and_nearby_division_are_separate():
    frames = {
        t: ({"ABa"} if t < 5 else {"ABal", "ABar"})
        | ({"ABp"} if t < 5 else {"ABpl", "ABpr"})
        | ({"EMS"} if t < 7 else {"MS", "E"})
        | {"P2", "P3"}
        for t in range(1, 11)
    }
    events = {event.mother: event for event in reliability.find_divisions(frames, 4, 9)}
    assert events["ABa"].status(4, 9) == events["ABp"].status(4, 9) == "batch"
    assert events["EMS"].status(4, 9) == "other_division"


@pytest.mark.parametrize("sister_frame, expected", [
    (None, "missing_daughters"), (8, "endpoint_delay"), (5, "endpoint_qc"),
])
def test_endpoint_failures(sister_frame, expected):
    frames = {t: {"P2", "ABp"} | ({"ABa"} if t < 5 else {"ABal"}) for t in range(1, 11)}
    for t in frames:
        if sister_frame == 5 and t == 5:
            frames[t].add("ABa")
        if sister_frame is not None and t >= sister_frame:
            frames[t].add("ABar")
    event, = reliability.find_divisions(frames, 3, 9)
    assert event.endpoint_reason == expected
    assert event.status(3, 9) == "endpoint_invalid"


def test_sparse_stat_blanks_and_absent_pairs_only_when_frame_exists():
    frames = reliability.stat_areas(pd.DataFrame({
        "cell1": ["B", "C"], "cell2": ["A", "B"], "1": [3, np.nan], "2": [np.nan, 5],
    }))
    assert frames == {1: {("A", "B"): 3}, 2: {("B", "C"): 5}}


def test_sensitivity_denominators_and_direction_f1():
    old = [1, 1, 1, 1, -1, -1, 0]
    variant = [1, -1, 0, None, -1, 0, 1]
    by_direction = reliability.sensitivity_counts(old, variant)
    assert by_direction[1] == dict(retained=1, reversed=1, disappeared=1, missing=1)
    assert by_direction[-1] == dict(retained=1, reversed=0, disappeared=1, missing=0)
    assert reliability.transition_confusion(old, variant, 1) == (1, 1, 2)
    assert reliability.transition_confusion(old, variant, -1) == (1, 1, 1)


def test_flicker_requires_all_frames_observed_and_both_run_lengths_distinguished():
    ab, ac, ad = ("A", "B"), ("A", "C"), ("A", "D")
    cells = {t: {"A", "B", "C", "D"} for t in range(1, 5)}
    cells[2].remove("C")
    contacts = {1: {ad}, 2: {ab, ac}, 3: {ab}, 4: {ad}}
    result = reliability.flicker_counts(cells, contacts, 1)
    assert result[1] == dict(eligible=6, onsets=2, on_then_off=0, off_then_on=0)
    assert result[2] == dict(eligible=3, onsets=2, on_then_off=1, off_then_on=1)


def test_cross_embryo_duplicates_cannot_vote_more_than_once():
    rows = [("ABa", "A", "B", sample, change) for sample, change in
            [("E1", 1), ("E1", 1), ("E2", 0), ("E3", -1), ("E4", 1)]]
    row, = reliability.agreement_rows(rows)
    assert (row["covered_embryos"], row["gain"], row["loss"], row["unchanged"]) == (4, 2, 1, 1)
    assert (row["same_direction"], row["any_change"]) == (1, 6)


def test_balanced_accuracy_by_initial_state_and_missing_class():
    assert reliability.balanced_accuracy((6, 2, 3, 9)) == pytest.approx((6 / 9 + 9 / 11) / 2)
    assert reliability.balanced_accuracy((0, 0, 0, 10)) is None


def test_candidate_export_distinguishes_absence_from_sampling_dropout():
    from embryo4d.mainline import contact_study as study

    pair = ("A", "B")
    data = {
        4: {0.25: ({"A", "B"}, {0.5: {pair: (2, 3)}}),
            0.5: ({"A"}, {0.5: {}})},
        5: {0.25: ({"A", "B"}, {0.5: {}}),
            0.5: ({"A", "B"}, {0.5: {}})},
    }
    assert study.pair_area(data, 4, 0.25, 0.5, pair) == (2, 3)
    assert study.pair_area(data, 5, 0.25, 0.5, pair) == (0, 0)
    assert study.pair_area(data, 4, 0.5, 0.5, pair) == (None, None)


def test_analytic_control_and_stat_only_false_positives():
    from embryo4d.mainline import contact_study as study

    pre, post = np.array([0, 0, 2, 2]), np.array([0, 3, 0, 2])
    first, last = np.array([0, 0, 2, 0]), np.array([2, 2, 0, 0])
    both = np.ones(4, dtype=bool)
    values = study.path_counts(pre, post, first, last, both, 2.0)
    assert values["endpoint_agreement"] == 5
    assert (values["gain_tp"], values["gain_fp"], values["gain_fn"]) == (1, 1, 0)
    assert (values["loss_tp"], values["loss_fp"], values["loss_fn"]) == (1, 0, 0)
    assert values["ba_ref0_baseline"] == values["ba_ref1_baseline"] == 0.5
    assert values["ba_ref0_stat"] == 0.5
    assert values["ba_ref1_stat"] == 1.0


def test_event_shift_unavailable_is_not_a_disappearance_and_gate_proxy_requires_both():
    from embryo4d.mainline import contact_study_summary as summary

    baseline = np.array([1, 1, 1, -1, 0])
    altered = np.array([1., np.nan, 0., 1., 0.])
    eligible = np.array([True, False, True, True, True])
    gain, loss = summary.sensitivity_rows(baseline, altered, eligible)
    assert (gain["reference_changes"], gain["eligible_changes"], gain["covered_changes"],
            gain["retained"], gain["disappeared"], gain["unavailable_event"]) == (3, 2, 2, 1, 1, 1)
    assert (loss["reversed"], loss["unstable_rate"]) == (1, 1.0)
    stable = summary.supported_changes(baseline, [np.array([1, 1, 0, -1, 0])],
                                       np.array([1, -1, 1, -1, 0]))
    assert stable.tolist() == [True, False, False, True, False]


def test_embryo_summary_preserves_zero_events_and_both_direction_denominators():
    from embryo4d.mainline import contact_study_summary as summary

    events = pd.DataFrame({
        "embryo": ["Sample04", "Sample05"], "status_50": ["scored", "batch"],
    })
    detail = pd.DataFrame({
        "embryo": ["Sample04"] * 3, "pre_contact": [False, True, True],
        "change": [1, -1, 0], "supported": [True, False, False],
    })
    bounds = pd.DataFrame({"start": [2, 3], "end50": [51, 55], "cells50": [50, 51]},
                          index=["Sample04", "Sample05"])
    a, b = summary._counts(events, detail, bounds, 50)
    assert (a["possible_gains"], a["possible_losses"], a["gains"], a["losses"]) == (1, 2, 1, 1)
    assert (a["supported_gains"], a["supported_losses"]) == (1, 0)
    assert (b["scored_events"], b["candidates"], b["scoreable"], b["batch"]) == (0, 0, False, 1)


def test_sparse_uint64_labels_do_not_merge_distinct_contact_pairs():
    a = 2**30
    grid = np.zeros((4, 2, 1), dtype=np.uint64)
    grid[0, :, 0] = [a, a + 1]
    grid[3, :, 0] = [a, a + 2]
    result = measurement.measure_contacts(grid, 0.25, {a: "A", a + 1: "B", a + 2: "C"}, gap_um=0)
    assert set(result.contacts) == {("A", "B"), ("A", "C")}
    assert all(area.total_um2 == 0.0625 for area in result.contacts.values())
