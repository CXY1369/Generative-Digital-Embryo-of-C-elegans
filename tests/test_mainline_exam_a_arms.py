import numpy as np
import pandas as pd
import pytest

from embryo4d.mainline import exam_a_arms as arms
from embryo4d.mainline import exam_a_arms_summary as summary
from embryo4d.mainline.exam_a_metrics import Division


def test_fold_and_stage_lookup_count_observed_zero_but_exclude_missing_pairs():
    def frame(embryo, n, cell_areas):
        return arms.TrainingFrame(embryo, n, n, n, *cell_areas, {})

    obs = (
        frame("held", 10, ({"A", "B"}, {("A", "B"): 100.})),
        frame("first", 9, ({"A", "B"}, {("A", "B"): 4.})),
        frame("first", 12, ({"A", "B"}, {("A", "B"): 6.})),
        frame("second", 10, ({"A", "B"}, {})),
        frame("third", 10, ({"A"}, {})),
    )
    frequency, counts, exact = arms.contact_lookup(obs, "held", {"A", "B"}, 10, 10)
    assert frequency[("A", "B")] == (2., .5)
    assert counts[("A", "B")] == 2
    assert exact[("A", "B")] == 1


def test_local_split_preserves_neighbor_and_allocates_exact_voxel_counts():
    grid = np.array([[[3]], [[3]], [[3]], [[3]], [[8]]])
    daughter_count = arms.split_region(grid, 3, (5, 6), np.array([1., 0., 0.]), .25)
    assert daughter_count == (1, 3)
    assert grid[:, 0, 0].tolist() == [6, 6, 6, 5, 8]


def test_terminal_share_uses_complete_daughter_branches():
    divisions = (Division(2, "M", ("A", "B")), Division(3, "A", ("Aa", "Ap")))
    groups = arms.daughter_groups(divisions, {"Aa", "Ap", "B"}, 3)
    geometry = {"Aa": {"volume": 2.}, "Ap": {"volume": 3.}, "B": {"volume": 5.}}
    shares = arms.daughter_shares(groups, geometry)
    assert shares == {"M": .5, "A": .4}
    del geometry["Ap"]
    assert arms.daughter_shares(groups, geometry) == {}


def test_pairing_matches_windows_and_uses_medians_of_paired_differences():
    rows = pd.DataFrame([
        ("e1", 1, "a", 3.), ("e1", 2, "a", 2.), ("e1", 3, "a", 100.),
        ("e1", 1, "b", 1.), ("e1", 2, "b", 4.), ("e2", 1, "b", 20.),
    ], columns=["embryo", "window", "series", "value"])
    values = summary.pair_windows(rows, "a", "b")
    assert values.value.tolist() == [2., -2.]
    stats = summary.cluster_summary(values)
    assert stats["median"] == 0.
    assert stats["n_windows"] == 2
    assert stats["n_embryos"] == 1


def test_gate_requires_coverage_direction_and_twice_the_measurement_scale():
    kwargs = dict(n_positive=12, n_negative=3, cohort=17, reference_n=17, scale=.10)
    assert summary.distinguished(.21, **kwargs)
    assert not summary.distinguished(.20, **kwargs)
    assert not summary.distinguished(.21, **(kwargs | {"n_positive": 11}))
    assert not summary.distinguished(.21, **(kwargs | {"reference_n": 11}))
    assert not summary.distinguished(-.21, **kwargs)
    assert summary.distinguished(-.21, **(kwargs | {"n_negative": 12}))


def test_replay_starts_from_passed_geometry_and_preserves_stage_clock():
    from embryo4d.eval.three_arm_driver import Schedule

    class ClockRecorder:
        def __init__(self):
            self.timestamps = []

        def start(self, names, pos):
            from embryo4d.models.three_arm import State
            return State(names, pos.copy(), set(), 0)

        def substeps(self, state, t, n):
            self.timestamps.append(t)
            state.pos += n

        def finish_step(self, state, t):
            pass

    initial = np.array([[3., 4., 5.]])
    schedule = Schedule("E", 10, 11, ("A",), initial, {}, {10: ("A",), 11: ("A",)})
    prop = ClockRecorder()
    np.testing.assert_equal(arms.replay(prop, schedule, stage_start=5), [[11., 12., 13.]])
    np.testing.assert_equal(initial, [[3., 4., 5.]])
    assert prop.timestamps == pytest.approx([6 * 1.39, 6 * 1.39])


def test_body_axes_are_built_from_the_four_segcell_regions():
    geometry = {
        "ABa": dict(x=1., y=2., z=3., volume=2.),
        "P2": dict(x=4., y=2., z=3., volume=1.),
        "ABp": dict(x=2., y=2., z=4., volume=2.),
        "EMS": dict(x=2., y=2., z=2., volume=1.),
    }
    tx = arms.segmentation_axes("Sample04", 1, geometry)
    np.testing.assert_allclose(tx["rotation_seg_to_body"], np.eye(3))
    np.testing.assert_allclose(tx["origin_um"], [2., 2., 19. / 6])
