from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.mainline import exam_a_arms as arms


def test_time_sequence_uses_actual_frames_and_ten_minutes_for_single_frames():
    from embryo4d.mainline.dev_diagnostics import nonoverlap_centers

    assert nonoverlap_centers({5: (4, 5, 6), 7: (6, 7), 10: (9, 10)}) == [5, 10]
    assert nonoverlap_centers({1: (1,), 8: (8,), 9: (9,), 17: (17,)}) == [1, 9, 17]


def test_stage_graph_cannot_silently_omit_a_descendant():
    from embryo4d.mainline.dev_diagnostics import stage_graph

    pair = ("A", "B")
    groups = {"A": {"Aa", "Ap"}, "B": {"B"}}
    read = arms.Prediction({"Aa", "Ap", "B"}, {("Aa", "B"): 1., ("Ap", "B"): 2.}, None)
    division = SimpleNamespace(mother="A", daughters=("Aa", "Ap"), frame=2)
    block = SimpleNamespace(
        active={2: {"Aa", "B"}, 3: {"Aa", "Ap", "B"}},
        divisions=(division,),
        raw={"d050": {2: read, 3: read}},
    )
    assert stage_graph(block, 2, "d050", groups, count=2, age=0)[0] is None

    block.active[2] = {"Aa", "Ap", "B"}
    graph, center, frames = stage_graph(block, 2, "d050", groups, count=3, age=0)
    assert (center, frames) == (2, (2, 3))
    assert graph[pair] == 3.


def test_nuclear_distances_use_global_per_frame_median():
    from embryo4d.mainline.dev_diagnostics import nuclear_distances

    table = pd.DataFrame({"cell": ["A", "B", "C", "ignored"],
                          "cd_x": [0., 2., 8., 1000.], "cd_y": 0., "cd_z": 0.})
    out = nuclear_distances(table, {"A", "B", "C"})
    assert out == {("A", "B"): 1 / 3, ("A", "C"): 4 / 3, ("B", "C"): 1.}


def test_shortage_of_distinct_embryos_cannot_pass():
    from embryo4d.mainline.dev_diagnostics import directional_summary

    for n, expected in [(11, False), (12, True)]:
        rows = pd.DataFrame(dict(embryo=np.arange(n).repeat(2), value=-1.))
        assert directional_summary(rows, -1)["passed"] is expected


def test_variability_keeps_zero_area_edges_and_breaks_ties_by_edge_order():
    from embryo4d.mainline.dev_diagnostics import variable_edges

    edges = list("abcde")
    matrix = np.array([[0, 0, 0, 2, 0], [0, 2, 2, 2, 0]], dtype=float)
    assert variable_edges(edges, matrix) == {"b"}


def test_cross_channel_fits_on_training_only_and_controls_target_start():
    from embryo4d.mainline.dev_diagnostics import nuclear_fit

    rows = pd.DataFrame({"x": [0, 1, 0, 1], "z": [0, 0, 1, 1], "y": [1, 3, 4, 6]})
    assert nuclear_fit(rows, True) == pytest.approx([1, 2, 3])


def test_late_shift_uses_the_fair_reference_physical_edge_threshold():
    from embryo4d.mainline.dev_diagnostics import late_perturbations

    names = {"Aa", "Ap", "B"}
    group = {"A": {"Aa", "Ap"}, "B": {"B"}}
    center = arms.Prediction(names, {("Aa", "B"): 1.5, ("Ap", "B"): 1.5}, None)
    shifted = arms.Prediction(names, {("Aa", "B"): 3.}, None)
    perturbations = {r["perturbation"]: r["value"] for r in late_perturbations(
        {10: center, 11: shifted}, {10: names, 11: names}, 10, group, group.keys())}
    assert perturbations["shift_plus"] == 1.
