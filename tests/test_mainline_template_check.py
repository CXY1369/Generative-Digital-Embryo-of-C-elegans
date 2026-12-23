from types import SimpleNamespace

import pytest

from embryo4d.mainline import exam_a_metrics as metrics
from embryo4d.mainline.template_check import (
    add_individual_offset,
    partition_edges,
    same_stage_start,
    summarize_pair,
)


def test_partition_maps_daughters_and_excludes_sibling_edge():
    active = {1: {"A", "B", "M"}, 2: {"A", "B", "M"}, 3: {"A", "B", "Ma", "Mp"}}
    divisions = (metrics.Division(3, "M", ("Ma", "Mp")),)
    groups = metrics.root_groups(active[1], active[3], divisions, 3)
    areas = {("A", "B"): 7., ("A", "Ma"): 3., ("A", "Mp"): 4.,
             ("B", "Mp"): 1., ("Ma", "Mp"): 8.}
    mapped = metrics.mapped_areas(areas, groups, active[1], 2.)[0]

    strata = partition_edges(active, divisions, 1, 3, active[1])
    assert strata["persistent"] == {("A", "B")}
    assert strata["division"] == {("A", "M"), ("B", "M")}
    assert strata["total"] == strata["persistent"] | strata["division"]
    assert mapped == {("A", "B"): 7., ("A", "M"): 7.}


def test_partition_counts_a_division_after_the_start_but_not_at_the_start():
    active = {2: {"A", "M"}, 3: {"A", "Ma", "Mp"}}
    divisions = (metrics.Division(2, "Q", ("A", "M")),
                 metrics.Division(3, "M", ("Ma", "Mp")))
    assert partition_edges(active, divisions, 2, 3, {"A", "M"})["division"] == {("A", "M")}
    strata = partition_edges(active, divisions, 3, 3, active[3])
    assert strata["division"] == set()
    assert len(strata["persistent"]) == 3


def test_conditional_clips_negative_and_subthreshold_areas():
    ab, ac, bc, bd = ("A", "B"), ("A", "C"), ("B", "C"), ("B", "D")
    template = {ab: 4., ac: 4., bd: 2.}
    own = {ab: 6., bc: 3.}
    initial_template = {ab: 2., ac: 8.}
    assert add_individual_offset(template, own, initial_template, .5) == {ab: 6., bd: 2.}
    assert add_individual_offset(template, own, initial_template, 1.) == {ab: 8., bc: 3., bd: 2.}


def test_donor_requires_same_roster_and_all_labels_in_both_representations():
    names = {"A", "B"}
    active = {10: names, 11: {"A", "C"}, 12: names, 14: names}
    good = SimpleNamespace(present=names)
    missing = SimpleNamespace(present={"A"})
    assert same_stage_start(names, 3, 10, active, [{10: good, 12: missing, 14: good},
                                                     {10: good, 12: good, 14: good}]) == (14, "ok")
    assert same_stage_start(names, 3, 10, active, [{12: missing}]) == (None, "missing_start_labels")
    assert same_stage_start({"D"}, 3, 10, active, [{10: good}]) == (None, "missing_stage_roster")


@pytest.mark.parametrize("consistent, gap, distinguishable", [
    (12, .25, True), (11, .25, False), (12, .2, False), (12, -.25, True),
])
def test_paired_gate_uses_embryos_and_strict_scale(consistent, gap, distinguishable):
    import pandas as pd

    rows = pd.DataFrame([{"embryo": f"Sample{i:02d}", "value": gap if i < consistent else -gap}
                         for i in range(17) for _ in range(1 if i < consistent else 30)])
    result = summarize_pair(rows, .1, 17, 17)
    assert result["median"] == gap
    assert result["n_direction"] == consistent
    assert result["distinguished"] is distinguishable
