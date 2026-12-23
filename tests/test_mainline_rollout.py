from types import SimpleNamespace

import pytest


def test_fixed_horizon_keeps_missing_steps_in_place():
    from embryo4d.mainline.rollout import plan_steps

    windows = [SimpleNamespace(index=i, pre=7 * (i - 1), post=7 * i) for i in range(1, 6)]
    steps = plan_steps(windows, {14, 28, 35})
    assert [(w.index, readable) for w, readable in steps] == [(2, True), (3, False), (4, True)]


def test_signed_delta_is_split_by_template_and_only_decay_loses_magnitude():
    from embryo4d.mainline.rollout import roll_predictions

    before = {("A", "B"): 20., ("B", "C"): 4.}
    baseline = {("A", "B"): 12., ("B", "C"): 12.}
    first = {("Aa", "B"): 4., ("Ap", "B"): 12., ("B", "C"): 10., ("Aa", "Ap"): 4.}
    shapes = {"A": {"Aa", "Ap"}, "B": {"B"}, "C": {"C"}}
    same = {c: {c} for c in ("Aa", "Ap", "B", "C")}
    results = roll_predictions(before, baseline, [(first, shapes), (first, same), (first, same)])
    assert results[0]["decay"] == {
        ("Aa", "B"): 5., ("Ap", "B"): 15., ("B", "C"): 6., ("Aa", "Ap"): 4.}
    assert results[2]["decay"][("Aa", "B")] == pytest.approx(4.25)
    assert results[2]["decay"][("B", "C")] == pytest.approx(9.)
    assert results[2]["constant"] == results[0]["decay"]


def test_lift_falls_back_to_equal_shares_for_a_zero_template():
    from embryo4d.mainline.rollout import lift_signed

    actual = lift_signed({("A", "B"): -8.}, {}, {"A": {"Aa", "Ap"}, "B": {"B"}})
    assert actual == {("Aa", "B"): -4., ("Ap", "B"): -4.}


def test_root_projection_combines_signed_edges_before_threshold():
    from embryo4d.mainline.rollout import root_areas

    groups = {"A": {"Aa", "Ap"}, "B": {"B"}, "C": {"C"}}
    areas = {("Aa", "B"): 1.5, ("Ap", "B"): 1.5, ("Aa", "C"): 3., ("Ap", "C"): -1.5}
    assert root_areas(areas, groups, set(groups)) == {("A", "B"): 3.}


def test_unreadable_initial_names_do_not_contribute_fake_negative_deviation():
    from embryo4d.mainline.rollout import initial_residual

    own = {("A", "B"): 5.}
    template = {("A", "B"): 2., ("A", "C"): 13., ("A", "D"): 16.}
    assert initial_residual(own, template, {"A", "B", "C"}) == {("A", "B"): 3., ("A", "C"): -13.}
