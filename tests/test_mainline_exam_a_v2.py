import math

import numpy as np
import pytest

from embryo4d.mainline import exam_a_metrics as metrics


def stream():
    names = ["ABa", "ABp", "EMS", "P2"]
    events = [
        metrics.Division(4, "ABa", ("ABal", "ABar")),
        metrics.Division(5, "ABp", ("ABpl", "ABpr")),
        metrics.Division(9, "EMS", ("E", "MS")),
        metrics.Division(12, "P2", ("C", "P3")),
    ]
    return metrics.event_schedule(names, events, 1, 15, target=8)


def test_windows_depend_on_event_clock_and_round_absolute_edges():
    active, events, start, finish = stream()
    assert (start, finish) == (3, 12)
    windows = metrics.plan_windows(active, events, start, finish, 1.39)
    assert [(w.pre, w.post) for w in windows if w.family == "5min"] == [(3, 7), (7, 10)]
    assert [(w.pre, w.post) for w in windows if w.family == "10min"] == [(3, 10)]
    assert [(w.pre, w.post) for w in windows if w.family == "rounds"] == [(5, 8), (9, 11)]
    w = next(w for w in windows if w.family == "rounds")
    assert metrics.window_shift_status(w, 4, 8, start, finish, events) == "crosses_division"
    assert metrics.window_shift_status(w, 5, 7, start, finish, events) == "scored"
    assert metrics.window_shift_status(w, 5, 9, start, finish, events) == "crosses_division"


def test_mapping_requires_complete_leaves_and_aggregates_after_physical_threshold():
    active, events, *_ = stream()
    pre, post = active[3], active[5]
    expected = metrics.root_groups(pre, post, events, 5)
    assert expected["ABa"] == {"ABal", "ABar"}
    assert metrics.covered_roots(expected, post - {"ABar"}) == {"ABp", "EMS", "P2"}
    edges = {("ABal", "EMS"): 5., ("ABar", "EMS"): 1.5, ("ABal", "ABar"): 90.}
    weights, internal = metrics.mapped_areas(edges, expected, set(expected), 2.)
    assert weights == {("ABa", "EMS"): 5.}
    assert internal == 90


def test_network_metrics_with_an_isolated_node_and_emerging_contact():
    values = metrics.network_metrics({("A", "B"): 2}, {("A", "B"): 1, ("A", "C"): 3},
                                     {"A", "B", "C", "D"})
    assert values["area_change"] == 2
    assert values["jaccard"] == pytest.approx(4/5)
    assert values["neighbor_tv"] == pytest.approx((0.75 + 0 + 1)/3)
    assert (values["gains"], values["losses"], values["possible_gains"], values["possible_losses"]) == (1, 0, 5, 1)
    assert values["binary_area_fraction"] == 0.75
    zero = metrics.network_metrics({}, {}, {"A", "B"})
    assert zero["area_change"] is None and zero["jaccard"] is None and zero["neighbor_tv"] is None
    born = metrics.network_metrics({}, {("A", "B"): 5}, {"A", "B"})
    assert born["area_change"] is None and born["jaccard"] == born["neighbor_tv"] == 1


def test_shape_uses_voxel_volume_unscaled_covariance_and_fixed_shell_depth():
    grid = np.zeros((16, 16, 16), dtype=np.int32)
    grid[6:10, 7:9, 7:9] = 1
    geometry = metrics.cell_geometry(grid, {1: "Ea"}, 0.25, None)["Ea"]
    assert geometry["volume"] == 16 * 0.25**3
    assert geometry["elongation"] == pytest.approx(math.sqrt(5))
    assert geometry["sphericity"] == pytest.approx(
        math.pi**(1/3) * (6*geometry["volume"])**(2/3) / geometry["surface"]
    )
    mask = np.zeros_like(grid, dtype=bool)
    mask[3:13, 3:13, 3:13] = True
    shell = metrics.signed_shell(mask, 0.25)
    assert metrics.cell_geometry(grid, {1: "Ea"}, 0.25, shell)["Ea"]["depth"] > 0
    grid[:] = 0
    grid[0, 0, :2] = 1
    outside = metrics.cell_geometry(grid, {1: "Ea"}, 0.25, shell)["Ea"]
    assert outside["depth"] < 0 and outside["elongation"] is None


def test_shape_changes_keep_sign_and_division_values_use_correct_denominators():
    pre = {"Ea": dict(volume=4, sphericity=.8, elongation=2., depth=1.5)}
    post = {"Ea": dict(volume=3, sphericity=.7, elongation=2.1, depth=3.)}
    values = metrics.shape_changes(pre, post, {"Ea"})
    assert values["volume_ratio"]["Ea"] == (0.25, -0.25)
    assert values["Ea_depth"]["Ea"] == (1.5, 1.5)
    assert not values["Ep_depth"]
    div = metrics.division_changes(8., 3., 2.)
    assert div == (0.6, 0.4, 0.625)
    assert metrics.division_changes(8., None, 2.) is None


def test_matched_shape_perturbation_uses_the_same_cells():
    from embryo4d.mainline import exam_a_summary as summary

    baseline = {"A": (0.10, 0.10), "B": (0.40, -0.40)}
    changed = {"A": (0.12, 0.12), "C": (0.8, 0.8)}
    result = summary.matched_metric(baseline, changed)
    assert (result["reference_units"], result["observed_units"], result["matched_units"]) == (2, 2, 1)
    assert result["value"] == pytest.approx(0.46)
    assert result["reference_matched"] == pytest.approx(0.10)
    assert result["perturbed_matched"] == pytest.approx(0.12)
    assert result["absolute_difference"] == pytest.approx(0.02)


def test_rate_uses_medians_within_each_embryo_and_keeps_zero_signal_rows():
    import pandas as pd
    from embryo4d.mainline import exam_a_summary as summary

    frame = pd.DataFrame({
        "embryo": ["A", "A", "A", "B", "C"], "reference_matched": [1, 3, 6, 2, 0],
        "absolute_difference": [1, 1, 1, 1, 5], "eligible": [True]*5,
        "reference_units": [4]*5, "matched_units": [4]*5,
    })
    embryo, pooled = summary.perturbation_statistics(frame)
    assert embryo.loc["A", "relative_difference"] == pytest.approx(1/3)
    assert pooled["rate_embryos"] == 2 and pooled["zero_signal_embryos"] == 1
    assert pooled["relative_difference"] == pytest.approx((1/3+1/2)/2)


def test_mapped_endpoint_perturbation_never_double_counts_a_missing_root():
    from embryo4d.mainline import exam_a_summary as summary

    active, events, *_ = stream()
    window = metrics.Window("5min", 1, 5, 7)
    roots = active[window.pre]
    groups = summary.endpoint_groups("mapped", roots, active[4], events, 4)
    assert "ABpl" not in groups and "ABpr" not in groups
    assert groups["ABal"] == {"ABal"}


def test_division_volume_read_uses_visible_mother_daughter_endpoints_with_tolerance():
    event = metrics.Division(5, "E", ("Ea", "Ep"))
    presence = {3: {"E"}, 4: {"E"}, 5: {"E"}, 6: {"Ea"}, 7: {"Ea", "Ep"}, 8: {"Ea", "Ep"}}
    assert metrics.observed_division_endpoints(event, presence, 3, 8) == (5, 7, "scored")
    presence[7] = {"Ea"}
    assert metrics.observed_division_endpoints(event, presence, 3, 8) == (5, 8, "outside_birth_tolerance")
    presence[8] = {"Ea"}
    assert metrics.observed_division_endpoints(event, presence, 3, 8) == (5, None, "missing_daughters")
    presence[6] = {"E", "Ea", "Ep"}
    assert metrics.observed_division_endpoints(event, presence, 3, 8) == (6, 6, "overlapping_labels")
