import numpy as np
import pytest

from embryo4d.mainline import recon_v2 as v2


def test_census_distinguishes_edge_and_corner_attachment():
    grid = np.zeros((16, 16, 16), dtype=np.uint8)
    grid[3:11, 3:11, 3:11] = 1
    grid[2, 2, 5] = grid[11, 11, 11] = 1
    rows, blocks = v2.fragment_census(grid, 1)
    assert rows[0]["fragments"] == 2
    assert sorted(b.attachment for b in blocks) == [18, 26]
    assert sum(b.size for b in blocks) == 2


def test_reassign_singleton_only_below_threshold():
    grid = np.full((30, 20, 20), 2, dtype=np.uint8)
    grid[3:16, 3:16, 3:16] = 1
    grid[18, 6, 6] = 1
    rows, blocks = v2.fragment_census(grid, 2)
    target = np.bincount(grid.ravel(), minlength=3)[1:]
    cleaned, info = v2.clean(grid, target, blocks)
    assert cleaned[18, 6, 6] == 2
    assert info["moved_fragment_voxels"] == 1
    assert info["connected"] and info["volume_ok"]
    assert not info["large_fragment_failed"]
    assert np.array_equal(grid > 0, cleaned > 0)


def test_at_threshold_is_retained():
    grid = np.full((11, 11, 11), 2, dtype=np.uint8)
    grid[:10, :10, :10] = 1
    grid[9, 9, 9] = 2
    grid[10, 10, 10] = 1
    _, blocks = v2.fragment_census(grid, 2)
    cleaned, result = v2.clean(grid, np.bincount(grid.ravel())[1:], blocks)
    assert cleaned[10, 10, 10] == 1
    assert result["large_fragment_failed"] and not result["connected"]


def test_volume_rebalance_attains_lower_bound_at_simple_boundary():
    grid = np.ones((20, 10, 9), dtype=np.uint8)
    grid[14:] = 2
    _, blocks = v2.fragment_census(grid, 2)
    cleaned, info = v2.clean(grid, np.array([900, 900]), blocks)
    assert info["volume_ok"] and info["connected"]
    assert info["balance_moves"] == info["balance_lower_bound"]
    assert (cleaned > 0).all()


def test_root_mapping_applies_threshold_before_aggregation():
    parents = {"Ap": "A", "Aa": "A", "Bp": "B", "Ba": "B"}
    roots = v2.root_mapping({"A", "B"}, {"Aa", "Ap", "Ba", "Bp"}, parents)
    assert v2.root_areas({("Aa", "Ba"): 1., ("Ap", "Bp"): 1.5,
                          ("Aa", "Bp"): 3., ("Aa", "Ap"): 100.}, roots) == {("A", "B"): 3.}
    assert v2.root_mapping({"A", "B"}, {"Aa", "Ap"}, parents) is None


def test_error_area_keeps_each_side_denominator():
    result = v2.wrong_area({("a", "b"): 8., ("b", "c"): 22.},
                           {("a", "b"): 12., ("a", "c"): 60.})
    assert result["miss_ratio"] == pytest.approx(22/30)
    assert result["false_ratio"] == pytest.approx(60/72)


def test_metric_strength_zero_recovers_isotropic_and_positive_definite():
    p = np.array([[1., 2., 3.], [6., 3., 5.], [4., 1., 1.]])
    base = v2.a1_metrics(p, [70, 80, 90], 0.)
    assert np.allclose(base, np.broadcast_to(np.eye(3), base.shape))
    metrics = v2.a1_metrics(p, [70, 80, 90], 1.)
    assert (np.linalg.eigvalsh(metrics) > 0).all()
    assert np.allclose(np.linalg.det(metrics), 1.)


def test_energy_distance_and_zero_template_dispersion():
    truth = np.arange(17.)[:, None]
    splits = v2.splits(17)
    scores, delta = v2.distribution(truth, np.zeros_like(truth), splits)
    assert len(scores) == 512 and not (scores["energy_scaled"].median() <= scores["reference"].quantile(.95))
    assert np.allclose(delta["delta"], -delta["reference"])
