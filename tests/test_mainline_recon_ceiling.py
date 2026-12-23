import numpy as np
import pytest

from embryo4d.mainline import recon_ceiling as rc
from embryo4d.mainline.seamless import measure_gaps


def counts(labels, n):
    return np.bincount(labels.ravel(), minlength=n + 1)[1:]


def test_power_enforces_capacity_and_voronoi_is_nearest():
    mask = np.ones((32, 10, 10), dtype=bool)
    mask[15:17, 3:7, 3:7] = False
    sites = np.array([[5, 5, 5], [26, 5, 5]]) * rc.GRID
    targets = np.array([900, mask.sum() - 900])
    voronoi, power, diag = rc.partitions(mask, sites, targets)
    assert counts(voronoi, 2)[0] > 1500
    assert np.max(np.abs(counts(power, 2) - targets) / targets) <= .02
    assert diag["converged"]
    assert np.array_equal(power > 0, mask)
    assert np.array_equal(voronoi > 0, mask)


def test_power_assigns_exact_distance_ties_to_first_site():
    mask = np.ones((13, 6, 6), dtype=bool)
    sites = np.array([[2, 3, 3], [10, 3, 3]]) * rc.GRID
    voronoi, _, _ = rc.partitions(mask, sites, np.array([7, 6]) * 36)
    assert np.all(voronoi[6] == 1)
    assert np.all(voronoi[7] == 2)


def test_diffusion_changes_jagged_interface_and_preserves_each_volume_and_core():
    labels = np.zeros((24, 24, 24), dtype=np.uint8)
    labels[2:22, 2:22, 2:22] = 2
    labels[2:12, 2:22, 2:22] = 1
    labels[12, 4:10, 4:10] = 1
    labels[11, 14:20, 14:20] = 2
    labels[10:14, 10:14, 10:14] = 0
    smoothed, swaps = rc.smooth(labels, 2, sigma=1, steps=2)
    assert swaps > 0
    assert np.array_equal(smoothed > 0, labels > 0)
    assert np.array_equal(counts(smoothed, 2), counts(labels, 2))
    assert not np.array_equal(smoothed, labels)


def test_shell_retains_measure_gaps_core_as_background():
    labels = np.zeros((28, 28, 28), dtype=np.uint8)
    labels[2:26, 2:26, 2:26] = 1
    labels[15:26, 2:26, 2:26] = 2
    labels[8:20, 8:20, 8:20] = 0
    shell, core = rc.shell_and_core(labels)
    _, qc = measure_gaps(labels, shell)
    truth = rc.fill_truth(labels, {1: "a", 2: "b"}, shell, core)
    assert core.sum() == qc["cavity_core_voxels"] > 0
    assert np.all(truth[core] == 0)
    assert np.all(shell[labels > 0])


def test_contact_distances_threshold_all_pairs_and_uses_isolate_convention():
    first = {("a", "b"): 2., ("a", "c"): 1.999}
    second = {("a", "b"): 4., ("a", "c"): 2.}
    stats = rc.contact_errors(first, second, ("a", "b", "c"))
    assert stats["weighted_jaccard"] == pytest.approx(2 / 3)
    assert stats["binary_jaccard"] == .5
    assert stats["neighbor_tv"] == pytest.approx(4 / 9)


def test_dice_aligns_crops_in_original_coordinates_and_matches_names():
    first = np.zeros((7, 6, 6), dtype=np.uint8)
    second = np.zeros((7, 6, 6), dtype=np.uint8)
    first[2:6, 1:5, 1:5] = 1
    second[1:5, 1:5, 1:5] = 2
    assert rc.named_intersections(first, second, (0, 0, 0), (1, 0, 0),
                                  {1: "ABa"}, {2: "ABa"}) == {"ABa": 64}


@pytest.mark.parametrize(("error", "near", "far", "expected"), [
    (.1, .1, .5, "合格"), (.13, .1, .5, "可用"), (.5, .1, .5, "不合格"),
    (0., 0., 0., "合格"), (.2, .3, .1, "合格"), (.4, .3, np.nan, "不可判"),
])
def test_frozen_grade_boundaries(error, near, far, expected):
    assert rc.grade(error, near, far) == expected
