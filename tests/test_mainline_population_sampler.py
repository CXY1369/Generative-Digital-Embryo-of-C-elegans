import numpy as np
import pytest


def test_joint_draw_and_condition_share_donor_indices_and_apply_threshold():
    from embryo4d.mainline.population_sampler import sample_graphs

    train = np.array([[0., 4., 2.], [4., 0., 6.]])
    offset = np.array([1.5, 0., -10.])
    samples, ids = sample_graphs(train, offset, np.random.default_rng(25), 200)
    assert samples["G0"].shape == (200, 3)
    assert np.all(samples["G0"] == [2., 2., 4.])
    assert np.array_equal(samples["G2"], train[ids["G2"]])
    assert np.array_equal(samples["G2c"][:, 0], samples["G2"][:, 0] + 1.5 - (ids["G2"] == 0) * 1.5)
    assert np.all(samples["G2c"][:, 2] == 0.)
    assert np.array_equal(samples["G1"], train[ids["G1"], np.arange(3)])
    assert np.any(ids["G1"][:, 0] != ids["G1"][:, 1])


def test_scores_use_unordered_edges_and_energy_v_statistic():
    from embryo4d.mainline.population_sampler import score_graphs

    scores, evidence = score_graphs(np.array([[0., 4.], [4., 0.]]), np.array([0., 0.]))
    assert scores["variogram"] == pytest.approx(4.)
    assert scores["energy"] == pytest.approx(4. - np.sqrt(32.) / 4.)
    assert scores["dispersion"] == 1.
    assert np.mean(evidence["distance_observed"] - .5 * evidence["mean_distance_sample"]) == scores["energy"]


def test_degenerate_jaccard_keeps_empty_union_missing():
    from embryo4d.mainline.population_sampler import jaccard_distances

    assert np.isnan(jaccard_distances(np.zeros((2, 3)))[0])
