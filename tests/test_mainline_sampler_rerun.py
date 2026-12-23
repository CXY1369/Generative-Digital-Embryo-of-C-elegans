import numpy as np

from embryo4d.mainline import population_sampler


def test_existing_generators_and_draw_indices_use_identical_stream():
    from embryo4d.mainline.sampler_rerun import conditioned_generators

    training = np.arange(16 * 4, dtype=float).reshape((16, 4))
    offset = np.array([2., -4., 1., 0.])
    old, old_ids = population_sampler.sample_graphs(training, offset, np.random.default_rng(20261220))
    new, new_ids = conditioned_generators(training, offset, np.random.default_rng(20261220))
    for name, graph in old.items():
        np.testing.assert_array_equal(new[name], graph)
    for name, ids in old_ids.items():
        np.testing.assert_array_equal(new_ids[name], ids)
    assert np.array_equal(new_ids["G1c"], new_ids["G1"])


def test_condition_is_applied_to_marginal_draw_before_area_cutoff():
    from embryo4d.mainline.sampler_rerun import conditioned_generators

    training = np.array([[1., 3.], [3., 1.]] * 6)
    offset = np.array([1.5, -1.5])
    graph, ids = conditioned_generators(training, offset, np.random.default_rng(91))
    raw = training[ids["G1"], np.arange(2)] + offset
    np.testing.assert_array_equal(graph["G1c"], np.where(raw >= 2, raw, 0))
    assert (graph["G1c"][:, 0] == 2.5).any()
    assert (graph["G1c"][:, 1] == 0.).all()


def test_draw_encoding_keeps_edge_order_and_zero_index():
    from embryo4d.mainline.sampler_rerun import encode_draw

    assert encode_draw(np.array([0, 11, 15, 0])) == "0bf0"
    assert encode_draw(0) == "0"
    assert encode_draw(()) == ""
