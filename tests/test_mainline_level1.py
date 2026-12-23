import numpy as np
import pytest

from embryo4d.mainline import level1


def example(offset=0.):
    rng = np.random.default_rng(44)
    latent = rng.normal(size=(14, 1))
    values = latent * np.array([[2., 1., 1., -2.]]) + rng.normal(size=(14, 4)) * .08
    return values + offset


def test_factor_fit_uses_only_training_observations():
    values = example()
    train = tuple(range(1, len(values)))
    first = level1.fit_factors(values[list(train)], ("shape",) * 4, (0, 0, 1, 1))
    values[0] += 10_000
    second = level1.fit_factors(values[list(train)], ("shape",) * 4, (0, 0, 1, 1))
    for field in ("mean", "loadings", "residual"):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field))


def test_first_draw_is_deterministic_and_addressable_by_number():
    fit = level1.fit_factors(example(), ("shape",) * 4, (0, 0, 1, 1))
    first = fit.draw("J", level1.random_stream(1, 1))
    np.testing.assert_array_equal(first, fit.draw("J", level1.random_stream(1, 1)))
    assert not np.array_equal(first, fit.draw("J", level1.random_stream(1, 2)))


def test_marginals_match_and_baseline_breaks_cross_branch_dependence():
    values = example()
    fit = level1.fit_factors(values, ("shape",) * 4, (0, 0, 1, 1))
    counts = 16000
    j = fit.draw("J", level1.random_stream(1, 1), size=counts)
    b = fit.draw("B", level1.random_stream(1, 1), size=counts)
    for draws in (j, b):
        np.testing.assert_allclose(draws.mean(axis=0), values.mean(axis=0), atol=.04)
        np.testing.assert_allclose(draws.std(axis=0), values.std(axis=0, ddof=1), rtol=.035)
    assert np.corrcoef(j.T)[0, 2] > .3
    assert abs(np.corrcoef(b.T)[0, 2]) < .04


def test_split_conserves_volume_and_weighted_position():
    center = np.array([1., 2., 3.])
    separation = np.array([2., -1., .5])
    pos, portion = level1.split(center, separation, .3)
    assert portion.sum() == pytest.approx(1.)
    np.testing.assert_allclose(pos[0] - pos[1], separation)
    np.testing.assert_allclose(portion @ pos, center)
    assert np.all(portion > 0)


def test_rosters_require_simultaneous_daughters_and_never_show_a_future_child():
    roster = [{"A", "B"}, {"Aa", "Ab", "B"}, {"Aa", "Ab", "Ba", "Bb"}]
    parents = {"Aa": "A", "Ab": "A", "Ba": "B", "Bb": "B"}
    tree = level1.Lineage.from_rosters(roster, parents, roots=2, tips=4, divisions=2)
    first = tree.roster(np.array([1, 2]), 0)
    assert tuple(tree.names[i] for i in first) == ("A", "B")
    assert tree.waiting(np.array([1, 2]), "A") == 1
    with pytest.raises(AssertionError):
        level1.Lineage.from_rosters([roster[0], {"Aa", "B"}, roster[2]], parents,
                                   roots=2, tips=4, divisions=2)


def test_exact_training_copies_trigger_the_copy_control():
    training = example()
    candidate = training[[2, 9]]
    distance = level1.nearest(candidate, training)
    np.testing.assert_array_equal(distance, np.zeros(2))
    assert level1.copy_check(distance, np.array([.1, .3])) == (1., 2, False)


def synthetic_tree():
    roster = set("ABCD")
    history = [roster.copy()]
    parents = {}
    queue = sorted(roster)
    for _ in range(20):
        mother = queue.pop(0)
        daughters = [mother + "a", mother + "b"]
        roster.remove(mother)
        roster.update(daughters)
        parents.update(dict.fromkeys(daughters, mother))
        queue.extend(daughters)
        history.append(roster.copy())
    return level1.Lineage.from_rosters(history, parents)


def synthetic_model():
    tree = synthetic_tree()
    layout = level1.MarkLayout.for_tree(tree)
    marks = np.zeros(len(layout.labels))
    marks[layout.slices["shell"]] = [np.log(1000.), 0., 0.]
    clock = marks[layout.slices["clock"]]
    clock[:4] = [-3, -2, -1, 0]
    clock[4:-1] = np.log(5.)
    clock[-1] = np.log(3.)
    marks[layout.slices["site"]] = [-1., 0., 0., 1., 0., 0., 0., -1., 0., 0., 1., 0.]
    marks[layout.slices["separation"]] = np.tile([0., 0., .2], len(tree.events))
    factors = level1.Factors(marks, np.zeros((len(marks), 2)), np.zeros_like(marks), (), ())
    return level1.Model(tree, layout, ([], 0., ()), factors, np.zeros((20, 3)), np.zeros((20, 3)),
                        np.zeros((3, 3)), -5, np.arange(3), np.ones((3, *level1.DIRECTIONS.shape[:2])), 1.)


def test_generated_frames_conserve_share_and_discrete_lineage():
    model = synthetic_model()
    data, _, closure = model.generate("J", level1.random_stream(1, 1))
    assert tuple(np.flatnonzero(data.active[0])) == model.tree.roots
    assert tuple(np.flatnonzero(data.active[-1])) == model.tree.tips
    np.testing.assert_allclose(np.nansum(data.share, axis=1), 1., atol=1e-12)
    np.testing.assert_allclose(np.nansum(data.position * data.share[..., None], axis=1), 0., atol=1e-12)
    np.testing.assert_allclose(closure, 0., atol=1e-12)
    for mother, t in zip(model.tree.events, data.events, strict=True):
        for child in model.tree.children[mother]:
            assert data.frames[data.visible(child)[0]] == t
            assert data.frames[data.visible(mother)[-1]] == t - 1


def test_shell_raster_is_translation_invariant_on_grid():
    model = synthetic_model()
    shell = level1.Shell(model.shape_time, model.radial, model.factors.mean[:3])
    step = .25
    a, low_a = shell.rasterize(1., np.zeros(3), np.eye(3), step)
    b, low_b = shell.rasterize(1., np.array([1., 2., -1.]), np.eye(3), step)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(low_b - low_a, [4, 8, -4])
    assert a.sum() * step**3 == pytest.approx(1000., rel=.02)


def test_training_groups_disjoint_and_copy_reference_external():
    groups = level1.train_groups(1, 12, 5)
    assert len(groups) == 512
    assert all(len(set(a) & set(b)) == 0 for a, b in groups)
    training = example()[:12]
    reference, generated = level1.group_energy(training, training[:5], training[:10], groups)
    assert len(reference) == 512
    assert len(generated) == 2
    assert generated[0] == pytest.approx(0.)
