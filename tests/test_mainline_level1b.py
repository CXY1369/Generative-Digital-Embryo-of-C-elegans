import numpy as np

from embryo4d.mainline import level1 as prior, level1b as r1b


def sphere():
    radial = np.ones((1, *prior.DIRECTIONS.shape[:2]))
    return prior.Shell(np.array([0.]), radial, np.array([np.log(3500.), .15, -.2]))


def test_shell_coordinates_round_trip():
    original = np.array([[1., -2., 3.], [0., 0., 0.], [-4., 1., 2.]])
    shell = sphere()
    transformed, clipped, _ = r1b.to_shell(original, shell, 0.)
    assert not clipped.any()
    recovered = r1b.from_shell(transformed, shell, 0.)
    np.testing.assert_allclose(recovered, original, atol=1e-8, rtol=0.)


def test_inverse_shell_coordinate_remains_strictly_inside():
    shell = sphere()
    w = np.array([[1e200, -2e200, 3e200], [400., 400., -400.], [0., 0., 0.]])
    positions = r1b.from_shell(w, shell, 0.)
    assert shell.contains(positions, 0.).all()


def test_real_dispersion_controls_run_against_training():
    training = np.arange(42, dtype=float).reshape(14, 3)
    assert r1b.dispersion_controls(training) == {0.: 0., .5: .5, 1.: 1., 1.5: 1.5}


def test_nine_age_knots_preserve_integer_sampling():
    original = np.arange(27.).reshape(9, 3)
    np.testing.assert_array_equal(r1b.sample_path(original), original)


def fitted_fixture():
    from dataclasses import replace
    from test_mainline_level1 import synthetic_model

    seed = synthetic_model()
    sample, _, _ = seed.generate("J", prior.random_stream(1, 1))
    template = seed.shape_time, seed.radial, seed.start
    rng = np.random.default_rng(20)
    individuals = []
    for _ in range(14):
        shift = rng.normal() * .25
        deviation = rng.normal(size=sample.position.shape) * .025
        individuals.append(replace(sample, position=sample.position + shift + deviation))
    return seed.tree, template, individuals


def test_population_marginals_preserved_through_births_in_each_generation():
    tree, template, individuals = fitted_fixture()
    fitted = r1b.fit(tree, individuals, template, 1.)
    ncoord = len(tree.names) * len(r1b.AGES) * 3
    expected = fitted.noise["B"].path_sd.ravel()
    roots = tree.roots[:2]
    correlations = {}
    for arm in ("J", "B"):
        draws, _ = fitted.draw_marks(arm, prior.random_stream(2, 1), size=8000)
        sampled = draws[:, :ncoord]
        np.testing.assert_allclose(sampled.std(axis=0, ddof=1), expected, rtol=.045)
        assert np.max(np.abs((sampled.mean(axis=0) - fitted.factors.mean[:ncoord]) / expected)) < .05
        columns = [i * len(r1b.AGES) * 3 for i in roots]
        correlations[arm] = np.corrcoef(sampled[:, columns].T)[0, 1]
    assert abs(correlations["B"]) < .04
    assert correlations["J"] > .20


def test_fit_isolation_seed_and_mass(monkeypatch):
    import importlib
    from dataclasses import replace
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = importlib.import_module("run_level1b")
    tree, template, group = fitted_fixture()
    available = dict(zip(script.r1.COHORT[:14], group, strict=True))
    held = list(script.r1.COHORT[13:])
    a = script.fit_fold(tree, available, held, template, 1.)
    embryo = script.r1.COHORT[13]
    old = available[embryo]
    changed = available | {embryo: replace(old, position=old.position + 100, share=old.share / 4)}
    b = script.fit_fold(tree, changed, held, template, 1.)
    first, shell, conservation = a.generate("J", prior.random_stream(1, 1))
    second, new_shell, _ = b.generate("J", prior.random_stream(1, 1))
    for label in ("position", "share", "frames", "events", "shell"):
        np.testing.assert_array_equal(getattr(first, label), getattr(second, label))
    np.testing.assert_array_equal(shell.radial, new_shell.radial)
    np.testing.assert_allclose(np.nansum(first.share, axis=1), 1., atol=1e-12)
    np.testing.assert_allclose(conservation, 0., atol=1e-12)
    for i, t in zip(tree.events, first.events, strict=True):
        for child in tree.children[i]:
            assert first.frames[first.visible(child)[0]] == t


def test_level_set_volume_connectivity_cavities_and_response_to_cell_motion():
    from scipy import ndimage

    base = sphere()
    xyz = np.array([[-5., 0., 0.], [5., 0., 0.]])
    strengths = np.stack([np.eye(3), np.diag([1.2, .8, 1.])])
    shares = np.array([.5, .5])
    step = .5
    coords = (0., np.zeros(3), np.eye(3))
    before, origin, _ = r1b.q_shell(base, *coords, xyz, shares, strengths, step)
    xyz[1, 0] += 1.5
    after, origin_b, _ = r1b.q_shell(base, *coords, xyz, shares, strengths, step)
    for mask in (before, after):
        assert mask.sum() == round(3500. / step**3)
        assert ndimage.label(mask)[1] == 1
        np.testing.assert_array_equal(ndimage.binary_fill_holes(mask), mask)
    np.testing.assert_array_equal(origin, origin_b)
    assert np.any(before != after)


def test_topology_cleanup_recovers_exact_volume():
    box = np.indices((17, 17, 17))
    values = np.linalg.norm(box - 8, axis=0)
    values[8, 8, 8] = 40.
    values[1, 1, 1] = -1.
    target = 200
    mask, adjusted = r1b.fixed_capacity(values, target)
    assert mask.sum() == target
    assert mask[8, 8, 8] and not mask[1, 1, 1]
    assert np.array_equal(r1b.connected_shell(mask), mask)
