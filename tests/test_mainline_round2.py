"""Registered checks for the round-two diagnostic."""
import numpy as np
import pytest

from embryo4d.mainline import round2 as r


def test_distance_pairing():
    x = np.array([[0.], [2.]])
    y = np.array([[1.], [3.]])
    assert r.distance(x, x, paired=True) == 0
    assert r.distance(x, y, paired=True) == 0
    assert r.distance(x, y, paired=False) == -1
    assert r.distance(x, x + 10, paired=True) == 16
    assert r.distance(np.tile(x, (1, 2)), np.tile(y, (1, 2)), paired=False) == pytest.approx(-1)


def test_bias_and_dispersion():
    y = np.array([[-1., -3.], [1., 3.]])
    bias, spread = r.bias_spread(y + 2, y)
    assert bias == pytest.approx(2 / np.sqrt(10))
    assert spread == 1
    assert r.bias_spread(y * [2, 1], y) == pytest.approx((0, np.sqrt(13 / 10)))


def test_time_metrics_and_division():
    ab, ac = ("A", "B"), ("A", "C")
    abc = {"A", "B", "C"}
    daughter = {"Aa", "Ap", "B", "C"}
    connect = {0: {ab: 4, ac: 2}, 1: {ab: 4}, 2: {ab: 4, ac: 2},
               3: {("Aa", "B"): 2, ("Ap", "B"): 2, ("Aa", "Ap"): 9}}
    rosters = {0: abc, 1: abc, 2: abc, 3: daughter}
    parents = {"Aa": "A", "Ap": "A"}
    result = r.time_metrics(rosters, connect, connect, parents)
    assert result == pytest.approx(dict(flicker=1/2, turnover=1/2, retained3=1/2,
                                      change_nodiv=1/3, change_div=1/3))
    assert np.isnan(r.time_metrics({1: abc, 2: abc, 3: daughter}, connect, connect, parents)["flicker"])
    assert np.isnan(r.time_metrics({0: abc, 2: abc}, connect, connect, parents)["turnover"])
    weak = {**connect, 1: {ab: 4, ac: 1.999}}
    assert r.time_metrics(rosters, connect, weak, parents)["flicker"] == 1/2


def test_share_rotation_preserves_other_fields():
    rows = {"Sample08": (np.array([0.2, 0.8]), np.array([[1, 2, 3]])),
            "Sample12": (np.array([0.4, 0.6]), np.array([[4, 5, 6]])),
            "Sample16": (np.array([0.3, 0.7]), np.array([[7, 8, 9]]))}
    donors = r.share_donors(rows)
    changed = {key: (rows[donors[key]][0], value[1]) for key, value in rows.items()}
    assert sorted(tuple(value[0]) for value in changed.values()) == sorted(tuple(value[0]) for value in rows.values())
    for key, (shares, sites) in changed.items():
        assert not np.array_equal(shares, rows[key][0])
        assert sites is rows[key][1]


@pytest.mark.parametrize(("increments", "noise", "expected"), [
    ([3, 1, 0, -1, 1], (-1, 2), 0),
    ([1, 3, 0, -1, 1], (-1, 2), 1),
    ([1, 0, 0, -1, 3], (-1, 2), 4),
    ([1, 0, 0, -1, 3], (-1, 4), None),
    ([2, 2, 0, -1, 0], (-1, 2), None),
])
def test_primary_source(increments, noise, expected):
    folds = np.tile(increments, (4, 1))
    assert r.primary_source(folds, np.tile(increments, (14, 1)), noise) == expected


def test_primary_source_requires_delete_one_robustness():
    folds = np.tile([3., 2., 1.], (4, 1))
    assert r.primary_source(folds, [[1, 2, 0], [3, 2, 0]], (-1, 1)) is None


def test_cancellation():
    assert r.cancellation(1, .79, 1, 1, .1)
    assert r.cancellation(1, 1, 2, 1, .5)
    assert not r.cancellation(1, 1, 2, 1, 1.5)
    assert not r.cancellation(1.26, .7, 2, 1, .5)


def test_identical_volume_and_ratios_use_identical_q_inputs():
    from embryo4d.mainline import level1, level1b, level1c
    from types import SimpleNamespace

    shell = level1.Shell(np.array([0., 1., 2.]), np.ones((3, *level1.DIRECTIONS.shape[:2])),
                         np.log([500., 1.5, 1.2]))
    volume, ratios = r.q_scale(shell.log_volume_ratio)
    # Log axial scales produce the same two log ratios as the frame.
    one = np.r_[shell.log_volume_ratio[0], ratios, 0.]
    whole = level1b.shell_marks(SimpleNamespace(shell=np.stack([one, one])))
    whole_shell = level1.Shell(shell.times, shell.radial, whole)
    whole_volume, _ = r.q_scale(whole)
    xyz = np.array([[-2., 0., 0.], [2., 0., 0.]])
    args = (0., np.zeros(3), np.eye(3), xyz, np.array([.45, .55]),
            np.repeat(np.eye(3)[None], 2, axis=0), .5)
    a = level1c.shell_mask(shell, *args, volume=volume)
    b = level1c.shell_mask(whole_shell, *args, volume=whole_volume)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_repeatable_generation_stream():
    from embryo4d.mainline import level1, level1c
    from test_mainline_level1c import fixture

    tree, names, truth, template = fixture()
    model = level1c.fit(tree, names, truth, template, 1., len(names))
    matrix, scale = level1c.pairing_mixer(model, 1)

    def sample():
        path, marks, duration = model.draw(level1.random_stream(1, 65))
        path = level1c.mixed_paths(model, path, matrix, scale)
        body, shell, closure = model.realize(path[0], marks[0], float(duration[0]))
        return body.position, body.share, body.frames, shell.log_volume_ratio, closure

    for first, second in zip(sample(), sample(), strict=True):
        np.testing.assert_array_equal(first, second)
