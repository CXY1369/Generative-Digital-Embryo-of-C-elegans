"""Focused checks for stage-1 measurement, sampling, and immutability."""
import json

import numpy as np
import pytest

from embryo4d.mainline import level1b, s200


@pytest.fixture
def tree():
    names = (*s200.ROOTS, "ABal", "ABar")
    return s200.Tree.read({"names": names, "children": {"ABa": ("ABal", "ABar")}})


def test_frame_replay_batches_divisions_and_disappearance():
    divisions = {1: [("A", "Al", "Ar"), ("B", "Ba", "Bp")], 3: [("Al", "All", "Alr")]}
    actual = list(s200.replay_frames({"A", "B", "C"}, divisions, {2: ["C"]}, range(4)))
    assert actual == [(0, ["A", "B", "C"], []),
                      (1, ["Al", "Ar", "Ba", "Bp", "C"], []),
                      (2, ["Al", "Ar", "Ba", "Bp"], []),
                      (3, ["All", "Alr", "Ar", "Ba", "Bp"], [])]


def test_radial_roundtrip_preserves_interior():
    profile = s200.Radial(np.ones(s200.level1.DIRECTIONS.shape[:2]))
    coordinates = np.array([[0., 0, 0], [.8, 0, 0], [.1, .4, -.2]])
    latent, clipped, _ = level1b.to_shell(coordinates, profile, 0.)
    assert not clipped.any()
    np.testing.assert_allclose(level1b.from_shell(latent, profile, 0.), coordinates, atol=1e-14)
    outside = level1b.from_shell(np.full((5, 3), 1e10), profile, 0.)
    assert np.all(np.linalg.norm(outside, axis=1) < 1)


def test_ages_and_single_frame_rule():
    frame = np.arange(7, 11)
    np.testing.assert_allclose(s200.elapsed_age(frame, 7, 10, True, 100.), [0., 1/3, 2/3, 1.])
    np.testing.assert_allclose(s200.elapsed_age(frame, 7, 10, False, 2*s200.DT), [0, .5, 1, 1])
    assert s200.elapsed_age(7, 7, 7, True, 100.) == 0.
    path = np.column_stack((frame, frame+3, -frame))
    ages = s200.elapsed_age(frame, 7, 10, True, 20)
    nodes = s200.sample_nodes(ages, path, 5)
    np.testing.assert_allclose(s200.interpolate_nodes(np.repeat(nodes[None], 4, 0), ages), path)


def test_zero_paths_are_in_training_affine_span():
    rng = np.random.default_rng(2)
    training = rng.normal(size=(5, 6, 5, 3))
    w = rng.normal(size=(12, len(training))) / np.sqrt(len(training)-1)
    x = s200.joint_deviations(training, w)
    b = (training-training.mean(axis=0)).reshape(len(training), -1)
    _, eig, basis = np.linalg.svd(b, full_matrices=False)
    basis = basis[eig > 1e-10]
    dx = (x-training.mean(axis=0)).reshape(len(w), -1)
    np.testing.assert_allclose(dx @ basis.T @ basis, dx, atol=1e-13)


def clock_tree():
    roots = {name: name for name in s200.ROOTS}
    names = set(roots)
    pairs = {}
    leaves = list(s200.ROOTS)
    # A larger binary tree reaches all requested stages with tied divisions.
    for generation in range(6):
        later = []
        for name in leaves:
            suffix = ("l", "r") if generation == 0 and name.startswith("AB") else ("a", "p")
            pair = tuple(name+d for d in suffix)
            names.update(pair)
            pairs[name] = pair
            later.extend(pair)
        leaves = later
    tree = s200.Tree.read({"names": sorted(names), "children": pairs})
    return tree, leaves


def test_clock_quantization_and_born_roster():
    tree, _ = clock_tree()
    clock = np.full((1, len(tree.names)), np.log(3*s200.DT))
    clock[:, tree.roots] = 16.5*s200.DT
    born, ends, marks, _ = s200.discretize_clock(tree, clock)
    assert np.array_equal(ends[0, tree.roots], np.ones(4))
    assert ((born[0] <= 0) & (ends[0] > 0)).sum() == 4
    for stage, frame in zip(s200.STAGES, marks[0], strict=True):
        assert ((born[0] <= frame) & (ends[0] > frame)).sum() >= stage
        assert ((born[0] <= frame-1) & (ends[0] > frame-1)).sum() < stage
        actual = [tree.names[i] for i in np.flatnonzero((born[0] <= frame) & (ends[0] > frame))]
        # The roots have different name lengths, so compare origin-relative generation.
        depths = {name: len(name)-len(next(r for r in s200.ROOTS if name.startswith(r))) for name in tree.names}
        assert set(actual) == {name for name, depth in depths.items() if depth == (frame-1)//3 + 1}



def test_measured_event_marks_roundtrip_every_frame():
    tree, _ = clock_tree()
    depths = np.array([len(name)-len(next(r for r in s200.ROOTS if name.startswith(r)))
                       for name in tree.names])
    divides = tree.daughters[:, 0] >= 0
    first = np.where(depths == 0, 0, 1+3*(depths-1))
    last = np.where(divides, 3*depths, 18)
    division = np.where(divides, (last+.5)*s200.DT, np.nan)
    data = s200.Embryo(None, None, first, last, None, None, None, None, None, None, division)
    measured = s200.clock_marks(tree, data)
    born, end, stages, unsupported = s200.discretize_clock(tree, measured[None, :])
    assert not unsupported.any()
    for f in range(stages[0, -1]+1):
        reconstructed = (born[0] <= f) & (end[0] > f)
        expected = (first <= f) & (last >= f)
        assert np.array_equal(reconstructed, expected)


def test_synthetic_arrangement_uses_measured_age_and_preserves_full_roster():
    tree, _ = clock_tree()
    depths = np.array([len(name)-len(next(r for r in s200.ROOTS if name.startswith(r)))
                       for name in tree.names])
    divides = tree.daughters[:, 0] >= 0
    first = np.where(depths == 0, 0, 1+3*(depths-1))
    last = np.where(divides, 3*depths, 19)
    division = np.where(divides, (last+.5)*s200.DT, np.nan)
    frames = np.arange(20)
    act = (first <= frames[:, None]) & (last >= frames[:, None])
    xyz = np.empty((*act.shape, 3))
    xyz[...] = [.2, .3, .4]
    xyz[~act] = np.nan
    data = s200.Embryo(xyz, act.astype(int), first, last, np.array([7, 10, 13, 16]),
                       np.array([0., 19*s200.DT]), np.full(2, 100.), np.zeros((2, 3)),
                       np.full((2, 3), 3.), np.ones((2, *s200.level1.DIRECTIONS.shape[:2])), division)
    model, unknown = s200.fit_arrangement(tree, {"a": data, "b": data}, ("a", "b"))
    residuals = s200.roundtrip(tree, data, model)
    assert all(np.max(e) < 1e-12 for e in residuals.values())
    components = s200.draw_components(model, 3, np.random.default_rng(2), independent=True)
    draw = s200.assemble_draw(model, unknown, components, 0.)
    products = s200.full_products(model, draw)
    assert not products["checks"].any()
    assert np.array_equal(products["stage_frames"], np.tile(data.marks, (3, 1)))

def test_unsupported_leaf_split_is_flagged():
    tree, _ = clock_tree()
    # Designate an early branch a leaf while keeping enough later branches.
    names = set(tree.names) - {name for name in tree.names if name.startswith("ABala") and name != "ABala"}
    pairs = {tree.names[i]: tuple(tree.names[j] for j in tree.daughters[i]) for i in tree.internal
             if tree.names[i] in names and all(tree.names[j] in names for j in tree.daughters[i])}
    smaller = s200.Tree.read({"names": sorted(names), "children": pairs})
    clock = np.full((1, len(smaller.names)), np.log(3*s200.DT))
    clock[:, smaller.roots] = .5*s200.DT
    _, _, _, unsupported = s200.discretize_clock(smaller, clock)
    assert unsupported[0, smaller.names.index("ABala")]


def test_shares_conserved(tree):
    shares = s200.propagated_shares(tree, np.log([[.1, .2, .3, .4]]), np.array([[.3]]))
    root = tree.names.index("ABa")
    daughters = tree.daughters[root]
    assert shares[0, daughters].sum() == pytest.approx(shares[0, root])
    others = list((set(tree.roots)-{root}) | set(daughters))
    assert shares[0, others].sum() == pytest.approx(1.)


def test_F_internal_half_spherical_and_lumen():
    labels = np.zeros((21, 21, 21), dtype=int)
    grid = np.indices(labels.shape)-10
    ball = (grid**2).sum(axis=0) <= 8**2
    labels[ball] = 2
    labels[(grid**2).sum(axis=0) <= 3**2] = 1
    lookup = {1: "E", 2: "MS"}
    fg, closed, envelope = s200.close_shell(labels, .5)
    assert s200.exposure_fractions(labels, fg, closed, envelope, lookup, {"E", "MS"})["E"] == 0
    labels[ball & (grid[2] >= 0)] = 1
    labels[ball & (grid[2] < 0)] = 2
    fg, closed, envelope = s200.close_shell(labels, .5)
    f = s200.exposure_fractions(labels, fg, closed, envelope, lookup, {"E", "MS"})["E"]
    assert .65 < f < .85
    labels[10:12, 10:12, 13:15] = 0
    fg = labels > 0
    envelope = s200.ndimage.binary_fill_holes(fg)
    lumen = s200.exposure_fractions(labels, fg, fg, envelope, lookup, {"E", "MS"})["E"]
    assert lumen < f
    assert s200.exposure_fractions(labels, fg, fg, envelope, lookup, {"Ea", "Ep", "MS"})["E"] is None


def test_persistence_broken_by_missing_or_unobserved_frame():
    assert s200.first_persistent([4, 5, 6], [.1, .1, .1], .1) == 4
    assert s200.first_persistent([4, 5, 7], [.1, .1, .1], .1) is None
    assert s200.first_persistent([4, 5, 6], [.1, np.nan, .1], .1) is None


def test_training_excludes_outer_and_inner_holdouts(tree):
    with pytest.raises(s200.Stop, match="training/held-out overlap"):
        s200.fit_arrangement(tree, {}, ("Sample04", "Sample05"), forbidden=("Sample04", "Sample07"))


def test_lock_refuses_hash_drift(tmp_path, monkeypatch):
    out = tmp_path / "output"
    out.mkdir()
    source = tmp_path / "source.py"
    source.write_text("before")
    monkeypatch.setattr(s200, "lock_payload", lambda project, out: {"hash": s200.digest(source)})
    with pytest.raises(s200.Stop, match="run lock"):
        s200.verify_lock(tmp_path, out)
    lock = out / "lock.json"
    s200.json_write(lock, s200.lock_payload(tmp_path, out), immutable=True)
    assert s200.verify_lock(tmp_path, out) == s200.digest(lock)
    with pytest.raises(FileExistsError):
        s200.json_write(lock, {}, immutable=True)
    source.write_text("after")
    with pytest.raises(s200.Stop, match="lock mismatch"):
        s200.verify_lock(tmp_path, out)
    assert json.loads(lock.read_text()) != s200.lock_payload(tmp_path, out)
