import numpy as np
import pytest

from embryo4d.mainline.cpm import CPM, _contact_delta, _volume_delta


def fixture():
    labels = np.zeros((8, 9, 10), dtype=np.int16)
    labels[1:4, 2:7, 2:8] = 1
    labels[4:7, 2:7, 2:8] = 2
    domain = np.zeros_like(labels, dtype=bool)
    domain[1:7, 1:8, 1:9] = True
    contact = np.array([[0., 2., 2.], [2., 0., 1.], [2., 1., 0.]])
    return labels, domain, contact


def model(seed=42, **kwargs):
    return CPM(*fixture(), temperature=1., volume_strength=12., seed=seed, **kwargs)


def test_zero_step_returns_original_bytes_without_aliasing():
    raw, _, _ = fixture()
    cpm = model()
    cpm.step(0)
    current = cpm.labels()
    assert current.dtype == raw.dtype
    assert current.tobytes() == raw.tobytes()
    current[:] = 0
    assert cpm.labels().tobytes() == raw.tobytes()
    assert cpm.mcs == cpm.attempts == cpm.accepted == 0


def test_same_seed_same_trajectory_across_step_boundaries():
    a, b, other = model(), model(), model(318)
    a.step(2)
    a.step(6)
    b.step(8)
    other.step(8)
    assert a.labels().tobytes() == b.labels().tobytes()
    assert a.labels().tobytes() != other.labels().tobytes()
    assert a.accepted == b.accepted and a.accepted > 0
    assert a.mcs == b.mcs == 8


def test_shell_and_volume_counts_are_exact():
    raw, domain, _ = fixture()
    cpm = model(batch_size=7)
    cpm.step(10)
    result = cpm.labels()
    assert np.all(result[~domain] == 0)
    counts = np.bincount(result[domain], minlength=3)
    assert np.array_equal(cpm.volumes, counts)
    assert (counts[1:] > 0).all()
    assert cpm.attempts == 10 * int(domain.sum())
    assert result.dtype == raw.dtype


def test_batch_cannot_extinguish_a_cell_with_simultaneous_losses():
    raw = np.zeros((3, 3, 3), dtype=np.int8)
    raw[0, 0, 0] = raw[2, 2, 2] = 1
    full = np.ones(raw.shape, dtype=bool)
    cpm = CPM(raw, full, [[0., 100.], [100., 0.]], 0., 0., 42)
    cpm.step(20)
    assert cpm.volumes.tolist() == [26, 1]


def test_exterior_never_acts_as_a_medium_source():
    raw = np.ones((3, 4, 5), dtype=np.int8)
    cpm = CPM(raw, np.ones(raw.shape, dtype=bool), [[0., 0.], [0., 0.]], 100., 0., 4)
    cpm.step(3)
    assert cpm.labels().tobytes() == raw.tobytes()
    assert cpm.accepted == 0


def test_single_copy_delta_matches_full_hamiltonian():
    raw, domain, contact = fixture()
    old_label, new_label = 1, 2
    site = (3, 3, 3)
    adjacent = np.array([raw[2, 3, 3], raw[4, 3, 3], raw[3, 2, 3],
                         raw[3, 4, 3], raw[3, 3, 2], raw[3, 3, 4]])
    j = np.pad(contact, [(0, 1), (0, 1)])
    trials = raw.copy()
    trials[site] = new_label
    targets = np.bincount(raw[domain], minlength=3)
    volumes = targets.copy()
    volumes[1] += 3
    coefficient = np.array([0., .08, .04])

    def energy(grid, counts):
        total = np.sum(coefficient * (counts - targets)**2)
        for axis in range(3):
            left = np.take(grid, range(grid.shape[axis] - 1), axis=axis)
            right = np.take(grid, range(1, grid.shape[axis]), axis=axis)
            inside = (np.take(domain, range(domain.shape[axis] - 1), axis=axis)
                      & np.take(domain, range(1, domain.shape[axis]), axis=axis))
            total += contact[left[inside], right[inside]].sum()
        return total

    after = volumes + np.array([0, -1, 1])
    delta = _contact_delta(j, np.array([old_label]), np.array([new_label]), adjacent[:, None])
    delta += _volume_delta(coefficient, volumes - targets, np.array([old_label]), np.array([new_label]))
    assert delta[0] == pytest.approx(energy(trials, after) - energy(raw, volumes))


def test_rejects_labels_outside_shell_and_invalid_seed_or_counts():
    raw, domain, contact = fixture()
    bad = domain.copy()
    bad[1, 2, 2] = False
    with pytest.raises(ValueError, match="outside"):
        CPM(raw, bad, contact, 1., 1., 3)
    with pytest.raises(ValueError, match="seed"):
        CPM(raw, domain, contact, 1., 1., None)
    with pytest.raises(ValueError, match="steps"):
        model().step(-1)
