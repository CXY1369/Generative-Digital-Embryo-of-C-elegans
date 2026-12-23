"""Checks for the post-hoc paper tables, using only synthetic fixtures."""

import builtins
import io

import numpy as np
import pandas as pd
import pytest

from scripts import run_paper_supplement as supplement


def test_dispersion_averages_variances_before_taking_ratio():
    x = [np.array([[0., 0.], [4., 4.]]), np.array([[0., 0.], [2., 2.]])]
    y = [np.array([[0., 0.], [2., 2.]]), np.array([[0., 0.], [6., 6.]])]
    corrected, old = supplement.dispersion_ratios(x, y)
    assert corrected == pytest.approx(np.sqrt(10 / 20))
    assert old == pytest.approx((2 + 1 / 3) / 2)
    assert corrected != pytest.approx(old)


def test_branch_gap_is_invariant_to_common_shift():
    events = np.arange(16, dtype=float).reshape(2, 8)
    gap = supplement.branch_gap(events)
    np.testing.assert_allclose(supplement.branch_gap(events + 30), gap)
    events[:, :4] += 2
    events[:, 4:] -= 1
    np.testing.assert_allclose(supplement.branch_gap(events), gap + 3)


def test_identical_shape_patterns():
    assert supplement.shape_pattern([1, 4, 2], [1, 4, 2]) == pytest.approx((1, 1, 0))


def test_real_reference_uses_only_other_folds():
    index = pd.MultiIndex.from_tuples([(1, "a"), (2, "b"), (2, "c"), (3, "d")],
                                      names=["fold", "embryo"])
    truth = pd.DataFrame({"one": [100., 1., 2., 3.]}, index=index)
    assert supplement.real_shape_reference(truth, 1)["one"] == pytest.approx(2)


@pytest.mark.parametrize("embryo", ["EMB07", "ZD_outside_open_list"])
def test_outside_open_list_fails_before_any_file_open(monkeypatch, embryo):
    def forbid_open(*args, **kwargs):
        pytest.fail("opened a file before rejecting the embryo ID")

    monkeypatch.setattr(builtins, "open", forbid_open)
    monkeypatch.setattr(io, "open", forbid_open)
    with pytest.raises(ValueError, match="open"):
        supplement.read_open_embryo(embryo)


def test_missing_daughter_is_an_error():
    positions = pd.DataFrame({"frame": [0] * 8, "cell": list("abcdefgh")})
    with pytest.raises(ValueError, match="missing.*P1"):
        supplement.event_clock(positions, {"P0": ("a", "P1")}, 1.39)


def test_asynchronous_daughters_use_later_first_appearance():
    positions = pd.DataFrame({"frame": [3] * 8 + [4, 6],
                              "cell": list("abcdefgh") + ["ABa", "ABp"]})
    times, differences = supplement.event_clock(positions, {"AB": ("ABa", "ABp")}, 1.25)
    assert times == {"AB": 3.75}
    assert differences == [("AB", "ABa", "ABp", 4, 6)]
