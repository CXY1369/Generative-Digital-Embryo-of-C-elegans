import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from embryo4d.mainline import exam_a_arms as arms
from embryo4d.mainline.cpm import CPM
from embryo4d.mainline.cpm_eval import (
    calibrate_crossing, comparison, contact_matrix, encode_labels, gate_rows,
    pair_distance_rms, tissue_domain, MEASURES, SCALES,
)


def test_lossless_encoding_and_wall_geometry():
    raw = np.zeros((16, 16, 16), dtype=np.int32)
    raw[5:11, 5:11, 5:8] = 31
    raw[5:11, 5:11, 8:11] = 7
    raw[7, 7, 7] = 0
    dense, original = encode_labels(raw, {7: "B", 31: "A"})
    domain = tissue_domain(raw)
    assert np.array_equal(original[dense], raw)
    assert original[dense].dtype == raw.dtype
    assert domain[7, 7, 7] and domain[2, 6, 6] and not domain[0, 0, 0]
    with pytest.raises(ValueError, match="roster"):
        encode_labels(raw, {31: "A"})


def test_contact_matrix_keeps_common_medium_and_pair_mean():
    names = ("ABa", "ABp", "EMS", "P2")
    uniform = contact_matrix(names, "uniform")
    differentiated = contact_matrix(names, "differentiated")
    assert np.array_equal(differentiated, differentiated.T)
    assert np.array_equal(differentiated[0], uniform[0])
    assert np.array_equal(np.diag(differentiated), np.zeros(5))
    assert differentiated[1, 2] < differentiated[1, 3]
    assert differentiated[1, 3] - differentiated[1, 2] == pytest.approx(.8)
    assert differentiated[1:, 1:][np.triu_indices(4, 1)].mean() == pytest.approx(1)


def test_zero_mcs_retains_every_exam_a_read():
    raw = np.zeros((14, 14, 14), dtype=np.int32)
    raw[3:11, 3:11, 3:7] = 31
    raw[3:11, 3:11, 7:11] = 7
    dictionary = {31: "ABa", 7: "EMS"}
    dense, original = encode_labels(raw, dictionary)
    cpm = CPM(dense, ndimage.binary_fill_holes(raw > 0), contact_matrix(("ABa", "EMS"), "uniform"),
              .5, 80., 3)
    returned = original[cpm.labels()]
    a, b = (arms.read_prediction(labels, dictionary, None) for labels in (raw, returned))
    score = comparison(dict(arm="uniform"), a, b, set(dictionary.values()))
    assert returned.tobytes() == raw.tobytes()
    assert score["complete"] and all(score[field] == 0 for field in MEASURES)


def test_rotation_and_translation_invariant_distance_crossing():
    a = np.array([[0., 0., 0.], [1., 0., 0.]])
    b = np.array([[2., 1., 7.], [2., 2., 7.]])
    assert pair_distance_rms(a, b) == 0.
    assert pair_distance_rms(a, b * 2) == 1.
    assert calibrate_crossing([0, 3, 10], [0., .1, .5], .3) == pytest.approx(6.5)
    assert calibrate_crossing([0, 3, 10], [0., .1, .2], .3) is None


def test_adaptive_gate_allows_contact_response_with_stable_geometry():
    base = dict(setting="base", band=4, mcs=1, n_frames=3)
    rows = []
    for comparison, arm in (("drift", "uniform"), ("drift", "differentiated"),
                            ("jitter", "uniform"), ("jitter", "differentiated"),
                            ("adhesion", "paired")):
        row = base | dict(comparison=comparison, arm=arm, complete=True, volume_ok=True)
        row.update({key: scale * .1 for key, scale in SCALES.items()})
        if arm == "differentiated" and comparison == "drift" or arm == "paired":
            row["jaccard"] = .15
        row["stable_core"] = True
        row["stable_strict"] = not (comparison == "drift" and arm == "differentiated")
        rows.append(row)
    record = gate_rows(pd.DataFrame(rows), bands=(4,)).iloc[0]
    assert record.stable
    assert not record.strict_stable
    assert record.jitter
    assert record.sensitivity
    assert record.eligible
