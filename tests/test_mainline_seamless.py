import numpy as np
import pytest

from embryo4d.mainline.seamless import fill_labels, measure_gaps, quality_rows


def test_nearest_fill_is_exact_name_sorted_and_bitwise_repeatable():
    raw = np.zeros((5, 5, 5), dtype=np.int16)
    raw[1, 2, 2] = 7
    raw[3, 2, 2] = 101
    domain = np.zeros(raw.shape, dtype=bool)
    domain[1:4, 2, 2] = True
    dictionary = {7: "Zeta", 101: "Alpha"}

    filled = fill_labels(raw, dictionary, domain, .25)
    repeated = fill_labels(raw, dict(reversed(list(dictionary.items()))), domain, .25)
    expected = raw.copy()
    expected[2, 2, 2] = 101

    assert filled.dtype == raw.dtype
    assert filled.tobytes() == repeated.tobytes() == expected.tobytes()
    assert np.count_nonzero(filled[~domain]) == 0
    qc, cells = quality_rows(raw, filled, dictionary, domain)
    assert qc["direct_faces_before"] == 0
    assert qc["direct_faces_after"] == 1
    assert qc["filled_voxels"] == 1
    assert qc["disconnected_cells_after"] == 0
    assert qc["exterior_occupied_after"] == 0
    assert {r["cell"]: r["volume_add_fraction"] for r in cells} == {"Alpha": 1., "Zeta": 0.}


def test_cutoff_respects_exact_euclidean_distances_and_nearer_label_beats_name():
    raw = np.zeros((7, 7, 7), dtype=np.int32)
    raw[1, 1, 1] = 1
    raw[4, 1, 1] = 21
    domain = np.ones(raw.shape, dtype=bool)
    dictionary = {1: "Zeta", 21: "Alpha"}

    conservative = fill_labels(raw, dictionary, domain, .25)
    diagonal = fill_labels(raw, dictionary, domain, np.sqrt(2) * .25)
    assert conservative[2, 1, 1] == 1
    assert conservative[2, 2, 1] == 0
    assert diagonal[2, 2, 1] == 1
    assert diagonal[1, 1, 3] == 0
    assert fill_labels(raw, dictionary, domain, 0).tobytes() == raw.tobytes()


def test_diagonal_equidistance_and_large_sparse_ids():
    raw = np.zeros((5, 5, 5), dtype=np.int64)
    raw[1, 1, 3] = 8
    raw[1, 3, 1] = 10_000_000_000
    dictionary = {8: "Zeta", 10_000_000_000: "Alpha"}
    filled = fill_labels(raw, dictionary, np.ones(raw.shape, dtype=bool), .4)
    assert filled[1, 2, 2] == 10_000_000_000


def test_gap_measurements_exclude_same_cell_and_crossing_wall_runs():
    raw = np.zeros((11, 6, 4), dtype=np.uint8)
    raw[[1, 3, 6, 7], 1, 1] = [1, 2, 1, 2]
    raw[[1, 3, 5], 3, 2] = [1, 1, 2]
    domain = np.ones(raw.shape, dtype=bool)
    domain[4, 3, 2] = False
    rows, qc = measure_gaps(raw, domain)
    assert {row["gap_voxels"]: row["faces"] for row in rows} == {0: 1, 1: 1, 2: 1}
    assert {row["gap_voxels"]: row["noncavity_faces"] for row in rows} == {0: 1, 1: 1, 2: 1}
    assert qc["cavity_core_components"] == 0


def test_cavity_core_separate_from_membrane_and_deep_exterior():
    raw = np.zeros((21, 21, 21), dtype=np.int32)
    raw[4:17, 4:17, 4:17] = 1
    raw[11:17, 4:17, 4:17] = 2
    raw[6:15, 6:15, 6:15] = 0
    domain = np.ones(raw.shape, dtype=bool)

    rows, qc = measure_gaps(raw, domain)
    filled = fill_labels(raw, {1: "A", 2: "B"}, domain, .5)
    assert qc["cavity_core_components"] == 1
    assert qc["largest_cavity_core_voxels"] >= 64
    assert sum(row["faces"] - row["noncavity_faces"] for row in rows) > 0
    assert filled[10, 10, 10] == 0


def test_quality_reports_disconnected_cells_and_bad_inputs_fail_clearly():
    raw = np.zeros((7, 7, 7), dtype=np.int16)
    raw[1, 1, 1] = raw[5, 5, 5] = 8
    domain = np.ones(raw.shape, dtype=bool)
    qc, cells = quality_rows(raw, raw.copy(), {8: "A"}, domain)
    assert qc["disconnected_cells_before"] == qc["disconnected_cells_after"] == 1
    assert cells[0]["components_before"] == cells[0]["components_after"] == 2
    with pytest.raises(ValueError, match="dictionary"):
        fill_labels(raw, {}, domain, .25)
    domain[1, 1, 1] = False
    with pytest.raises(ValueError, match="outside"):
        fill_labels(raw, {8: "A"}, domain, .25)
