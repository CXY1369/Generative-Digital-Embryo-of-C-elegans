import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.mainline.exam_a_arms import Prediction
from embryo4d.mainline.r2_phase1 import compare_reads, cohort_scales, local_to_body, body_to_local
from embryo4d.mainline.r2_solver import compare_nodes, write_input


def test_body_transform_preserves_meters_and_outward_winding():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]) * 1e-6
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    mesh = SimpleNamespace(vertices=vertices, faces=faces)
    transform = dict(origin_um=(3., 4., 5.), rotation_seg_to_body=np.diag([-1., 1., 1.]))
    v, f = local_to_body(mesh, transform)
    assert v[0] == pytest.approx([3e-6, -4e-6, -5e-6])
    assert np.array_equal(f, faces[:, ::-1])
    back, winding = body_to_local(v, f, transform)
    assert np.allclose(back, vertices, atol=1e-20)
    assert np.array_equal(winding, faces)


def test_vtk_names_and_legacy_polyhedra():
    vertices = np.array([[0., 0., 0.], [1e-6, 0., 0.], [0., 1e-6, 0.], [0., 0., 1e-6]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    out = io.StringIO()
    assert write_input(out, {"Z": (vertices, faces), "A": (vertices, faces)}) == ("A", "Z")
    vtk = out.getvalue()
    assert "POINTS 8 double" in vtk
    assert "CELLS 2 36\n17 4 3 0 2 1" in vtk
    assert "\n17 4 3 4 6 5" in vtk
    assert "CELL_TYPES 2\n42\n42\n" in vtk
    assert vtk.endswith("cell_type_id 1 2 int\n0 0\n")


def test_repeat_comparison_distinguishes_exact_bits_and_point_sets():
    vertices = np.array([[0., 0., 0.], [1e-6, 0., 0.], [0., 1e-6, 0.]])
    faces = np.array([[0, 1, 2]])
    a = {"A": (vertices, faces)}
    assert compare_nodes(a, a)[0]["bitwise_equal"]
    negative_zero = vertices.copy()
    negative_zero[0, 0] = -0.
    row, _ = compare_nodes(a, {"A": (negative_zero, faces)})
    assert not row["bitwise_equal"]
    assert row["index_max_um"] == 0
    row, _ = compare_nodes(a, {"A": (vertices[1:], faces)})
    assert not row["same_counts"]
    assert row["nearest_max_um"] == pytest.approx(1.)


def test_loss_thresholds_pairs_and_counts_missing_volume():
    a = Prediction({"A", "B", "C"}, {("A", "B"): 2., ("A", "C"): 1.9},
                   {c: dict(volume=10., sphericity=.8, elongation=2.) for c in "ABC"})
    b = Prediction({"A", "B"}, {("A", "B"): 4.},
                   {c: dict(volume=9., sphericity=.7, elongation=2.2) for c in "AB"})
    row, cells, edges = compare_reads(a, b, set("ABC"))
    assert row["jaccard"] == pytest.approx(.5)
    assert row["neighbor_tv"] == 0
    assert row["volume_relative"] == pytest.approx(.4)
    assert row["n_common"] == 2
    assert {c["cell"]: c["volume_absolute_relative"] for c in cells} == pytest.approx(
        {"A": .1, "B": .1, "C": 1.})
    assert edges[0]["area_reference_um2"] == 2.


def test_scales_weight_embryos_equally_and_take_larger_direction():
    refs = pd.DataFrame([
        ("a", -1, "jaccard", .1), ("a", -1, "jaccard", .2), ("a", -1, "jaccard", .3),
        ("b", -1, "jaccard", .4), ("a", 1, "jaccard", .1), ("b", 1, "jaccard", .2),
        ("a", 1, "elongation", 1.),
    ], columns=["embryo", "direction", "metric", "value"])
    scales, details = cohort_scales(refs, minimum=2)
    assert scales["jaccard"] == pytest.approx(.3)
    assert "elongation" not in scales
    assert {d["n_embryos"] for d in details if d["metric"] == "jaccard"} == {2}
