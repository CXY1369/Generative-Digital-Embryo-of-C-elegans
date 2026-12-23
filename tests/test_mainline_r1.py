from types import SimpleNamespace

import numpy as np
import pytest

from embryo4d.eval.three_arm_driver import Schedule
from embryo4d.mainline import contacts, r1
from embryo4d.models import three_arm
from embryo4d.viz import glb


def test_contact_area_uses_faces_and_optional_single_gap():
    grid = np.array([[[1, 1], [2, 2], [0, 0], [3, 3]]])
    names = {1: "C", 2: "AB", 3: "P2"}
    assert contacts.named_areas(grid, names, 0.5) == {("AB", "C"): 0.5}
    assert contacts.named_areas(grid, names, 0.5, bridge=True) == {
        ("AB", "C"): 0.5, ("AB", "P2"): 0.5,
    }


def test_event_descriptions_exclude_dividers_and_track_each_direction():
    old = {("A", "B"): 2., ("A", "M"): 10., ("B", "C"): 1.}
    new = {("A", "B"): 1., ("A", "C"): 2., ("A", "M1"): 4.}
    result = contacts.describe_transition(old, new, {"A", "B", "C", "M"},
                                          {"A", "B", "C", "M1", "M2"}, 2.)
    assert result == {
        "surviving_cells": 3, "candidate_pairs": 3, "possible_gains": 2, "possible_losses": 1,
        "gains": [("A", "C")], "losses": [("A", "B")],
    }


def test_shell_projection_moves_only_outside_sites():
    mask = np.ones((3, 3, 3), dtype=bool)
    transform = dict(rotation_seg_to_body=np.eye(3), origin_um=np.zeros(3))
    shell = r1.FixedShell(mask, transform)
    sites = np.array([[0.25, 0.5, 0.5], [12., 1., 1.]])
    np.testing.assert_array_equal(shell.project(sites), [[.25, .5, .5], [2., 1., 1.]])
    np.testing.assert_array_equal(sites[1], [12, 1, 1])


def test_pair_runs_identical_model_with_only_the_force_switch():
    generator = SimpleNamespace(_get_vel=lambda *_: np.zeros(3))
    fit = three_arm.SharedFit((), generator, {}, np.array([0, 10]), np.ones(2), np.full(2, 2.),
                              np.full(3, 20.), 0.1, 0., {})
    shell = r1.FixedShell(np.ones((5, 5, 5), dtype=bool),
                          dict(rotation_seg_to_body=np.eye(3), origin_um=np.zeros(3)))
    start = np.array([[2, 2., 2], [2, 3., 2]])
    sched = Schedule("Sample05", 1, 2, ("AB", "P1"), start, {}, {1: ("AB", "P1"), 2: ("AB", "P1")})
    pair = r1.predict_pair(fit, shell, sched)
    np.testing.assert_array_equal(pair["force_on"][1], pair["force_off"][1])
    np.testing.assert_array_equal(pair["force_off"][2], start)
    assert np.linalg.norm(pair["force_on"][2][0] - pair["force_on"][2][1]) > 1.


def test_partition_reports_feasibility_and_can_export_a_mesh(tmp_path):
    mask = np.ones((9, 7, 7), dtype=bool)
    shell = r1.FixedShell(mask, dict(rotation_seg_to_body=np.eye(3), origin_um=np.zeros(3)))
    names = ("AB", "P1")
    grid, diag = r1.partition(shell, names, np.array([[2, 3, 3], [6, 3, 3]]),
                              {"AB": 27., "P1": 27.}, {"AB": 1, "P1": 2})
    assert diag["status"] == "converged"
    assert set(np.unique(grid)) == {0, 1, 2}
    info = r1.export_mesh(tmp_path, "force_on", 1, grid, {1: "AB", 2: "P1"}, 1., shell.transform)
    document, binary = glb.read_glb(tmp_path / info["glb"])
    assert binary and [node["name"] for node in document["nodes"]] == list(names)
    assert document["asset"]["extras"]["disclaimer"] == r1.DISCLAIMER


def test_output_scope_does_not_allow_replacement_or_symlink(tmp_path):
    from embryo4d.mainline.output import new_output

    out = new_output(tmp_path, "scale")
    assert out == tmp_path / "runs/mainline_dev/scale"
    with pytest.raises(FileExistsError):
        new_output(tmp_path, "scale")
    (out.parent / "r1").symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        new_output(tmp_path, "r1")
