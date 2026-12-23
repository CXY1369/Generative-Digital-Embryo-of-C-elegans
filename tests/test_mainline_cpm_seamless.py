from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from embryo4d.mainline import cpm_seamless as model
from embryo4d.mainline.exam_a_arms import Prediction


def test_distance_quantile_weights_frames_equally_and_keeps_deep_core():
    rows = pd.DataFrame([("x", 1, 1, 1000), ("y", 1, 1, 1), ("y", 1, 3, 9)],
                        columns=["embryo", "frame", "gap_voxels", "noncavity_faces"])
    chosen = model.select_distance(rows)
    assert chosen["q95_gap_voxels"] == 3
    assert chosen["primary_um"] == .5
    assert chosen["measured_coverage"] == pytest.approx(1.)
    assert model.select_distance(rows.assign(gap_voxels=7))["primary_um"] == .5


def test_one_timing_rule_for_all_arms_and_repeated_seed_priority():
    runs = model.tasks_for("baseline", .25)
    repeats = model.tasks_for("repeat", .25)
    sensitivity = model.tasks_for("parameters", .25)
    d_sensitivity = model.tasks_for("distance", .25)
    assert (len(runs), len(repeats), len(sensitivity), len(d_sensitivity)) == (6, 1, 24, 12)
    assert {r.checkpoints[-1] for r in runs + repeats} == {3000}
    assert {r.checkpoints[-1] for r in sensitivity + d_sensitivity} == {300}
    assert {r.distance_um for r in d_sensitivity} == {.125, .375}


def test_new_scales_are_used_for_gate_without_altering_absolute_loss():
    a = Prediction({"A", "B"}, {("A", "B"): 3.}, {
        n: dict(volume=10., sphericity=.8, elongation=1.) for n in ("A","B")})
    b = Prediction({"A", "B"}, {("A", "B"): 4.}, a.geometry)
    key = dict(arm="uniform")
    scales = dict.fromkeys(model.MEASURES, .5)
    scores = model.compare(key, a, b, {"A","B"}, scales)
    assert scores["jaccard"] == .25
    assert scores["jaccard_times"] == .5
    assert scores["stable_core"]
    assert not model.compare(key, a, b, {"A","B"}, scales | dict(jaccard=.2))["stable_core"]


def test_anchor_crossing_uses_empirical_bracket_and_censors():
    curves = pd.DataFrame([(name, seed, mcs, displacement) for name in "abc"
                           for seed in (1,2,3) for mcs, displacement in ((100,.4),(300,1.2))],
                          columns=["embryo","seed","mcs","rms_um"])
    curve, facts = model.motion_anchor(curves, anchor=.8)
    assert facts["crossing_mcs"] == pytest.approx(200)
    assert curve.iloc[0]["mcs"] == 0
    _, missing = model.motion_anchor(curves, anchor=1.5)
    assert missing["crossing_mcs"] is None and missing["status"] == "right_censored"


def test_anchor_does_not_cross_with_an_incomplete_seed_group():
    curves = pd.DataFrame([(name, seed, mcs, displacement) for name in "abc"
                           for seed in (1,2,3) for mcs, displacement in ((100,.4),(300,1.2))
                           if not (name == "c" and seed == 3 and mcs == 300)],
                          columns=["embryo","seed","mcs","rms_um"])
    _, facts = model.motion_anchor(curves, anchor=.8)
    assert facts["status"] == "right_censored" and facts["last_supported_mcs"] == 100


def test_seamless_round_trip_keeps_zero_mcs_and_repeat_hashes():
    raw = np.zeros((16, 17, 17), dtype=np.int32)
    raw[3:12, 3:13, 3:7] = 12
    raw[3:12, 3:13, 8:12] = 8
    dictionary = {12: "ABa", 8: "P2"}
    case = dict(embryo="fixture", band=4, frame=1, n_cells=2)
    scales = dict.fromkeys(model.MEASURES, 1.)
    task = replace(model.tasks_for("repeat", .5)[0], checkpoints=(1, 3))
    baseline = model.case_evidence(raw, dictionary, case, "baseline", (task,), scales, perf_counter()+10)
    assert baseline["zero"][0]["byte_equal"] and all(baseline["zero"][0][m] == 0 for m in model.MEASURES)
    prior = {r["mcs"]: r for r in baseline["timing"]}
    repeat = model.case_evidence(raw, dictionary, case, "repeat", (task,), scales, perf_counter()+10, prior)
    assert len(repeat["repeat"]) == 2
    assert all(r["byte_equal"] and r["counters_equal"] and r["baseline_equal"] for r in repeat["repeat"])
