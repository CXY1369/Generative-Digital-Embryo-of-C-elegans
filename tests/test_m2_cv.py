"""Phase A split, data-boundary and scoring checks for the M2 CV harness."""

from dataclasses import replace
import builtins
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from embryo4d.eval import harness_m2 as harness
from embryo4d.eval.constants import DEFAULT_SEEDS, STAGES_MIN, make_sample_seeds, select_eval_frames


def _small_data(embryos, scales=None):
    stages = (0, *STAGES_MIN)
    keys_t0 = ("ABa", "ABp", "EMS", "P2")
    keys_post = ("ABal", "ABp", "EMS", "P2", "ABar")
    base_pos = np.array([[0.0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4], [1, 1, 1]])
    scale_by_embryo = scales or {embryo: 1.0 + i for i, embryo in enumerate(embryos)}
    trajectories = pd.DataFrame([
        (embryo, cell, frame, time, *pos, True)
        for embryo in embryos
        for frame, time in enumerate(stages, 1)
        for cell, pos in zip(keys_t0 if time == 0 else keys_post, base_pos * scale_by_embryo[embryo])
    ], columns=["embryo", "cell", "frame", "t_min", "ap", "lr", "dv", "in_seg"])
    cells = pd.DataFrame([
        (embryo, cell, mother, "AB", 3 if mother else 2, "fixed", birth, div, birth_frame, end_frame, end, cycle)
        for embryo in embryos for cell, mother, birth, div, birth_frame, end_frame, end, cycle in (
            ("ABa", "", -2.0, 5.0, 1, 1, "divided", 7.0),
            *((cell, "ABa", 5.0, np.nan, 2, len(stages), "recording_end", np.nan) for cell in ("ABal", "ABar")),
            *((cell, "", -2.0, np.nan, 1, len(stages), "recording_end", np.nan) for cell in ("ABp", "EMS", "P2")),
        )
    ], columns=[
        "embryo", "cell", "mother", "founder", "generation", "birth_axis", "birth_t_min", "div_t_min",
        "birth_frame", "end_frame", "end_reason", "cycle_min",
    ])
    events = pd.DataFrame([
        (embryo, "ABa", "ABal", "ABar", "lr", 1, 2, 5.0, *([0.0] * 9))
        for embryo in embryos
    ], columns=[
        "embryo", "mother", "daughter_1", "daughter_2", "letter_axis", "mother_end_frame", "birth_frame", "t_div_min",
        *(f"{p}_{a}" for p in ("mother_end", "d1_birth", "d2_birth") for a in ("ap", "lr", "dv")),
    ])
    return harness.HarnessData(
        list(embryos), trajectories, cells, events, select_eval_frames(trajectories),
        {key: dict.fromkeys(STAGES_MIN, 1.0) for key in ("r_s_centered_um", "r_s_fixed_um")},
        {embryo: pd.DataFrame({"cell1": ["ABal"], "cell2": ["ABp"], **{
            str(frame): [2.0] for frame in range(2, len(stages) + 1)
        }}) for embryo in embryos},
        {embryo: {"semi_axes_um": [100.0] * 3, "center_body_um": [0.0] * 3, "axes_body": np.eye(3).tolist()}
         for embryo in embryos},
        {}, dict(DEFAULT_SEEDS), [],
    )


def test_cv01_derived_permutation_detects_missing_swap(monkeypatch):
    from embryo4d.eval import cv_inner

    # The 17 derived inputs are Sample04 through Sample20 inclusive.
    all_embryos = [f"Sample{i:02d}" for i in range(4, 21)]
    cv_inner.derived_permutation_check(all_embryos)
    monkeypatch.setitem(cv_inner.CV_HOLDOUT, 1, ("Sample06", "Sample07", "Sample15", "Sample19"))
    with pytest.raises(ValueError, match="permutation"):
        cv_inner.derived_permutation_check(all_embryos)


def test_cv02_validates_single_and_complete_units_and_rejects_leaks():
    from embryo4d.eval.cv_inner import CV_I0, cv_units, validate_cv_report, validate_cv_units

    data = _small_data(CV_I0)
    units = cv_units()
    first = units[0]
    validate_cv_units(units, data)
    validate_cv_units([first], data)
    bad_emb = "Sample08"
    for invalid_units, invalid_data in (
        ([{**first, "train_embryos": sorted(first["train_embryos"] + first["eval_embryos"])}], data),
        ([first, first], data),
        ([first], replace(data, embryos=[*data.embryos, bad_emb])),
        ([first], replace(data, traj_df=pd.concat([data.traj_df, data.traj_df.iloc[[0]].assign(embryo=bad_emb)]))),
        ([first], replace(data, cells_df=pd.concat([data.cells_df, data.cells_df.iloc[[0]].assign(embryo=bad_emb)]))),
        ([first], replace(data, events_df=pd.concat([data.events_df, data.events_df.iloc[[0]].assign(embryo=bad_emb)]))),
        ([first], replace(data, eval_frames_df=data.eval_frames_df.assign(embryo=bad_emb))),
        ([first], replace(data, stat_by_embryo={**data.stat_by_embryo, bad_emb: pd.DataFrame()})),
        ([first], replace(data, envelopes_by_embryo={**data.envelopes_by_embryo, bad_emb: {}})),
        ([{**first, "sampling_base": first["sampling_base"] + 1}], data),
    ):
        with pytest.raises(ValueError):
            validate_cv_units(invalid_units, invalid_data)

    validate_cv_report(units)
    with pytest.raises(ValueError, match="three|1, 2, 3"):
        validate_cv_report(units[:2])
    with pytest.raises(ValueError, match="three|1, 2, 3"):
        validate_cv_report([first, first, units[2]])


def test_cv03_seeds_are_distinct_across_folds_and_streams():
    from embryo4d.eval.cv_inner import cv_seed

    streams = ("migration_train", "division_train", "sampling", "diagnostics", "bootstrap")
    assert cv_seed(2, "sampling") == 20261202 + 2003
    assert len({cv_seed(s, stream) for s, stream in itertools.product(range(1, 4), streams)}) == 15


def test_cv04_cv_evaluate_requires_exact_references_and_sample_count():
    from embryo4d.eval.cv_inner import CV_I0, cv_unit

    data = _small_data(CV_I0)
    r, l0 = harness.m1_baseline_specs()[:2]
    l0 = replace(l0, M=16)
    unit = cv_unit(1)
    assert harness.check_guard([l0], "cv_inner", "centered") == "cv_inner: I_0 only, held-out H_s never trained on"
    assert harness.check_guard([r, l0], "outer", "centered") == "outer: all specs are M1 baseline classes"
    cases = (
        ([l0], "inner", "centered", {"units": [unit]}, "units.*cv_inner"),
        ([l0], "cv_inner", "centered", {}, "units"),
        ([l0], "cv_inner", "centered", {"units": [unit], "folds": [0]}, "folds"),
        ([l0], "cv_inner", "fixed", {"units": [unit]}, "centered"),
        ([], "cv_inner", "centered", {"units": [unit]}, "L0"),
        ([replace(l0, name="L0_cv")], "cv_inner", "centered", {"units": [unit]}, "L0"),
        ([l0, replace(l0, name="other", M=8)], "cv_inner", "centered", {"units": [unit]}, "M.*16"),
        ([r, l0], "cv_inner", "centered", {"units": [unit]}, "R"),
    )
    for specs, kind, frame, kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            harness.evaluate(specs, kind, frame, data, **kwargs)


def test_cv05_restricted_loader_does_not_open_excluded_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    data = _small_data(["E1", "E2", "E3"])
    derived = tmp_path / "derived"
    envelopes = derived / "m1" / "embryo_envelope"
    envelopes.mkdir(parents=True)
    stats = tmp_path / "stats"
    config = tmp_path / "paths.yaml"
    config.write_text("fixture", encoding="utf-8")
    registration = tmp_path / "configs/registration/m1_registration.yaml"
    registration.parent.mkdir(parents=True)
    registration.write_text(yaml.safe_dump({"stages": data.rs_tables}), encoding="utf-8")
    for tag, table in (("trajectories", data.traj_df), ("cells", data.cells_df), ("events", data.events_df)):
        table.to_csv(derived / f"{tag}.csv", index=False)
    fate = derived / "sample04_fate_h.json"
    fate.write_text("unparseable", encoding="utf-8")
    for embryo in data.embryos:
        folder = stats / embryo
        folder.mkdir(parents=True)
        stat = folder / f"{embryo}_Stat.csv"
        env = envelopes / f"{embryo}.json"
        if embryo == "E3":
            stat.write_text("unparseable", encoding="utf-8")
            env.write_text("unparseable", encoding="utf-8")
        else:
            data.stat_by_embryo[embryo].to_csv(stat, index=False)
            env.write_text("{}", encoding="utf-8")
    # Keep the real data-file readers and registered-file parsing under test.
    cfg = SimpleNamespace(
        repo_root=tmp_path, config_path=config, derived_dir=derived, dataset_g_dir=stats, embryos=data.embryos,
    )
    monkeypatch.setattr(harness, "load_config", lambda _: cfg)
    forbidden = {fate, stats / "E3" / "E3_Stat.csv", envelopes / "E3.json"}
    opened = []
    calls = []

    def track(function):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                opened.append(Path(path))
            return function(path, *args, **kwargs)
        return wrapped

    def check_frames(traj, **kwargs):
        assert set(traj["embryo"]) == {"E1", "E2"}
        return select_eval_frames(traj, **kwargs)

    compute_rs_tables = harness.compute_rs_tables

    def record_recomputation(*args, **kwargs):
        calls.append("compute_rs_tables")
        return compute_rs_tables(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", track(builtins.open))
    monkeypatch.setattr(Path, "read_text", track(Path.read_text))
    monkeypatch.setattr(pd, "read_csv", track(pd.read_csv))
    monkeypatch.setattr(harness, "select_eval_frames", check_frames)
    monkeypatch.setattr(harness, "compute_rs_tables", record_recomputation)
    try:
        loaded = harness.load_harness_data(allowed_embryos=["E1", "E2"])
    finally:
        assert not forbidden.intersection(opened)
        assert calls == []
    assert loaded.embryos == ["E1", "E2"]
    assert loaded.fate_h_map == {}
    assert not forbidden.intersection(loaded.input_paths)
    for table in loaded.traj_df, loaded.cells_df, loaded.events_df:
        assert set(table["embryo"]) == {"E1", "E2"}
        assert table.index.equals(pd.RangeIndex(len(table)))
    with pytest.raises((json.JSONDecodeError, ValueError)):
        harness.load_harness_data()
    assert fate in opened


@pytest.fixture(scope="module")
def cv_data():
    from embryo4d.eval.cv_inner import CV_I0

    return harness.load_harness_data(allowed_embryos=CV_I0)


@pytest.mark.slow
def test_cv06_only_reads_registered_rs(monkeypatch):
    from embryo4d.eval.cv_inner import CV_I0

    calls = []
    original = harness.compute_rs_tables

    def wrapped(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(harness, "compute_rs_tables", wrapped)
    data = harness.load_harness_data(allowed_embryos=CV_I0)
    assert calls == []
    reg_path = next(path for path in data.input_paths if path.name == "m1_registration.yaml")
    expected = yaml.safe_load(reg_path.read_text(encoding="utf-8"))["stages"]
    for name in ("r_s_centered_um", "r_s_fixed_um"):
        assert data.rs_tables[name].keys() == set(STAGES_MIN)
        assert all(type(stage) is int for stage in data.rs_tables[name])
        assert all(data.rs_tables[name][stage].hex() == float(expected[name][stage]).hex() for stage in STAGES_MIN)


def test_cv07_context_p01_and_calibration_are_training_unit_local():
    data = _small_data(["E1", "E2", "E3", "E4"], {"E1": 2.0, "E2": 3.0, "E3": 0.25, "E4": 4.0})
    units = [
        {"fold_id": 1, "train_embryos": ["E1", "E2"], "eval_embryos": ["E3"]},
        {"fold_id": 2, "train_embryos": ["E3", "E4"], "eval_embryos": ["E1"]},
    ]
    ctx = harness._build_context(data, units, "centered", [], "cv_inner")
    assert "real_nn_p01" not in ctx
    distances = []
    for embryo in ("E1", "E2"):
        frame = data.traj_df.query("embryo == @embryo and t_min == 10")
        points = frame[["ap", "lr", "dv"]].to_numpy()
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        distances.extend(distance.min(axis=1))
    assert ctx["real_nn_p01_by_unit"][1][10] == np.percentile(distances, 1)
    traj = data.traj_df.copy()
    xyz = ["ap", "lr", "dv"]
    traj.loc[traj["embryo"] == "E3", xyz] *= 10
    events = data.events_df.copy()
    events.loc[events["embryo"] == "E3", ["d1_birth_ap", "d2_birth_ap"]] += 1000.0
    poisoned = replace(
        data, traj_df=traj, events_df=events,
        envelopes_by_embryo={**data.envelopes_by_embryo, "E3": {
            **data.envelopes_by_embryo["E3"], "semi_axes_um": [1000.0] * 3,
        }},
    )
    rerun = harness._build_context(poisoned, units, "centered", [], "cv_inner")
    assert rerun["real_nn_p01_by_unit"][1] == ctx["real_nn_p01_by_unit"][1]
    assert rerun["real_nn_p01_by_unit"][2] != ctx["real_nn_p01_by_unit"][2]
    assert rerun["p4_train_embryos_by_unit"][1] == units[0]["train_embryos"]
    assert json.dumps(rerun["p4_calib_by_unit"][1], sort_keys=True) == json.dumps(ctx["p4_calib_by_unit"][1], sort_keys=True)
    original_means, original_vars = harness._compute_train_stage_means_and_vars(
        units[0]["train_embryos"], ctx["true_stage_pos"], frame="centered",
    )
    poisoned_means, poisoned_vars = harness._compute_train_stage_means_and_vars(
        units[0]["train_embryos"], rerun["true_stage_pos"], frame="centered",
    )
    for stage, means in original_means.items():
        for cell, mean in means.items():
            np.testing.assert_array_equal(poisoned_means[stage][cell], mean)
    assert poisoned_vars == original_vars
    for embryo in units[0]["train_embryos"]:
        pd.testing.assert_frame_equal(rerun["events_by_emb"][embryo], ctx["events_by_emb"][embryo])
        assert rerun["envelopes_by_embryo"][embryo] == ctx["envelopes_by_embryo"][embryo]


@pytest.mark.slow
def test_cv08_real_per_unit_p01_matches_reference(cv_data):
    from embryo4d.eval.cv_inner import cv_units

    ctx = harness._build_context(cv_data, cv_units(), "centered", [], "cv_inner")
    expected = {
        101: {10: 6.632, 150: 2.365, 200: 1.757},
        102: {10: 5.000, 150: 2.487, 200: 1.801},
        103: {10: 5.000, 150: 2.541, 200: 1.905},
    }
    for fold_id, thresholds in expected.items():
        for stage, value in thresholds.items():
            assert ctx["real_nn_p01_by_unit"][fold_id][stage] == pytest.approx(value, abs=1e-3)


def test_cv09_unit_sampling_seed_is_shared_and_fits_exclude_holdout(monkeypatch):
    from embryo4d.eval.cv_inner import CV_I0, cv_unit

    calls = []

    class RecordingGenerator:
        def fit(self, train_tables, registration, mode, frame):
            calls.append(("fit", sorted(train_tables.trajectories["embryo"].unique())))

        def sample(self, test_inputs, M, seeds):
            calls.append(("sample", list(seeds)))
            return pd.DataFrame([
                (index, cell, time, *test_inputs.t0_state[cell if cell in test_inputs.t0_state else "ABa"])
                for index in range(M) for _, _, time, keys in test_inputs.eval_schedule for cell in keys
            ], columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"])

    unit = cv_unit(1)
    embryos = [*unit["train_embryos"], unit["eval_embryos"][0]]
    data = _small_data(sorted(embryos), dict.fromkeys(CV_I0, 1.0))
    unit["eval_embryos"] = [unit["eval_embryos"][0]]
    r = harness.m1_baseline_specs()[0]
    specs = [r, harness.GeneratorSpec("A", RecordingGenerator, M=16, seed_index=1),
             harness.GeneratorSpec("B", RecordingGenerator, M=16, seed_index=1)]
    ctx = harness._build_context(data, [unit], "centered", specs, "cv_inner")
    monkeypatch.setattr(harness, "_WORKER_CTX", ctx)
    cv = harness._run_unit(("centered", unit))
    assert [value for kind, value in calls if kind == "fit"] == [unit["train_embryos"]] * 2
    expected = make_sample_seeds(unit["sampling_base"], 0, 1, 16)
    assert [value for kind, value in calls if kind == "sample"] == [expected, expected]
    assert cv["audit"]["real_nn_p01_embryos"] == unit["train_embryos"]
    assert cv["audit"]["real_nn_p01"] == ctx["real_nn_p01_by_unit"][unit["fold_id"]]
    assert cv["m_by_gen"]["R"] == len(unit["train_embryos"])
    assert set(cv["per_embryo"][unit["eval_embryos"][0]]["A"]["secondary"]["overlap_by_stage"]) == set(STAGES_MIN)
    calls.clear()
    legacy_unit = {key: value for key, value in unit.items() if key != "sampling_base"}
    legacy_ctx = harness._build_context(data, [legacy_unit], "centered", specs, "inner")
    monkeypatch.setattr(harness, "_WORKER_CTX", legacy_ctx)
    old = harness._run_unit(("centered", legacy_unit))
    legacy = make_sample_seeds(data.seeds["sampling_base"], unit["fold_id"], 1, 16)
    assert legacy != expected
    assert [value for kind, value in calls if kind == "sample"] == [legacy, legacy]
    assert "real_nn_p01" not in old["audit"]
    assert "overlap_by_stage" not in old["per_embryo"][unit["eval_embryos"][0]]["A"]["secondary"]

    full_unit = cv_unit(1)
    full_data = _small_data(CV_I0, dict.fromkeys(CV_I0, 1.0))
    l0 = replace(harness.m1_baseline_specs()[1], M=16)
    result = harness.evaluate([l0, *specs[1:]], "cv_inner", "centered", full_data, units=[full_unit])
    assert list(result["spec_names"]) == ["R", "L0", "A", "B"]
    assert len(result["cv_inner"]["rows"]) == 4 * len(full_unit["eval_embryos"])
    assert result["units"][0]["audit"]["R_source_embryos"] == full_unit["train_embryos"]


def test_cv10_aggregation_adds_stage_metrics_and_preserves_inner_rows():
    record = {
        "rmse_by_stage": {10: 3.0, 20: 8.0, 30: 4.0}, "n_cells_by_stage": {10: 4, 20: 4, 30: 4},
        "p3_local_by_stage": {10: 0.1, 20: 0.2}, "p3_local_agg": {"macro": 0.15},
        "p3_full_agg": {"macro": 0.3}, "p4_f1_by_thr": {"1.0": {"agg": {"macro": 0.4}}},
        "secondary": {
            "overlap_lt_2um_macro": 0.5, "overlap_lt_p01_real_macro": 0.6, "envelope_oob_macro": 0.7,
            "coverage_90_macro": 0.8, "width_90_um_macro": 0.9,
            "overlap_by_stage": {10: 0.3, 20: 0.4}, "envelope_oob_by_stage": {10: 0.5, 20: 0.6},
        },
    }
    unit = {
        "fold_id": 101, "eval_embryos": ["E"],
        "per_embryo": {"E": {"G": record, "R": {**record, "rmse_by_stage": {10: 1.0, 20: 4.0, 30: 0.0}}}},
    }
    spec = harness.GeneratorSpec("G", object)
    rs = {"r_s_centered_um": {10: 2.0, 20: 4.0, 30: 4.0}}
    legacy = {
        "fold_id": 101, "embryo": "E", "generator": "G", "p1_delta_vs_R_macro": 1.0,
        "p1_delta_vs_R_by_stage": {10: 1.0, 20: 1.0, 30: 1.0},
        "p3_local_macro": 0.15, "p4_f1_1p0_macro": 0.4, "overlap_lt_2um_macro": 0.5,
        "overlap_lt_p01_real_macro": 0.6, "envelope_oob_macro": 0.7, "b1_counts": None,
        "p3_full_macro": 0.3, "coverage_90_macro": 0.8, "width_90_um_macro": 0.9,
    }
    assert harness._aggregate_inner([unit], [spec], rs, stages=(10, 20, 30)) == {"rows": [legacy]}
    row, = harness._aggregate_cv_inner([unit], [spec], rs, stages=(10, 20, 30))["rows"]
    assert {key: row[key] for key in legacy} == legacy
    for name, values in (("p3_local_by_stage", (0.1, 0.2)), ("overlap_by_stage", (0.3, 0.4)),
                         ("envelope_oob_by_stage", (0.5, 0.6))):
        assert (row[name][10], row[name][20]) == values
        assert np.isnan(row[name][30])
    del record["rmse_by_stage"][30]
    row, = harness._aggregate_cv_inner([unit], [spec], rs, stages=(10, 20, 30))["rows"]
    assert np.isnan(row["p1_delta_vs_R_by_stage"][30])
    assert row["p1_delta_vs_R_macro"] == 1.0
