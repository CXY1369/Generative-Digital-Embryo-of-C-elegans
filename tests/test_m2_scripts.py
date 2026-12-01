"""3b-1 pure script-contract tests."""

from __future__ import annotations

import importlib.util
import dataclasses
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from embryo4d.models.features import CellAttrs, DivisionSamples, FrameState, MigrationSamples, TrainingSet, encode_frame
from embryo4d.models.anchor import DeviationSet
from embryo4d.models.migration import MigrationOperator

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _block(ds, p3_g=1.0, p3_c=2.0, cov=0.8, p3_full_g=99.0, p3_full_c=-99.0):
    rows = [
        {
            "embryo": f"E{i}",
            "p3_local_group": p3_g,
            "p3_local_control": p3_c,
            "p3_full_group": p3_full_g,
            "p3_full_control": p3_full_c,
            "cov90_group": cov,
        }
        for i in range(3)
    ]
    return {"D": {window: [{"embryo": f"E{i}", "W_group": d, "W_control": 0.0} for i, d in enumerate(ds)] for window in ("full", "early", "late")}, "rows": rows}


def test_m2_scripts_01_holdout_split_is_formula_based() -> None:
    module = _load("run_m2_ediv_holdout")
    names = [f"Replacement{i:02d}" for i in range(13)]
    train, holdout = module.holdout_split(names)
    expected = sorted(np.random.default_rng(module.HOLDOUT_SEED).choice(sorted(names), 2, replace=False).tolist())
    assert holdout == expected
    assert sorted(train + holdout) == sorted(names)
    assert set(train).isdisjoint(holdout)
    shuffled_train, shuffled_holdout = module.holdout_split(list(reversed(names)))
    assert (shuffled_train, shuffled_holdout) == (train, holdout)


def test_m2_scripts_02_r1_boundaries_and_summary() -> None:
    module = _load("run_m2_probe_v2")
    assert module.r1_decide(_block([0.11, 0.11, 0.0]), _block([0.0, 0.0, 0.0]), 0.77)["decision"] == "pass"
    assert module.r1_decide(_block([0.11, 0.0, 0.0]), _block([0.11, 0.11, 0.0]), 0.77)["decision"] == "pass"
    assert module.r1_decide(_block([0.4, 0.0, 0.0]), _block([0.12, 0.12, 0.12]), 0.77)["decision"] == "pass"
    assert module.r1_decide(_block([0.10, 0.10, 0.10]), _block([0.10, 0.10, 0.10]), 0.77)["decision"] == "pass"
    assert module.r1_decide(_block([0.12, 0.12, 0.12], p3_g=3.0, p3_c=3.0), _block([0.12, 0.12, 0.12], p3_g=3.0, p3_c=3.0), 0.77)["decision"] == "hard_stop"
    assert module.r1_decide(_block([0.12, 0.12, 0.12], cov=0.77), _block([0.12, 0.12, 0.12], cov=0.77), 0.77)["decision"] == "report"
    assert module.r1_decide(_block([0.0, 0.0, 0.0], cov=0.769), _block([0.0, 0.0, 0.0], cov=0.769), 0.77)["decision"] == "report"
    assert module.r1_decide(_block([0.0, 0.0, 0.0], cov=0.77), _block([0.0, 0.0, 0.0], cov=0.77), 0.77)["decision"] == "pass"
    assert module.r1_decide(
        _block([0.12, 0.12, 0.12], p3_g=1.0, p3_c=2.0, p3_full_g=-100.0, p3_full_c=100.0),
        _block([0.12, 0.12, 0.12], p3_g=1.0, p3_c=2.0, p3_full_g=100.0, p3_full_c=-100.0),
        0.77,
    )["decision"] == "report"
    assert module.r1_summarize({"c50": {"decision": "hard_stop"}, "c51": {"decision": "pass"}}) == "continue"
    assert module.r1_summarize({"c50": {"decision": "report"}, "c51": {"decision": "hard_stop"}}) == "report"
    assert module.r1_summarize({"c50": {"decision": "hard_stop"}, "c51": {"decision": "hard_stop"}}) == "back_to_division"

    late_only_1 = _block([0.0, 0.0, 0.0], p3_g=1.0, p3_c=2.0, cov=0.8)
    late_only_2 = _block([0.0, 0.0, 0.0], p3_g=1.0, p3_c=2.0, cov=0.8)
    for block in (late_only_1, late_only_2):
        block["D"]["late"] = [{"embryo": f"E{i}", "W_group": 0.12, "W_control": 0.0} for i in range(3)]
    assert module.r1_decide(late_only_1, late_only_2, 0.77)["decision"] == "report"
    assert module.r1_decide(_block([0.12, 0.12, 0.12], p3_g=2.0, p3_c=1.0), _block([0.12, 0.12, 0.12], p3_g=2.0, p3_c=1.0), 0.77)["decision"] == "hard_stop"
    assert module.r1_decide(_block([0.12, 0.12, 0.12], p3_g=1.0, p3_c=2.0, cov=0.7), _block([0.12, 0.12, 0.12], p3_g=1.0, p3_c=2.0, cov=0.7), 0.77)["decision"] == "hard_stop"


def test_m2_scripts_03_holdout_real_i0_and_tie_break() -> None:
    module = _load("run_m2_ediv_holdout")
    i0 = ["Sample05", "Sample06", "Sample07", "Sample09", "Sample10", "Sample11", "Sample12", "Sample13", "Sample14", "Sample15", "Sample16", "Sample17", "Sample19"]
    train, holdout = module.holdout_split(i0)
    assert holdout == ["Sample11", "Sample14"]
    assert set(train).isdisjoint(holdout)
    assert sorted(train + holdout) == sorted(i0)
    tied = [
        {"group": "B2", "epochs": 100, "holdout_nll": {"total": 1.0}},
        {"group": "B2", "epochs": 150, "holdout_nll": {"total": 1.0}},
        {"group": "C2", "epochs": 40, "holdout_nll": {"total": 2.0}},
        {"group": "C2", "epochs": 60, "holdout_nll": {"total": 2.0}},
    ]
    assert module.summarize(tied)["selected"] == {"AB": 100, "C": 40}


def test_m2_scripts_04_cov90_runs_only_l0_and_uses_create_run_dir(monkeypatch, tmp_path) -> None:
    module = _load("run_m2_cov90_threshold")
    captured = {}
    monkeypatch.setattr(module, "load_config", lambda config: type("Cfg", (), {"runs_dir": tmp_path, "repo_root": ROOT})())
    monkeypatch.setattr(module, "load_harness_data", lambda config: object())
    monkeypatch.setattr(module, "evaluate", lambda specs, *args, **kwargs: captured.setdefault("specs", specs) or {"units": [], "inner": {"rows": []}})
    monkeypatch.setattr(module, "compute_threshold", lambda evaluated: {"raw": 0.7})
    run_dir = tmp_path / "run_m2_cov90_threshold" / "20261128_010101"
    monkeypatch.setattr(module, "create_run_dir", lambda runs_dir, name: run_dir)
    monkeypatch.setattr(sys, "argv", ["run_m2_cov90_threshold.py"])
    module.main()
    assert [spec.name for spec in captured["specs"]] == ["L0"]
    assert json.loads((run_dir / "cov90_threshold.json").read_text()) == {"raw": 0.7}


def _threshold_evaluated(
    coverage_values: list[float] | None = None,
    envelope_values: list[float] | None = None,
    overlap_values: list[float] | None = None,
    include_l0: bool = True,
    embryos_by_fold: dict[int, list[str]] | None = None,
) -> dict:
    coverage_values = coverage_values or [0.6 + i * 0.001 for i in range(51)]
    envelope_values = envelope_values or [float(i) for i in range(51)]
    overlap_values = overlap_values or [float(100 + i) for i in range(51)]
    units = []
    rows = []
    value_index = 0
    for fold_id in range(17):
        embryos = embryos_by_fold[fold_id] if embryos_by_fold is not None else [f"E{fold_id}_{i}" for i in range(3)]
        units.append({"fold_id": fold_id, "eval_embryos": embryos, "m_by_gen": {"R": 13}})
        for embryo in embryos:
            rows.append(
                {
                    "fold_id": fold_id,
                    "embryo": embryo,
                    "generator": "R",
                    "coverage_90_macro": coverage_values[value_index],
                    "envelope_oob_macro": envelope_values[value_index],
                    "overlap_lt_p01_real_macro": overlap_values[value_index],
                }
            )
            if include_l0:
                rows.append(
                    {
                        "fold_id": fold_id,
                        "embryo": embryo,
                        "generator": "L0",
                        "coverage_90_macro": -100.0 - value_index,
                        "envelope_oob_macro": -200.0 - value_index,
                        "overlap_lt_p01_real_macro": -300.0 - value_index,
                    }
                )
            value_index += 1
    return {"units": units, "inner": {"rows": rows}}


def test_m2_scripts_t1_cov90_g2_uses_r_order_and_linear_percentiles() -> None:
    module = _load("run_m2_cov90_threshold")
    rng = np.random.default_rng(20261129)
    coverage_values = rng.permutation(np.linspace(0.56, 0.74, 51)).tolist()
    envelope_values = rng.permutation(np.linspace(1.0, 51.0, 51)).tolist()
    overlap_values = rng.permutation(np.linspace(101.0, 151.0, 51)).tolist()
    evaluated = _threshold_evaluated(coverage_values, envelope_values, overlap_values)

    result = module.compute_threshold(evaluated)

    assert result["g2_thr"] == {
        "envelope_oob_macro": float(np.percentile(envelope_values, 95, method="linear")),
        "overlap_lt_p01_real_macro": float(np.percentile(overlap_values, 95, method="linear")),
    }
    assert result["g2_values"] == [
        {
            "fold_id": row["fold_id"],
            "embryo": row["embryo"],
            "envelope_oob_macro": row["envelope_oob_macro"],
            "overlap_lt_p01_real_macro": row["overlap_lt_p01_real_macro"],
        }
        for row in evaluated["inner"]["rows"]
        if row["generator"] == "R"
    ]


def test_m2_scripts_t2_cov90_existing_fields_are_unchanged() -> None:
    module = _load("run_m2_cov90_threshold")
    reference_path = ROOT / "runs" / "run_m2_cov90_threshold" / "20261128_025844" / "cov90_threshold.json"
    reference = json.loads(reference_path.read_text())
    evaluated = _threshold_evaluated(
        [row["coverage_90_macro"] for row in reference["values"]],
        [float(i) for i in range(51)],
        [float(100 + i) for i in range(51)],
        include_l0=False,
        embryos_by_fold={
            fold_id: [row["embryo"] for row in reference["values"] if row["fold_id"] == fold_id]
            for fold_id in range(17)
        },
    )

    result = module.compute_threshold(evaluated)

    for field in ("values", "raw", "thr_cov90", "offset", "r_m", "m2_m"):
        assert result[field] == reference[field]


@pytest.mark.parametrize("field", ["envelope_oob_macro", "overlap_lt_p01_real_macro"])
@pytest.mark.parametrize("missing", [False, True])
def test_m2_scripts_t3_cov90_g2_rejects_nan_and_missing(field: str, missing: bool) -> None:
    module = _load("run_m2_cov90_threshold")
    evaluated = _threshold_evaluated()
    row = next(row for row in evaluated["inner"]["rows"] if row["generator"] == "R")
    if missing:
        del row[field]
    else:
        row[field] = np.nan

    with pytest.raises(RuntimeError, match=field):
        module.compute_threshold(evaluated)


def test_m2_scripts_t4_cov90_passes_max_workers_to_evaluate(monkeypatch, tmp_path) -> None:
    module = _load("run_m2_cov90_threshold")
    max_workers = []
    monkeypatch.setattr(module, "load_config", lambda config: type("Cfg", (), {"runs_dir": tmp_path, "repo_root": ROOT})())
    monkeypatch.setattr(module, "load_harness_data", lambda config: object())
    monkeypatch.setattr(
        module,
        "evaluate",
        lambda specs, *args, **kwargs: max_workers.append(kwargs["max_workers"]) or {"units": [], "inner": {"rows": []}},
    )
    monkeypatch.setattr(module, "compute_threshold", lambda evaluated: {"raw": 0.7})
    monkeypatch.setattr(module, "create_run_dir", lambda runs_dir, name: tmp_path / "run")
    manifest_calls = []
    monkeypatch.setattr(module, "write_manifest", lambda **kwargs: manifest_calls.append(kwargs) or tmp_path / "manifest.json")
    monkeypatch.setattr(module, "hash_paths", lambda paths, repo_root: {})
    monkeypatch.setattr(module, "get_git_info", lambda repo_root: {"commit": "test"})

    monkeypatch.setattr(sys, "argv", ["run_m2_cov90_threshold.py", "--max-workers", "4"])
    module.main()
    monkeypatch.setattr(sys, "argv", ["run_m2_cov90_threshold.py"])
    module.main()

    assert max_workers == [4, 1]
    assert [call["params"] for call in manifest_calls] == [{"max_workers": 4}, {"max_workers": 1}]


def test_m2_scripts_p1_diagnostics_use_v0_and_disjoint_train(monkeypatch) -> None:
    module = _load("run_m2_probe_v2")
    expected_train = ["Sample05", "Sample06"]
    expected_v0 = ["Sample08", "Sample18", "Sample20"]

    monkeypatch.setattr(
        module,
        "build_inner_split",
        lambda fold_id, embryos: ([], expected_train, expected_v0),
    )
    train, v0 = module._inner_train_v0_embryos(SimpleNamespace(embryos=expected_train + expected_v0))
    assert train == expected_train
    assert v0 == expected_v0
    assert set(train).isdisjoint(v0)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_scripts_p2_batched_single_step_matches_sequential(group: str) -> None:
    module = _load("run_m2_probe_v2")
    attrs = CellAttrs(
        keys=("B1",) if group == "A" else ("AB", "P1", "EMS"),
        generation=np.zeros(1 if group == "A" else 3, dtype=np.int64),
        birth_t_min=np.zeros(1 if group == "A" else 3, dtype=np.float64),
        is_t0=np.ones(1 if group == "A" else 3, dtype=bool),
    )
    state = FrameState("syn", 2, 2.78, attrs, np.arange(len(attrs.keys) * 3, dtype=np.float64).reshape(-1, 3))
    envelope_axes = np.asarray([10.0, 11.0, 12.0])
    features = encode_frame(state, group, envelope_axes)
    moving_idx = np.arange(len(attrs.keys), dtype=np.int64)

    class StubNet(torch.nn.Module):
        def forward(self, tf, extra):
            return extra[:, :3] * 0.05

    operator = MigrationOperator(group, hidden=8)
    operator.net = StubNet()
    operator.sigma_z = np.asarray([0.5, 0.4, 0.3], dtype=np.float64)
    for sample_no in range(5):
        seed = 1234 + sample_no
        got = module._sample_many_z(operator, features, moving_idx, seed, 8)
        sequential_generator = torch.Generator().manual_seed(seed)
        want = np.stack([operator.sample(features, moving_idx, sequential_generator) for _ in range(8)], axis=0)
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-6)


def test_m2_scripts_p3_persistence_pairs_by_grid_time() -> None:
    module = _load("run_m2_probe_v2")
    attrs = CellAttrs(
        keys=("AB",),
        generation=np.zeros(1, dtype=np.int64),
        birth_t_min=np.zeros(1, dtype=np.float64),
        is_t0=np.ones(1, dtype=bool),
    )
    reference = {(2, "AB"): np.zeros(3, dtype=np.float64)}
    true = [FrameState("Sample08", 2, 2 * 1.39, attrs, np.ones((1, 3)))]
    generated = [FrameState("Sample08", 0, 2 * 1.39, attrs, np.full((1, 3), 2.0))]
    tracks = module._tracks_by_grid(generated, reference)
    assert list(tracks["AB"]) == [2]
    np.testing.assert_allclose(tracks["AB"][2], np.full(3, 2.0))
    true_tracks = module._tracks_by_grid(true, reference)
    assert list(true_tracks["AB"]) == [2]


@pytest.mark.parametrize(
    ("decision", "p1_c50", "p1_c51", "p3_c50", "p3_c51", "ratio", "residual", "expected"),
    [
        ("hard_stop", 1.0, 0.5, 1.0, 1.1, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], True),
        ("hard_stop", 1.0, 0.5, 1.0, 0.9, [0.8, 1.0, 1.0], [1.3, 1.0, 1.0], True),
        ("pass", 1.0, 1.1, 1.0, 1.1, [0.8, 1.0, 1.0], [1.3, 1.0, 1.0], False),
        ("pass", 1.0, 0.5, 1.0, 0.9, [0.8, 1.0, 1.0], [1.2, 1.0, 1.0], False),
    ],
)
def test_m2_scripts_p4_contraction_label(
    decision, p1_c50, p1_c51, p3_c50, p3_c51, ratio, residual, expected
) -> None:
    module = _load("run_m2_probe_v2")
    assert module._contraction_label(
        decision, p1_c50, p1_c51, p3_c50, p3_c51, np.asarray(ratio), np.asarray(residual)
    ) is expected


def test_m2_scripts_O19_variant_and_c53_weight_routing() -> None:
    module = _load("run_m2_probe_v2")
    assert module.variant_config("c50") == {"c": 50, "multistep": False, "migration_target": "clean", "migration_input": "position", "base_c": 50, "sigma_aug_mig_um": 0.5}
    assert module.variant_config("c51")["c"] == 51
    assert module.variant_config("c53")["migration_input"] == "anchor_deviation"
    with pytest.raises(ValueError, match="unknown variant"):
        module.variant_config("bad")
    data = SimpleNamespace(embryos=("Sample05", "Sample06"))
    specs = module._block_specs(data, "c53", 1, Path("/tmp/D"), 200, 60, Path("/tmp/C50"))
    m2 = next(spec for spec in specs if spec.name.startswith("M2_B2_c53"))
    ctl = next(spec for spec in specs if spec.name.startswith("CTL_B2mig_c53"))
    assert m2.kwargs["c"] == 53 and m2.kwargs["base_c"] == 50
    assert m2.kwargs["migration_input"] == "anchor_deviation"
    assert m2.kwargs["division_weights"] == "/tmp/C50/div_B2_c50.pt"
    assert m2.kwargs["migration_weights"] == "/tmp/D/mig_B2_c53.pt"
    assert ctl.kwargs["migration_weights"] == m2.kwargs["migration_weights"]
    diagnostic = module._diagnostic_specs(data, "c53", "B2", Path("/tmp/D"), 200, 60, "all_mean", Path("/tmp/C50"))
    assert [spec.name for spec in diagnostic] == ["M2_B2_c53_all_mean"]
    persistence = module._persistence_generator(data, Path("/tmp/D"), "c53", "B2", 200, 60, Path("/tmp/C50"))
    assert persistence.c == 53 and persistence.migration_input == "anchor_deviation"
    assert persistence.division_weights == "/tmp/C50/div_B2_c50.pt"
    assert persistence.migration_weights == "/tmp/D/mig_B2_c53.pt"


def test_m2_scripts_O20_gate_preview_and_g2_stop_boundaries() -> None:
    module = _load("run_m2_probe_v2")
    rows = []
    for block in (1, 2):
        for embryo in ("E1", "E2", "E3"):
            rows.append({
                "generator": "M2_C2_c53_b%d" % block,
                "embryo": embryo,
                "seed_block": block,
                "p3_local_macro": 1.0,
                "envelope_oob_macro": 2.0,
                "overlap_lt_p01_real_macro": 3.0,
                "p3_full_macro": 4.0,
                "coverage_90_macro": 0.8,
            })
    preview = module.dev_gate_preview(rows, ["M2_C2_c53_b1", "M2_C2_c53_b2"], "L0", {"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0}, 0.8)
    assert preview["generators"]["M2_C2_c53_b1"]["G2_oob"]["mean"] == 2.0
    b2_bad = [dict(row, generator="M2_B2_c53_b1", envelope_oob_macro=2.0 + 1e-9) for row in rows[:3]]
    b2_preview = module.dev_gate_preview(
        b2_bad + rows[:3], ["M2_B2_c53_b1", "M2_C2_c53_b1"], "L0",
        {"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0}, 0.8,
    )
    assert b2_preview["generators"]["M2_B2_c53_b1"]["G2_oob"]["mean"] > 2.0
    assert module.g2_stop(
        b2_preview["generators"]["M2_C2_c53_b1"],
        {"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0},
    )["stop"] is False
    assert module.g2_stop({"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0}, {"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0})["stop"] is False
    stop = module.g2_stop({"envelope_oob_macro": 2.0 + 1e-9, "overlap_lt_p01_real_macro": 3.0}, {"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0})
    assert stop["stop"] is True and "envelope_oob_macro" in stop["reasons"][0]
    assert module.g2_stop({"envelope_oob_macro": np.nan, "overlap_lt_p01_real_macro": 3.0}, {"envelope_oob_macro": 2.0, "overlap_lt_p01_real_macro": 3.0})["stop"] is True


def test_m2_scripts_O21_diagnostic_resume_and_timeout(tmp_path) -> None:
    module = _load("run_m2_probe_v2")
    calls = []

    def fast(value):
        calls.append(value)
        return {"n": value}

    path = tmp_path / "diag.json"
    first = module.run_diagnostic_item(path, fast, (3,), commit="abc", weights_sha256={"w": "1"}, params={"x": 1}, timeout_s=2)
    assert first["result"] == {"n": 3}
    calls.clear()
    module.run_diagnostic_item(path, fast, (3,), commit="abc", weights_sha256={"w": "1"}, params={"x": 1}, timeout_s=2)
    assert calls == []

    def slow(value):
        time.sleep(value)
        return {"n": value}

    process_holder = []
    with pytest.raises(TimeoutError, match="timed out"):
        module.run_diagnostic_item(
            tmp_path / "slow.json", slow, (2,), commit="abc", weights_sha256={}, params={}, timeout_s=0.05,
            process_holder=process_holder,
        )
    assert (tmp_path / "slow.timed_out.json").is_file()
    assert len(process_holder) == 1 and not process_holder[0].is_alive()


def _field_state(frame: int, t_min: float, keys: tuple[str, ...], positions: list[list[float]], embryo: str = "e0") -> FrameState:
    n = len(keys)
    attrs = CellAttrs(keys, np.zeros(n, dtype=np.int64), np.zeros(n), np.ones(n, dtype=bool))
    return FrameState(embryo, frame, t_min, attrs, np.asarray(positions, dtype=np.float64))


def test_m2_scripts_O22_deviation_field_boundaries_and_pair_counts() -> None:
    module = _load("run_m2_probe_v2")
    n_pairs = 50
    keys = tuple(f"c{i}" for i in range(2 * n_pairs))
    positions = np.asarray([[float(i // 2) + 0.01 * (i % 2), 0.0, 0.0] for i in range(2 * n_pairs)])
    rng = np.random.default_rng(20261231)
    independent = rng.normal(size=2 * n_pairs)
    field_deviation = np.column_stack([
        np.repeat(np.arange(1.0, n_pairs + 1.0), 2),
        independent,
        rng.normal(size=2 * n_pairs),
    ])
    field_states = [
        _field_state(0, 20.0, keys, positions.tolist(), "field"),
        _field_state(1, 40.0, keys, positions.tolist(), "field"),
        _field_state(2, 50.0, keys, positions.tolist(), "field"),
    ]
    states = field_states
    anchors = {
        (state.embryo, state.frame): state.pos - field_deviation
        for state in field_states
    }

    persist_keys = ("p0", "p1")
    persist_states = [
        _field_state(0, 0.0, persist_keys, [[1, 0, 0], [2, 0, 0]], "persist"),
        _field_state(10, 1.0, persist_keys, [[2, 0, 0], [4, 0, 0]], "persist"),
        _field_state(30, 3.0, persist_keys, [[3, 0, 0], [6, 0, 0]], "persist"),
    ]
    states.extend(persist_states)
    anchors.update({
        (persist_states[0].embryo, persist_states[0].frame): np.zeros((2, 3)),
        (persist_states[1].embryo, persist_states[1].frame): np.zeros((2, 3)),
        (persist_states[2].embryo, persist_states[2].frame): np.zeros((2, 3)),
    })
    lineage_states = [
        _field_state(0, 0.0, ("AB",), [[1, 0, 0]], "lineage"),
        _field_state(1, 1.0, ("AB.a", "AB.p"), [[2, 0, 0], [2, 0, 0]], "lineage"),
        _field_state(201, 201.0, ("AB.a", "AB.p"), [[4, 0, 0], [5, 0, 0]], "lineage"),
    ]
    states.extend(lineage_states)
    anchors.update({
        (lineage_states[0].embryo, lineage_states[0].frame): np.zeros((1, 3)),
        (lineage_states[1].embryo, lineage_states[1].frame): np.zeros((2, 3)),
        (lineage_states[2].embryo, lineage_states[2].frame): np.zeros((2, 3)),
    })
    result = module.deviation_field_diagnostics(
        states,
        anchors,
        events=[
            {"embryo": "lineage", "mother": "AB", "daughter_1": "AB.a", "daughter_2": "AB.p", "t_div_min": 0.5},
            {"embryo": "lineage", "mother": "AB", "daughter_1": "AB.a", "daughter_2": "AB.p", "t_div_min": 0.5, "late_unconfirmed_2f": True},
            {"embryo": "lineage", "mother": "AB", "daughter_1": "AB.a", "daughter_2": "AB.p", "t_div_min": 200.17},
        ],
    )
    assert result["nearest_neighbor"]["10-40"]["pairs"][0] == 2 * 2 * n_pairs * 6
    assert result["nearest_neighbor"]["50-90"]["pairs"][0] == 2 * n_pairs * 6
    assert result["nearest_neighbor"]["10-40"]["value"][0] > 0.99
    assert abs(result["nearest_neighbor"]["10-40"]["value"][1]) < 0.2
    assert result["mother_to_child"]["pairs"] == 2
    assert result["mother_to_child"]["value"][0] == pytest.approx(2.0)
    assert result["persistence"]["10"]["value"][0] == pytest.approx(2.0)
    assert result["persistence"]["30"]["value"][0] == pytest.approx(3.0)
    one = _field_state(0, 40.0, ("AB",), [[1, 0, 0]])
    empty = module.deviation_field_diagnostics([one], {("e0", 0): np.zeros((1, 3))})
    assert np.isnan(empty["nearest_neighbor"]["10-40"]["value"][0])
    assert empty["nearest_neighbor"]["10-40"]["pairs"][0] == 0


def test_m2_scripts_O23_migration_v0_loss_uses_train_scales() -> None:
    module = _load("run_m2_probe_v2")
    attrs = CellAttrs(("AB", "P1"), np.zeros(2, dtype=np.int64), np.zeros(2), np.ones(2, dtype=bool))
    frames = tuple(FrameState("e0", i, float(i + 1), attrs, np.zeros((2, 3))) for i in range(2))
    migration = MigrationSamples(np.asarray([0, 1]), np.asarray([0, 1]), np.asarray([[1.0, 2.0, 3.0], [2.0, 1.0, 0.0]]))
    empty_div = DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3)))
    v0 = TrainingSet("B2", "centered", ("e0",), frames, migration, empty_div, np.asarray([9.0, 9.0, 9.0]), np.asarray([9.0, 9.0, 9.0]))
    train = dataclasses.replace(v0, envelope_axes=np.asarray([2.0, 3.0, 4.0]), sigma_z=np.asarray([0.1, 0.2, 0.3]))

    class ZeroNet(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)

    net = ZeroNet()
    got = module._migration_v0_loss(net, v0, "B2", train=train)
    evaluation = dataclasses.replace(v0, envelope_axes=train.envelope_axes.copy(), sigma_z=train.sigma_z.copy())
    _, _, moving_rows, delta, _, z = module.make_migration_batch(
        evaluation, np.arange(len(evaluation.migration.frame_idx)), "B2", 0.0, np.random.default_rng(0)
    )
    expected = float(((torch.zeros_like(delta) - (delta - z)) ** 2).mean())
    assert got == pytest.approx(expected)
    assert got != pytest.approx(module._migration_v0_loss(net, v0, "B2"))


def test_m2_scripts_O23_c53_callback_uses_deviation_train_sigma(monkeypatch) -> None:
    module = _load("run_m2_probe_v2")
    train_sigma = np.asarray([1.0, 2.0, 3.0])
    v0_sigma = np.asarray([9.0, 9.0, 9.0])
    deviation_train = DeviationSet((), np.zeros((0, 3)), np.zeros(0, dtype=bool), train_sigma, {})
    deviation_v0 = DeviationSet((), np.zeros((0, 3)), np.zeros(0, dtype=bool), v0_sigma, {})
    seen = []

    class StubOperator:
        def __init__(self, *args, **kwargs):
            self.net = object()

        def fit(self, *args, on_epoch_end=None, **kwargs):
            if on_epoch_end is not None:
                on_epoch_end(0, self.net)
            return [0.0]

    def fake_loss(net, v0, group, *, train=None, deviation=None):
        seen.append(np.asarray(deviation.sigma_z).copy())
        return 0.0

    monkeypatch.setattr(module, "MigrationOperator", StubOperator)
    monkeypatch.setattr(module, "_migration_v0_loss", fake_loss)
    module._train_c53_migration(object(), object(), "B2", deviation_train, deviation_v0, 123)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], train_sigma)


def _d_validation_fixture(module, tmp_path):
    c50 = tmp_path / "c50"
    for group in ("B2", "C2"):
        div_path, mig_path = module._weight_paths(c50, group, "c50")
        div_path.parent.mkdir(parents=True, exist_ok=True)
        div_path.write_bytes(b"division")
        mig_path.write_bytes(b"migration")
        div_path.with_suffix(".json").write_text("{}\n")
        seed = 20261130 + 10000 * module.GROUPS[group].generator_idx + 50
        mig_path.with_suffix(".json").write_text(json.dumps({"seed": seed, "sigma_z": [1, 1, 1]}) + "\n")
    precheck = tmp_path / "precheck.json"
    precheck.write_text(json.dumps({"commit": "b2ced78", "constants": {"model": "deviation", "noise": "iid", "beta_set": "window", "beta": module.D2_BETA.tolist(), "noise_std": module.D2_NOISE_STD.tolist()}, "d_decision": {"stop": False}}) + "\n")
    threshold = tmp_path / "threshold.json"
    threshold.write_text(json.dumps({"commit": "03e5307", "thr_cov90": 0.7, "g2_thr": {"envelope_oob_macro": 1.0, "overlap_lt_p01_real_macro": 2.0}}) + "\n")
    data = SimpleNamespace(embryos=("Sample05", "Sample06", "Sample07", "Sample08", "Sample18", "Sample20"))
    return c50, precheck, threshold, data


def test_m2_scripts_O24_d_startup_checks(tmp_path, monkeypatch) -> None:
    module = _load("run_m2_probe_v2")
    c50, precheck, threshold, data = _d_validation_fixture(module, tmp_path)
    monkeypatch.setattr(module, "_git_is_ancestor", lambda commit, repo: True)
    monkeypatch.setattr(module, "sha256_file", lambda path: module.EXPECTED_THR_SHA256 if Path(path) == threshold else "weight-sha")
    assert module._validate_d_inputs(None, data, c50, threshold, precheck)["thr_sha256"] == module.EXPECTED_THR_SHA256

    precheck_data = json.loads(precheck.read_text())
    precheck_data["d_decision"]["stop"] = True
    precheck.write_text(json.dumps(precheck_data))
    with pytest.raises(RuntimeError, match="d_decision.stop"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    precheck_data["d_decision"]["stop"] = False
    precheck_data["constants"]["model"] = "position"
    precheck.write_text(json.dumps(precheck_data))
    with pytest.raises(ValueError, match="deviation/iid/window"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    precheck_data["constants"]["model"] = "deviation"
    precheck_data["constants"]["noise"] = "ar1"
    precheck.write_text(json.dumps(precheck_data))
    with pytest.raises(ValueError, match="deviation/iid/window"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    precheck_data["constants"]["noise"] = "iid"
    precheck_data["constants"]["beta_set"] = "all_time"
    precheck.write_text(json.dumps(precheck_data))
    with pytest.raises(ValueError, match="deviation/iid/window"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    precheck_data["constants"]["beta_set"] = "window"
    precheck_data["constants"]["beta"][0] += 1e-6
    precheck.write_text(json.dumps(precheck_data))
    with pytest.raises(ValueError, match="beta mismatch"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    precheck_data["constants"]["beta"] = module.D2_BETA.tolist()
    precheck.write_text(json.dumps(precheck_data))
    monkeypatch.setattr(module, "_git_is_ancestor", lambda commit, repo: False if str(commit) == "b2ced78" else True)
    with pytest.raises(ValueError, match="precheck commit"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    monkeypatch.setattr(module, "_git_is_ancestor", lambda commit, repo: True)
    threshold_data = json.loads(threshold.read_text())
    del threshold_data["g2_thr"]["overlap_lt_p01_real_macro"]
    threshold.write_text(json.dumps(threshold_data))
    with pytest.raises(ValueError, match="missing or non-finite"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    threshold_data["g2_thr"]["overlap_lt_p01_real_macro"] = float("nan")
    threshold.write_text(json.dumps(threshold_data))
    with pytest.raises(ValueError, match="missing or non-finite"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    threshold_data["g2_thr"]["overlap_lt_p01_real_macro"] = 2.0
    threshold_data["commit"] = "0000000"
    threshold.write_text(json.dumps(threshold_data))
    with pytest.raises(ValueError, match="generated commit"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)
    threshold_data["commit"] = "03e5307"
    threshold.write_text(json.dumps(threshold_data))
    mig_path = module._weight_paths(c50, "B2", "c50")[1]
    mig_path.with_suffix(".json").write_text(json.dumps({"seed": 1, "sigma_z": [1, 1, 1]}))
    with pytest.raises(ValueError, match="c50 migration seed"):
        module._validate_d_inputs(None, data, c50, threshold, precheck)

    # Exercise the real run_d startup path: the rejection must happen before training/output setup.
    mig_path.with_suffix(".json").write_text(json.dumps({"seed": 20261130 + 10000 * module.GROUPS["B2"].generator_idx + 50, "sigma_z": [1, 1, 1]}))
    precheck_data["d_decision"]["stop"] = True
    precheck.write_text(json.dumps(precheck_data))
    monkeypatch.setattr(module, "load_harness_data", lambda config: data)
    monkeypatch.setattr(module, "_build_fold0_training", lambda data: pytest.fail("training reached before startup rejection"))
    with pytest.raises(RuntimeError, match="d_decision.stop"):
        module.run_d(None, tmp_path / "run_d_stop", tmp_path / "weights", c50, threshold, precheck, 1, 1)

    # Once validation passes, a scoring-window unsupervised row is still a run_d startup rejection.
    precheck_data["d_decision"]["stop"] = False
    precheck.write_text(json.dumps(precheck_data))
    attrs = CellAttrs(("AB",), np.zeros(1, dtype=np.int64), np.zeros(1), np.ones(1, dtype=bool))
    frame = FrameState("e0", 0, 200.0, attrs, np.zeros((1, 3)))
    tiny = TrainingSet(
        "B2", "centered", ("e0",), (frame,),
        MigrationSamples(np.asarray([0]), np.asarray([0]), np.zeros((1, 3))),
        DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3))),
        np.ones(3), np.ones(3),
    )
    bad_deviation = SimpleNamespace(
        supervised=np.asarray([False]), delta_d=np.zeros((1, 3)), sigma_z=np.ones(3), dropped_by_window={}
    )
    monkeypatch.setattr(module, "_build_fold0_training", lambda data: ([], [], object(), object(), tiny, tiny))
    monkeypatch.setattr(module, "CausalAnchor", SimpleNamespace(fit=lambda tables: object()))
    monkeypatch.setattr(module, "loo_causal_anchors", lambda tables: {})
    monkeypatch.setattr(module, "build_deviation_set", lambda train, sources: bad_deviation)
    with pytest.raises(RuntimeError, match="scoring window contains supervised=False"):
        module.run_d(None, tmp_path / "run_d_window", tmp_path / "weights2", c50, threshold, precheck, 1, 1)
    assert module._window_has_unsupervised(
        SimpleNamespace(frames=[FrameState("e0", 0, 200.0, CellAttrs(("AB",), np.zeros(1, dtype=np.int64), np.zeros(1), np.ones(1, dtype=bool)), np.zeros((1, 3)))], migration=MigrationSamples(np.asarray([0]), np.asarray([0]), np.zeros((1, 3)))),
        SimpleNamespace(supervised=np.asarray([False])),
    )


def test_m2_scripts_O25_and_P5_single_step_filters_rows_and_targets_cell(monkeypatch, tmp_path) -> None:
    module = _load("run_m2_probe_v2")
    attrs = CellAttrs(("AB", "P1", "EMS"), np.zeros(3, dtype=np.int64), np.zeros(3), np.ones(3, dtype=bool))
    frames = tuple(FrameState("v0", i, 200.0 if i < 2 else 201.0, attrs, np.arange(9, dtype=np.float64).reshape(3, 3)) for i in range(3))
    migration = MigrationSamples(np.asarray([0, 0, 2]), np.asarray([0, 1, 2]), np.zeros((3, 3)))
    empty_div = DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3)))
    v0 = TrainingSet("B2", "centered", ("v0",), frames, migration, empty_div, np.ones(3), np.ones(3))
    data = SimpleNamespace(
        embryos=("train", "v0"), traj_df=None, cells_df=None, events_df=None,
        envelopes_by_embryo={"train": np.ones(3), "v0": np.ones(3)},
        seeds={"b1_anonymization_base": 1},
    )
    weights = tmp_path / "weights"
    mig_path = weights / "mig_B2_c53.pt"
    mig_path.parent.mkdir()
    mig_path.write_bytes(b"x")
    mig_path.with_suffix(".json").write_text(json.dumps({"sigma_z": [1, 1, 1]}))
    seen = []

    class StubOperator:
        group = "B2"
        deviation_input = True

    monkeypatch.setattr(module, "_inner_train_v0_embryos", lambda data: (["train"], ["v0"]))
    monkeypatch.setattr(module, "build_unit_train_tables", lambda *args, **kwargs: (SimpleNamespace(), None))
    monkeypatch.setattr(module, "build_training_set", lambda tables, envelopes: v0)
    monkeypatch.setattr(module, "CausalAnchor", SimpleNamespace(fit=lambda tables: object()))
    monkeypatch.setattr(module, "centered_anchor", lambda source, state: (np.zeros_like(state.pos), np.ones(len(state.attrs.keys), dtype=bool)))
    deviation = SimpleNamespace(
        delta_d=np.asarray([[9, 0, 0], [2, 0, 0], [7, 0, 0]], dtype=np.float64),
        supervised=np.asarray([True, True, False]),
        sigma_z=np.ones(3),
    )
    monkeypatch.setattr(module, "build_deviation_set", lambda train, sources: deviation)
    monkeypatch.setattr(module, "_load_migration_operator", lambda *args, **kwargs: StubOperator())
    def sample_many(operator, feats, moving_idx, seed, n_z, anchor_cen=None):
        seen.append((moving_idx.tolist(), float(feats.x_rel[0, 0])))
        return np.zeros((n_z, len(moving_idx), 3), dtype=np.float64)
    monkeypatch.setattr(module, "_sample_many_z", sample_many)
    result = module._single_step_diagnostics(data, weights, "c53", "B2", n_samples=1, n_z=2)
    assert result["n_samples"] == 1
    assert all(indices == [1] for indices, _ in seen)


def test_m2_scripts_P5_known_response_uses_three_moving_cells_and_delta_d(monkeypatch, tmp_path) -> None:
    module = _load("run_m2_probe_v2")
    keys = ("AB", "ABa", "ABp", "EMS")
    attrs = CellAttrs(keys, np.zeros(4, dtype=np.int64), np.zeros(4), np.ones(4, dtype=bool))
    positions = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    frames = (FrameState("v0", 0, 200.0, attrs, positions),)
    migration = MigrationSamples(np.zeros(4, dtype=np.int64), np.arange(4, dtype=np.int64), np.zeros((4, 3)))
    empty_div = DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3)))
    v0 = TrainingSet("C2", "centered", ("v0",), frames, migration, empty_div, np.ones(3), np.ones(3))
    deviation = SimpleNamespace(
        delta_d=np.asarray([[9.0, 0.0, 0.0], [8.0, 0.0, 0.0], [7.0, 0.0, 0.0], [6.0, 0.0, 0.0]]),
        supervised=np.asarray([True, False, True, True]),
        sigma_z=np.ones(3),
    )
    weights = tmp_path / "weights"
    mig_path = weights / "mig_C2_c53.pt"
    mig_path.parent.mkdir()
    mig_path.write_bytes(b"x")
    mig_path.with_suffix(".json").write_text(json.dumps({"sigma_z": [1, 1, 1]}))
    seen = []

    class StubOperator:
        group = "C2"
        deviation_input = True

    monkeypatch.setattr(module, "_inner_train_v0_embryos", lambda data: (["train"], ["v0"]))
    monkeypatch.setattr(module, "build_unit_train_tables", lambda *args, **kwargs: (SimpleNamespace(), None))
    monkeypatch.setattr(module, "build_training_set", lambda tables, envelopes: v0)
    monkeypatch.setattr(module, "CausalAnchor", SimpleNamespace(fit=lambda tables: object()))
    monkeypatch.setattr(module, "centered_anchor", lambda source, state: (np.zeros_like(state.pos), np.ones(len(state.attrs.keys), dtype=bool)))
    monkeypatch.setattr(module, "build_deviation_set", lambda train, sources: deviation)
    monkeypatch.setattr(module, "_load_migration_operator", lambda *args, **kwargs: StubOperator())

    def known_response(operator, feats, moving_idx, seed, n_z, anchor_cen=None):
        del operator, seed, anchor_cen
        moving_idx = np.asarray(moving_idx, dtype=np.int64)
        x_rel = np.asarray(feats.x_rel)[moving_idx]
        values = np.zeros((n_z, len(moving_idx), 3), dtype=np.float64)
        values[:, :, 0] = -0.1 * x_rel[:, 0] / (1.0 - 1.0 / len(feats.x_rel))
        seen.append(moving_idx.tolist())
        return values

    monkeypatch.setattr(module, "_sample_many_z", known_response)
    data = SimpleNamespace(
        traj_df=None, cells_df=None, events_df=None,
        seeds={"b1_anonymization_base": 1},
        envelopes_by_embryo={"train": np.ones(3), "v0": np.ones(3)},
    )
    result = module._single_step_diagnostics(data=data, weights_dir=weights, variant="c53", group="C2", n_samples=3, n_z=2)
    assert all(indices == [0, 2, 3] for indices in seen)
    assert result["single_step"]["coverage_90"] == [0.0, 1.0, 1.0]
    np.testing.assert_allclose(result["single_step"]["true_displacement_std"], [np.std([9.0, 7.0, 6.0]), 0.0, 0.0])
    np.testing.assert_allclose(result["response_slope"]["mean"], [-0.1, 0.0, 0.0], atol=1e-3)


def test_m2_scripts_O26_c50_regression_diff_json_roundtrip() -> None:
    module = _load("run_m2_probe_v2")
    current = [
        {"embryo": "E0", "p1_delta_vs_R_by_stage": {10: 0.1, 20: 0.2}, "elapsed_seconds": 1.0},
        {"embryo": "E1", "p1_delta_vs_R_by_stage": {10: 0.3, 20: 0.4}},
    ]
    baseline = json.loads(json.dumps(current, sort_keys=True))
    assert module.c50_regression_diff(current, baseline)["diffs"] == []

    changed = json.loads(json.dumps(current, sort_keys=True))
    changed[0]["p1_delta_vs_R_by_stage"]["10"] = 0.1000001
    changed_result = module.c50_regression_diff(changed, baseline)
    assert len(changed_result["diffs"]) == 1
    assert "p1_delta_vs_R_by_stage" in changed_result["diffs"][0][0]
    assert "10" in changed_result["diffs"][0][0]

    added = json.loads(json.dumps(current, sort_keys=True))
    added[0]["new_metric"] = 3
    added_result = module.c50_regression_diff(added, baseline)
    assert added_result["diffs"] == []
    assert "rows[0].new_metric" in added_result["new_fields"]

    removed = json.loads(json.dumps(current, sort_keys=True))
    removed[0].pop("embryo")
    removed_result = module.c50_regression_diff(removed, current)
    assert len(removed_result["diffs"]) == 1
    assert removed_result["diffs"][0][0] == "rows[0].embryo"

    shorter = current[:1]
    assert module.c50_regression_diff(shorter, baseline)["diffs"][0][0] == "rows.length"


@pytest.mark.parametrize(
    "samples,old_progress,expected",
    [(12, False, 10), (None, False, None), (0, False, 0), (None, True, None)],
    ids=["twelve", "before-initial", "after-initial", "stale"],
)
def test_m2_scripts_diagnostic_timeout_reads_persisted_progress(
    tmp_path, monkeypatch, samples, old_progress, expected,
) -> None:
    module = _load("run_m2_probe_v2")
    ctx = mp.get_context("fork")
    at_block = ctx.Event()
    release = ctx.Event()

    def blocked(*, progress):
        if samples is not None:
            progress.start(100)
            for _ in range(samples):
                progress.advance()
        at_block.set()
        release.wait()

    def process_at_block(*args, **kwargs):
        process = ctx.Process(*args, **kwargs)
        join = process.join

        def synchronized_join(timeout=None):
            if timeout is None:
                return join()
            if not at_block.wait(5):
                process.terminate()
                join()
                pytest.fail("diagnostic child never reached the requested checkpoint")
            return join(timeout=0)

        process.join = synchronized_join
        return process

    monkeypatch.setattr(module.mp, "get_context", lambda method: SimpleNamespace(Process=process_at_block))
    path = tmp_path / "blocked.json"
    if old_progress:
        path.with_suffix(".progress.json").write_text('{"completed_samples": 90, "n_samples": 100}')
    processes = []
    with pytest.raises(TimeoutError, match="diagnostic timed out"):
        module.run_diagnostic_item(
            path, blocked, (), commit="abc", weights_sha256={}, params={"n_samples": 100},
            track_progress=True, process_holder=processes,
        )
    saved = json.loads(path.with_suffix(".timed_out.json").read_text())
    assert saved["completed_samples"] == expected
    assert saved["actual_n_samples"] == (100 if samples is not None else None)
    assert saved["elapsed_seconds"] >= 0
    assert len(saved["loadavg_start"]) == len(saved["loadavg_end"]) == 3
    assert not processes[0].is_alive()


def test_m2_scripts_diagnostic_records_a_large_result_and_final_progress(tmp_path) -> None:
    module = _load("run_m2_probe_v2")

    def sample(*, progress):
        progress.start(12)
        for _ in range(12):
            progress.advance()
        return "x" * 200_000

    path = tmp_path / "large.json"
    result = module.run_diagnostic_item(
        path, sample, (), commit="abc", weights_sha256={}, params={"n_samples": 12},
        track_progress=True, timeout_s=5,
    )
    assert result["result"] == "x" * 200_000
    assert result["completed_samples"] == result["actual_n_samples"] == 12
    assert result["elapsed_seconds"] >= 0
    assert len(result["loadavg_start"]) == len(result["loadavg_end"]) == 3
    assert json.loads(path.with_suffix(".progress.json").read_text()) == {
        "completed_samples": 12, "n_samples": 12,
    }


def test_m2_scripts_O27_run_d_dispatches_all_diagnostics(tmp_path, monkeypatch) -> None:
    module = _load("run_m2_probe_v2")
    monkeypatch.chdir(tmp_path)
    weights, c50_weights, output = (tmp_path / name for name in ("c53", "c50", "result"))
    weights.mkdir()
    c50_weights.mkdir()
    thr_file, precheck_file = (tmp_path / name for name in ("threshold.json", "precheck.json"))
    for path in (thr_file, precheck_file):
        path.write_text("{}")
    context = {
        "commit": "synthetic-head", "precheck_sha256": module.sha256_file(precheck_file),
        "thr_sha256": module.sha256_file(thr_file), "c50": {},
        "thr": {"thr_cov90": 0.7, "g2_thr": {"envelope_oob_macro": 0.1, "overlap_lt_p01_real_macro": 0.1}},
    }
    for group, seed in (("B2", 20351183), ("C2", 20371183)):
        for path in (weights / f"mig_{group}_c53.pt", c50_weights / f"mig_{group}_c50.pt",
                     c50_weights / f"div_{group}_c50.pt"):
            path.write_text(path.name)
            path.with_suffix(".json").write_text(json.dumps({"seed": seed, "sigma_z": [1, 1, 1]}))
        context["c50"][group] = {
            "migration": str(c50_weights / f"mig_{group}_c50.pt"),
            "migration_metadata": {"sigma_z": [1, 1, 1]},
        }
    empty = pd.DataFrame({"embryo": pd.Series(dtype=str), "stage_min": [], "frame": [], "t_min": []})
    bundle = SimpleNamespace(
        embryos=["train", "val"], envelopes_by_embryo={"train": [1, 1, 1], "val": [1, 1, 1]},
        traj_df=empty, cells_df=empty, events_df=empty, eval_frames_df=empty,
        seeds={"sampling_base": 10, "b1_anonymization_base": 20}, rs_tables={"r_s_centered_um": {}},
    )
    monkeypatch.setattr(module, "load_harness_data", lambda config: bundle)
    monkeypatch.setattr(module, "_validate_d_inputs", lambda *args: context)
    training = SimpleNamespace(frames=[], migration=SimpleNamespace(frame_idx=[]))
    monkeypatch.setattr(module, "_build_fold0_training", lambda data: (["train"], ["val"], None, None, training, training))
    monkeypatch.setattr(module, "_inner_train_v0_embryos", lambda data: (["train"], ["val"]))
    monkeypatch.setattr(module, "CausalAnchor", SimpleNamespace(fit=lambda tables: object()))
    monkeypatch.setattr(module, "loo_causal_anchors", lambda tables: {})
    monkeypatch.setattr(module, "build_deviation_set", lambda *args: SimpleNamespace(supervised=[]))
    monkeypatch.setattr(module, "_load_migration_operator", lambda *args: SimpleNamespace(net=object()))
    monkeypatch.setattr(module, "_migration_v0_loss", lambda *args, **kwargs: 0.25)

    class InlineBlockPool:
        def __init__(self, max_workers):
            assert max_workers == 4

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def map(self, fn, args):
            return map(fn, args)

    def block(args):
        _, variant, number, *_ = args
        names = ["R", "L0", "L2"]
        for group in ("B2", "C2"):
            names += [f"M2_{group}_{variant}_b{number}", f"CTL_{group}mig_{variant}_b{number}"]
        return variant, number, {"inner": {"rows": [
            dict(generator=name, embryo="val", p1_delta_vs_R_by_stage={i: 0.0 for i in range(10, 210, 10)},
                 p3_local_macro=0.5, p3_full_macro=0.5, width_90_um_macro=1,
                 coverage_90_macro=0.8, envelope_oob_macro=0.05, overlap_lt_p01_real_macro=0.2)
            for name in names
        ]}}

    monkeypatch.setattr(module, "ProcessPoolExecutor", InlineBlockPool)
    monkeypatch.setattr(module, "_evaluate_block_task", block)

    def single(data, weights_dir, variant, group, n_samples=400, n_z=64, c50_weights_dir=None, progress=None):
        assert (output / "d_pre_diag.json").is_file()
        if progress is not None:
            progress.start(n_samples)
            for _ in range(n_samples):
                progress.advance()
        return dict(variant=variant, group=group, weights=str(weights_dir), c50=str(c50_weights_dir),
                    n_samples=n_samples, n_z=n_z)

    def evaluate(specs, split, frame, data, *, folds, max_workers):
        assert (split, frame, folds, max_workers) == ("inner", "centered", [0], 1)
        spec, = specs
        generator = spec.cls(**spec.kwargs)
        for seed in range(spec.M):
            generator.rollout_trajectory(None, seed)
        return {"units": [], "inner": {"rows": [dict(generator=spec.name, M=spec.M, **spec.kwargs)]}}

    def generator(data, weights_dir, variant, group, ediv_ab, ediv_c, c50_weights_dir):
        path = output / f"{variant}_{group}_generator_args.json"
        path.write_text(json.dumps([str(weights_dir), variant, group, ediv_ab, ediv_c, str(c50_weights_dir)]))
        return SimpleNamespace(fit=lambda *args: None, rollout_trajectory=lambda *args: [])

    monkeypatch.setattr(module, "_single_step_diagnostics", single)
    monkeypatch.setattr(module.M2Generator, "rollout_trajectory", lambda *args: [])
    monkeypatch.setattr(module, "evaluate", evaluate)
    monkeypatch.setattr(module, "_persistence_generator", generator)
    monkeypatch.setattr(module, "build_unit_train_tables", lambda *args: (None, None))
    monkeypatch.setattr(module, "build_training_set", lambda *args: training)
    monkeypatch.setattr(module, "build_b2_test_inputs", lambda *args, **kwargs: None)

    result = module.run_d(None, output, weights, c50_weights, thr_file, precheck_file, 200, 60)
    diagnostics = result["diagnostics"]
    expected_names = []
    for variant in ("c50", "c53"):
        for group, n_samples in (("B2", 400), ("C2", 100)):
            name = f"{variant}_{group}_single_step"
            expected_names.append(name)
            label, actual = diagnostics[name]["result"]
            assert label == f"{variant}_{group}"
            assert actual == dict(variant=variant, group=group, weights=str(weights), c50=str(c50_weights),
                                  n_samples=n_samples, n_z=64)
    for variant, mode in (("c50", "all_mean"), ("c53", "all_mean"), ("c53", "migration_mean"), ("c53", "no_delta_g2_5")):
        for group in ("B2", "C2"):
            name = f"{variant}_{group}_{mode}"
            expected_names.append(name)
            label, actual = diagnostics[name]["result"]
            row, = actual["rows"]
            assert label == name
            assert (row["c"], row["group"], row["sampling_mode"], row["M"]) == (int(variant[1:]), group, mode, 32)
            assert row["division_weights"] == str(c50_weights / f"div_{group}_c50.pt")
            assert row["migration_weights"] == str((weights if variant == "c53" else c50_weights) / f"mig_{group}_{variant}.pt")
    for group in ("B2", "C2"):
        name = f"c53_{group}_deviation_field"
        expected_names.append(name)
        label, actual = diagnostics[name]["result"]
        assert label == f"c53_{group}"
        assert actual["val"]["n_samples"] == len(actual["val"]["generated"]) == 32
        assert json.loads((output / f"{label}_generator_args.json").read_text()) == [
            str(weights), "c53", group, 200, 60, str(c50_weights),
        ]
    assert list(diagnostics) == expected_names
    for record in diagnostics.values():
        assert record["completed_samples"] == record["actual_n_samples"] == record["params"]["n_samples"]
    pre_diag = json.loads((output / "d_pre_diag.json").read_text())
    assert pre_diag["c50_v0_baseline"] == {"B2": 0.25, "C2": 0.25}
    assert pre_diag["g2_stop"]["stop"] is True
    raw = json.loads((output / "blocks_raw.json").read_text())
    assert set(raw) == {"c50_block1", "c50_block2", "c53_block1", "c53_block2", "_meta"}
    assert raw["_meta"]["commit"] == context["commit"]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["extra"]["status"] == "completed"
    assert manifest["outputs"]["d_pre_diag.json"] == module.sha256_file(output / "d_pre_diag.json")
