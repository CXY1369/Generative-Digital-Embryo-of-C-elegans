"""3b-1 pure script-contract tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embryo4d.models.features import CellAttrs, FrameState, encode_frame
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
