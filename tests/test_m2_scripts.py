"""3b-1 pure script-contract tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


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
