"""D1--D3 tests for causal anchors and deviation targets."""

from __future__ import annotations

import dataclasses
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from embryo4d.baselines.base import TrainTables
from embryo4d.baselines.l0 import L0Generator, resolve_phase
from embryo4d.eval.harness_m2 import build_inner_split, build_unit_train_tables, load_harness_data
from embryo4d.models.anchor import (
    CausalAnchor,
    DeviationSet,
    build_deviation_set,
    centered_anchor,
    loo_causal_anchors,
    subset_train_tables,
)
from embryo4d.models.features import CellAttrs, DivisionSamples, FrameState, MigrationSamples, TrainingSet, build_training_set


def _real_anchor_bundle():
    data = load_harness_data()
    _, embryos, _ = build_inner_split(0, data.embryos)
    tables, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_tables, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, ["Sample08"], 0, "centered", data.seeds["b1_anonymization_base"]
    )
    return data, tables, build_training_set(tables, {e: data.envelopes_by_embryo[e] for e in embryos}), build_training_set(v0_tables, {"Sample08": data.envelopes_by_embryo["Sample08"]})


def test_m2_anchor_D1_causal_phase_centering_and_state_independence() -> None:
    data, tables, train, v0_train = _real_anchor_bundle()
    source = CausalAnchor.fit(tables)
    rng = np.random.default_rng(20261129)
    choices = rng.choice(len(train.frames), size=50, replace=False)
    for frame_idx in choices:
        state = train.frames[int(frame_idx)]
        raw, in_table = source.raw(state)
        for cell_idx in rng.choice(len(state.attrs.keys), size=min(3, len(state.attrs.keys)), replace=False):
            key = str(state.attrs.keys[int(cell_idx)])
            row = tables.cells[(tables.cells.embryo.astype(str) == state.embryo) & (tables.cells.cell.astype(str) == key)].iloc[0]
            info = source.l0
            parsed = __import__("embryo4d.events.lineage", fromlist=["parse_cell_name"]).parse_cell_name(key)
            phi = resolve_phase(
                state.t_min,
                0.0 if state.attrs.is_t0[int(cell_idx)] else state.attrs.birth_t_min[int(cell_idx)],
                np.nan,
                key,
                parsed.founder,
                int(state.attrs.generation[int(cell_idx)]),
                info.cell_km, info.fg_km, info.cell_obs_dur, info.gen_obs_dur, info.dt_min,
            )
            expected, _ = info._lookup_mu_chol_at_phi(key, phi, parsed.founder, int(state.attrs.generation[int(cell_idx)]))
            np.testing.assert_array_equal(raw[int(cell_idx)], expected)
            assert bool(in_table[int(cell_idx)]) == (key in info.cell_mu)
            del row
        centered, _ = centered_anchor(source, state)
        np.testing.assert_allclose(centered.sum(axis=0), 0.0, atol=1e-9)
        altered = replace(state, pos=state.pos + rng.normal(size=state.pos.shape))
        np.testing.assert_array_equal(source.raw(state)[0], source.raw(altered)[0])

    # Fixed t0 counterexample: state attrs deliberately retain the negative cell-table birth times.
    sample07 = train.frames[next(i for i, s in enumerate(train.frames) if s.embryo == "Sample07" and np.isclose(s.t_min, 0.0))]
    births = np.asarray([
        float(tables.cells[(tables.cells.embryo.astype(str) == "Sample07") & (tables.cells.cell.astype(str) == key)].iloc[0].birth_t_min)
        for key in sample07.attrs.keys
    ])
    altered_attrs = CellAttrs(sample07.attrs.keys, sample07.attrs.generation, births, sample07.attrs.is_t0)
    altered = replace(sample07, attrs=altered_attrs)
    got, _ = source.raw(altered)
    wrong = []
    for key, birth, generation in zip(altered.attrs.keys, births, altered.attrs.generation, strict=True):
        parsed = __import__("embryo4d.events.lineage", fromlist=["parse_cell_name"]).parse_cell_name(str(key))
        phi = resolve_phase(sample07.t_min, float(birth), np.nan, str(key), parsed.founder, int(generation), source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min)
        wrong.append(source.l0._lookup_mu_chol_at_phi(str(key), phi, parsed.founder, int(generation))[0])
    assert np.any(np.abs(got - np.asarray(wrong)) > 0.0)

    # A non-t0 cell with an observed division time must still use the causal NaN branch.
    v0_events = data.events_df[(data.events_df.embryo.astype(str) == "Sample08") & data.events_df.t_div_min.notna()]
    row = v0_events.iloc[0]
    key = str(row.mother)
    state = next(s for s in v0_train.frames if s.embryo == "Sample08" and key in s.attrs.keys and s.t_min < float(row.t_div_min))
    idx = state.attrs.keys.index(key)
    parsed = __import__("embryo4d.events.lineage", fromlist=["parse_cell_name"]).parse_cell_name(key)
    causal_phi = resolve_phase(state.t_min, state.attrs.birth_t_min[idx], np.nan, key, parsed.founder, int(state.attrs.generation[idx]), source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min)
    observed_phi = resolve_phase(state.t_min, state.attrs.birth_t_min[idx], float(row.t_div_min), key, parsed.founder, int(state.attrs.generation[idx]), source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min)
    assert causal_phi != observed_phi


def test_m2_anchor_D2_subset_and_leave_one_out() -> None:
    _, tables, _, _ = _real_anchor_bundle()
    embryos = tuple(sorted(tables.trajectories.embryo.astype(str).unique()))
    subset = subset_train_tables(tables, embryos[:2])
    assert set(subset.trajectories.embryo.astype(str)) == set(embryos[:2])
    assert set(subset.cells.embryo.astype(str)) == set(embryos[:2])
    assert set(subset.events.embryo.astype(str)) <= set(embryos[:2])
    loo = loo_causal_anchors(tables)
    assert set(loo) == set(embryos)
    for embryo, source in loo.items():
        assert embryo not in source.train_embryos


class _StubAnchor:
    def __init__(self, table: dict[int, np.ndarray], masks: dict[int, np.ndarray] | None = None) -> None:
        self.table = table
        self.masks = masks or {}

    def raw(self, state: FrameState):
        return self.table[state.frame].copy(), self.masks.get(state.frame, np.ones(len(state.attrs.keys), dtype=bool)).copy()


def _deviation_fixture(order: list[int] | None = None) -> TrainingSet:
    attrs = CellAttrs(("AB", "P1"), np.zeros(2, dtype=np.int64), np.zeros(2), np.ones(2, dtype=bool))
    frames = [FrameState("e0", i, [10.0, 40.0, 50.0, 100.0][i], attrs, np.zeros((2, 3))) for i in range(4)]
    order = order or [0, 1, 2, 3]
    position = {original: shuffled for shuffled, original in enumerate(order)}
    frame_idx = np.repeat(np.asarray([position[i] for i in range(3)], dtype=np.int64), 2)
    cell_idx = np.tile(np.arange(2), 3)
    delta = np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]] * 3)
    return TrainingSet("B2", "centered", ("e0",), tuple(frames[i] for i in order), MigrationSamples(frame_idx, cell_idx, delta), DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3))), np.ones(3), np.ones(3))


def test_m2_anchor_D3_delta_d_supervision_windows_and_errors() -> None:
    train = _deviation_fixture()
    source = _StubAnchor({i: np.asarray([[float(i), 0.0, 0.0], [0.0, 0.0, 0.0]]) for i in range(4)}, {2: np.asarray([True, False])})
    result = build_deviation_set(train, {"e0": source})
    expected = np.asarray([[0.5, 0.0, 0.0], [2.5, 0.0, 0.0]] * 3)
    np.testing.assert_allclose(result.delta_d, expected)
    assert result.supervised.tolist() == [True, True, True, False, True, False]
    assert result.dropped_by_window["10-40"] == 1
    assert result.dropped_by_window["50-90"] == 1
    assert result.dropped_by_window["other"] == 0
    shuffled = build_deviation_set(
        _deviation_fixture([3, 1, 0, 2]),
        {"e0": _StubAnchor({i: np.asarray([[float(i), 0.0, 0.0], [0.0, 0.0, 0.0]]) for i in range(4)}, {2: np.asarray([True, False])})},
    )
    np.testing.assert_allclose(shuffled.delta_d, result.delta_d)
    np.testing.assert_array_equal(shuffled.supervised, result.supervised)
    with pytest.raises(ValueError, match="non-finite anchor"):
        build_deviation_set(train, {"e0": _StubAnchor({0: np.full((2, 3), np.nan), 1: np.zeros((2, 3)), 2: np.zeros((2, 3)), 3: np.zeros((2, 3))})})
    missing_next = dataclasses.replace(
        train,
        migration=MigrationSamples(np.asarray([0, 0, 3]), np.asarray([0, 1, 0]), np.zeros((3, 3))),
    )
    with pytest.raises(ValueError, match="missing next frame"):
        build_deviation_set(missing_next, {"e0": source})
    missing_cell = dataclasses.replace(
        train,
        frames=tuple(
            replace(state, attrs=CellAttrs(("AB",), np.zeros(1, dtype=np.int64), np.zeros(1), np.ones(1, dtype=bool)))
            if state.frame == 1 else state
            for state in train.frames
        ),
        migration=MigrationSamples(np.asarray([0]), np.asarray([1]), np.zeros((1, 3))),
    )
    with pytest.raises(ValueError, match="missing next-frame cell"):
        build_deviation_set(
            missing_cell,
            {"e0": _StubAnchor({0: np.zeros((2, 3)), 1: np.zeros((1, 3)), 2: np.zeros((2, 3)), 3: np.zeros((2, 3))})},
        )
