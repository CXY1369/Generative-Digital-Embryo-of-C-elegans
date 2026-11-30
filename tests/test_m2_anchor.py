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
    sample08_frames = [state for state in v0_train.frames if state.embryo == "Sample08"]
    choices = rng.choice(len(sample08_frames), size=50, replace=False)
    for frame_idx in choices:
        state = sample08_frames[int(frame_idx)]
        raw, in_table = source.raw(state)
        for cell_idx in rng.choice(len(state.attrs.keys), size=min(3, len(state.attrs.keys)), replace=False):
            key = str(state.attrs.keys[int(cell_idx)])
            row = data.cells_df[(data.cells_df.embryo.astype(str) == state.embryo) & (data.cells_df.cell.astype(str) == key)].iloc[0]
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

    lineage = __import__("embryo4d.events.lineage", fromlist=["parse_cell_name"])
    for row in tables.cells.itertuples(index=False):
        key = str(row.cell)
        expected_founder = lineage.parse_cell_name(key).founder
        observed_founder = "" if pd.isna(row.founder) else str(row.founder)
        assert expected_founder == observed_founder, (row.embryo, key)

    # Fixed t0 counterexample at both frame 0 and frame 20: use bt=0, not the cell-table birth time.
    sample07_t0 = next(state for state in train.frames if state.embryo == "Sample07" and np.isclose(state.t_min, 0.0))
    sample07_frames = {
        0: sample07_t0,
        20: next(state for state in train.frames if state.embryo == "Sample07" and state.frame == 20),
    }
    sample07_cells = data.cells_df[data.cells_df.embryo.astype(str) == "Sample07"].set_index("cell")
    for frame_no in (0, 20):
        state = sample07_frames[frame_no]
        raw, _ = source.raw(state)
        t0_indices = np.flatnonzero(state.attrs.is_t0)
        assert len(t0_indices) > 0
        for idx in t0_indices:
            key = str(state.attrs.keys[int(idx)])
            row = sample07_cells.loc[key]
            parsed = lineage.parse_cell_name(key)
            bt_zero = resolve_phase(
                state.t_min, 0.0, np.nan, key, parsed.founder, int(state.attrs.generation[int(idx)]),
                source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min,
            )
            bt_birth = resolve_phase(
                state.t_min, float(row.birth_t_min), np.nan, key, parsed.founder, int(state.attrs.generation[int(idx)]),
                source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min,
            )
            expected = source.l0._lookup_mu_chol_at_phi(key, bt_zero, parsed.founder, int(state.attrs.generation[int(idx)]))[0]
            wrong = source.l0._lookup_mu_chol_at_phi(key, bt_birth, parsed.founder, int(state.attrs.generation[int(idx)]))[0]
            np.testing.assert_array_equal(raw[int(idx)], expected)
            assert not np.array_equal(expected, wrong), (frame_no, key)

    # Exercise the explicit is_t0 precedence even if the real table stores NaN birth times.
    state = sample07_frames[20]
    finite_birth = np.where(state.attrs.is_t0, 12.345, state.attrs.birth_t_min)
    probe = replace(state, attrs=replace(state.attrs, birth_t_min=finite_birth))
    raw, _ = source.raw(probe)
    for idx in np.flatnonzero(probe.attrs.is_t0):
        key = str(probe.attrs.keys[int(idx)])
        parsed = lineage.parse_cell_name(key)
        expected = source.l0._lookup_mu_chol_at_phi(
            key,
            resolve_phase(
                probe.t_min, 0.0, np.nan, key, parsed.founder, int(probe.attrs.generation[int(idx)]),
                source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min,
            ),
            parsed.founder,
            int(probe.attrs.generation[int(idx)]),
        )[0]
        wrong = source.l0._lookup_mu_chol_at_phi(
            key,
            resolve_phase(
                probe.t_min, 12.345, np.nan, key, parsed.founder, int(probe.attrs.generation[int(idx)]),
                source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min,
            ),
            parsed.founder,
            int(probe.attrs.generation[int(idx)]),
        )[0]
        np.testing.assert_array_equal(raw[int(idx)], expected)
        assert not np.array_equal(expected, wrong), key

    # Three Sample08 non-t0 cells with observed division times must use the causal NaN branch.
    v0_events = data.events_df[(data.events_df.embryo.astype(str) == "Sample08") & data.events_df.t_div_min.notna()]
    by_key = {str(row.cell): row for row in data.cells_df[data.cells_df.embryo.astype(str) == "Sample08"].itertuples(index=False)}
    selected = []
    for row in v0_events.itertuples(index=False):
        key = str(row.mother)
        if key in by_key and np.isfinite(float(by_key[key].birth_t_min)):
            cell_row = by_key[key]
            midpoint = (float(cell_row.birth_t_min) + float(row.t_div_min)) / 2.0
            state = min(
                (s for s in v0_train.frames if s.embryo == "Sample08" and key in s.attrs.keys),
                key=lambda s: abs(float(s.t_min) - midpoint),
            )
            idx = state.attrs.keys.index(key)
            parsed = lineage.parse_cell_name(key)
            causal_phi = resolve_phase(
                state.t_min, float(state.attrs.birth_t_min[idx]), np.nan, key, parsed.founder, int(state.attrs.generation[idx]),
                source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min,
            )
            observed_phi = resolve_phase(
                state.t_min, float(state.attrs.birth_t_min[idx]), float(row.t_div_min), key, parsed.founder, int(state.attrs.generation[idx]),
                source.l0.cell_km, source.l0.fg_km, source.l0.cell_obs_dur, source.l0.gen_obs_dur, source.l0.dt_min,
            )
            causal = source.l0._lookup_mu_chol_at_phi(key, causal_phi, parsed.founder, int(state.attrs.generation[idx]))[0]
            observed = source.l0._lookup_mu_chol_at_phi(key, observed_phi, parsed.founder, int(state.attrs.generation[idx]))[0]
            if not np.array_equal(causal, observed):
                selected.append((row, state, idx, causal, observed))
        if len(selected) == 3:
            break
    assert len(selected) == 3
    for event, state, idx, causal, observed in selected:
        key = str(event.mother)
        raw, _ = source.raw(state)
        parsed = lineage.parse_cell_name(key)
        np.testing.assert_array_equal(raw[idx], causal)
        assert not np.array_equal(causal, observed), key


def test_m2_anchor_D2_subset_and_leave_one_out() -> None:
    _, tables, train, _ = _real_anchor_bundle()
    embryos = tuple(sorted(tables.trajectories.embryo.astype(str).unique()))
    subset = subset_train_tables(tables, embryos[:2])
    assert set(subset.trajectories.embryo.astype(str)) == set(embryos[:2])
    assert set(subset.cells.embryo.astype(str)) == set(embryos[:2])
    assert set(subset.events.embryo.astype(str)) <= set(embryos[:2])
    loo = loo_causal_anchors(tables)
    assert set(loo) == set(embryos)
    full = CausalAnchor.fit(tables)
    for embryo, source in loo.items():
        assert embryo not in source.train_embryos
        source_tables = subset_train_tables(tables, source.train_embryos)
        for table in (source_tables.trajectories, source_tables.cells, source_tables.events):
            assert set(table.embryo.astype(str)) == set(source.train_embryos)
            assert embryo not in set(table.embryo.astype(str))
        assert embryo not in set(source_tables.last_frames)
        state = next(state for state in train.frames if state.embryo == embryo and state.frame > 0)
        loo_cen, _ = centered_anchor(source, state)
        full_cen, _ = centered_anchor(full, state)
        assert np.max(np.abs(loo_cen - full_cen)) > 1e-6


class _StubAnchor:
    def __init__(self, table: dict, masks: dict | None = None) -> None:
        self.table = table
        self.masks = masks or {}

    def raw(self, state: FrameState):
        key = (state.embryo, state.frame) if (state.embryo, state.frame) in self.table else state.frame
        mask_key = (state.embryo, state.frame) if (state.embryo, state.frame) in self.masks else state.frame
        return self.table[key].copy(), self.masks.get(mask_key, np.ones(len(state.attrs.keys), dtype=bool)).copy()


def _deviation_fixture(order: list[int] | None = None) -> TrainingSet:
    attrs = CellAttrs(("AB", "P1"), np.zeros(2, dtype=np.int64), np.zeros(2), np.ones(2, dtype=bool))
    times = [10.0, 40.0, 50.0, 100.0]
    frames = [FrameState(embryo, i, times[i], attrs, np.zeros((2, 3))) for embryo in ("e0", "e1") for i in range(4)]
    order = order or [7, 0, 5, 2, 4, 1, 6, 3]
    ordered = [frames[i] for i in order]
    position = {(state.embryo, state.frame): index for index, state in enumerate(ordered)}
    frame_idx: list[int] = []
    cell_idx: list[int] = []
    delta: list[list[float]] = []
    for embryo_no, embryo in enumerate(("e0", "e1")):
        for frame in range(3):
            frame_idx.extend([position[(embryo, frame)]] * 2)
            cell_idx.extend([0, 1])
            delta.extend([[1.0 + embryo_no + frame, 0.0, 0.0], [2.0 + embryo_no + frame, 0.0, 0.0]])
    return TrainingSet(
        "B2", "centered", ("e0", "e1"), tuple(ordered),
        MigrationSamples(np.asarray(frame_idx), np.asarray(cell_idx), np.asarray(delta)),
        DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3))),
        np.ones(3), np.ones(3),
    )


def test_m2_anchor_D3_delta_d_supervision_windows_and_errors() -> None:
    train = _deviation_fixture()
    anchor_table = {
        (embryo, frame): np.asarray([[float(frame + (embryo == "e1")), 1.0, 2.0], [0.0, -1.0, -2.0]])
        for embryo in ("e0", "e1") for frame in range(4)
    }
    masks = {("e0", 2): np.asarray([True, False]), ("e1", 1): np.asarray([False, True])}
    source = _StubAnchor(anchor_table, masks)
    result = build_deviation_set(train, {"e0": source, "e1": source})
    expected_rows = []
    expected_supervised = []
    for row, (frame_idx, cell_idx) in enumerate(zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)):
        state = train.frames[int(frame_idx)]
        next_state = next(s for s in train.frames if s.embryo == state.embryo and s.frame == state.frame + 1)
        old = anchor_table[(state.embryo, state.frame)]
        new = anchor_table[(next_state.embryo, next_state.frame)]
        old_cen = old - old.mean(axis=0, keepdims=True)
        new_cen = new - new.mean(axis=0, keepdims=True)
        expected_rows.append(train.migration.delta[row] - (new_cen[int(cell_idx)] - old_cen[int(cell_idx)]))
        next_idx = next_state.attrs.keys.index(state.attrs.keys[int(cell_idx)])
        expected_supervised.append(bool(masks.get((state.embryo, state.frame), np.ones(2, dtype=bool))[int(cell_idx)] and masks.get((next_state.embryo, next_state.frame), np.ones(2, dtype=bool))[next_idx]))
    expected = np.asarray(expected_rows)
    np.testing.assert_allclose(result.delta_d, expected)
    np.testing.assert_array_equal(result.supervised, np.asarray(expected_supervised))
    np.testing.assert_allclose(result.sigma_z, expected[np.asarray(expected_supervised)].std(axis=0, ddof=0))
    assert sum(result.dropped_by_window.values()) == int(np.count_nonzero(~np.asarray(expected_supervised)))
    shuffled = build_deviation_set(
        _deviation_fixture([7, 5, 0, 6, 1, 4, 2, 3]),
        {"e0": source, "e1": source},
    )
    np.testing.assert_allclose(shuffled.delta_d, result.delta_d)
    np.testing.assert_array_equal(shuffled.supervised, result.supervised)
    with pytest.raises(ValueError, match="non-finite anchor"):
        bad_table = dict(anchor_table)
        bad_table[("e0", 0)] = np.full((2, 3), np.nan)
        build_deviation_set(train, {"e0": _StubAnchor(bad_table), "e1": source})
    missing_next = dataclasses.replace(
        train,
        migration=MigrationSamples(np.asarray([0, 0, 7]), np.asarray([0, 1, 0]), np.zeros((3, 3))),
    )
    with pytest.raises(ValueError, match="missing next frame"):
        build_deviation_set(missing_next, {"e0": source, "e1": source})
    missing_cell = dataclasses.replace(
        train,
        frames=tuple(
            replace(state, attrs=CellAttrs(("AB",), np.zeros(1, dtype=np.int64), np.zeros(1), np.ones(1, dtype=bool)))
            if state.embryo == "e0" and state.frame == 1 else state
            for state in train.frames
        ),
        migration=MigrationSamples(np.asarray([next(i for i, state in enumerate(train.frames) if state.embryo == "e0" and state.frame == 0)]), np.asarray([1]), np.zeros((1, 3))),
    )
    with pytest.raises(ValueError, match="missing next-frame cell"):
        bad_table = dict(anchor_table)
        bad_table[("e0", 1)] = np.zeros((1, 3))
        build_deviation_set(
            missing_cell,
            {"e0": _StubAnchor(bad_table), "e1": source},
        )
