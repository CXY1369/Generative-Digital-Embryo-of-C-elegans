"""Causal L0 anchors and migration deviations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from embryo4d.baselines.base import TrainTables
from embryo4d.baselines.l0 import L0Generator, resolve_phase
from embryo4d.events.lineage import parse_cell_name
from embryo4d.models.features import FrameState, TrainingSet


class AnchorSource(Protocol):
    def raw(self, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
        """Return uncentered anchors and the corresponding table-membership mask."""


def centered_anchor(source: AnchorSource, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
    raw, in_table = source.raw(state)
    raw = np.asarray(raw, dtype=np.float64)
    in_table = np.asarray(in_table, dtype=bool)
    if raw.shape != (len(state.attrs.keys), 3) or in_table.shape != (len(state.attrs.keys),):
        raise ValueError("anchor shape does not match frame")
    if not np.all(np.isfinite(raw)):
        raise ValueError("non-finite anchor")
    return raw - raw.mean(axis=0, keepdims=True), in_table.copy()


class CausalAnchor:
    def __init__(self, l0: L0Generator, train_embryos: tuple[str, ...]) -> None:
        self.l0 = l0
        self.train_embryos = tuple(str(x) for x in train_embryos)

    @classmethod
    def fit(cls, tables: TrainTables) -> "CausalAnchor":
        if tables.mode != "B2":
            raise ValueError(f"CausalAnchor requires tables.mode='B2', got {tables.mode!r}")
        l0 = L0Generator(deterministic_mean=True)
        l0.fit(tables, {}, "B2", "centered")
        embryos = tuple(sorted(str(x) for x in tables.trajectories["embryo"].astype(str).unique()))
        return cls(l0, embryos)

    def raw(self, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
        values: list[np.ndarray] = []
        in_table: list[bool] = []
        for key, generation, birth, is_t0 in zip(
            state.attrs.keys,
            state.attrs.generation,
            state.attrs.birth_t_min,
            state.attrs.is_t0,
            strict=True,
        ):
            key = str(key)
            info = parse_cell_name(key)
            birth_t = 0.0 if bool(is_t0) else float(birth)
            phi = resolve_phase(
                float(state.t_min),
                birth_t,
                float("nan"),
                key,
                info.founder,
                int(generation),
                self.l0.cell_km,
                self.l0.fg_km,
                self.l0.cell_obs_dur,
                self.l0.gen_obs_dur,
                self.l0.dt_min,
            )
            mu, _ = self.l0._lookup_mu_chol_at_phi(key, phi, info.founder, int(generation))
            values.append(np.asarray(mu, dtype=np.float64))
            in_table.append(key in self.l0.cell_mu)
        return np.asarray(values, dtype=np.float64), np.asarray(in_table, dtype=bool)


class SyntheticAnchor:
    def __init__(self, table: dict[int, np.ndarray], keys: tuple[str, ...]) -> None:
        self.keys = tuple(str(key) for key in keys)
        self.table = {
            int(frame): np.asarray(values, dtype=np.float64).copy()
            for frame, values in table.items()
        }
        for frame, values in self.table.items():
            if values.shape != (len(self.keys), 3):
                raise ValueError(f"synthetic anchor frame {frame} has shape {values.shape}")

    def raw(self, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
        if int(state.frame) not in self.table:
            raise KeyError(state.frame)
        if tuple(state.attrs.keys) != self.keys:
            index = {key: i for i, key in enumerate(self.keys)}
            try:
                values = self.table[int(state.frame)][[index[str(key)] for key in state.attrs.keys]]
            except KeyError as exc:
                raise KeyError(str(exc)) from exc
        else:
            values = self.table[int(state.frame)]
        return values.copy(), np.ones(len(state.attrs.keys), dtype=bool)


def subset_train_tables(tables: TrainTables, embryos: Sequence[str]) -> TrainTables:
    selected = {str(embryo) for embryo in embryos}

    def filter_frame(frame):
        return frame.loc[frame["embryo"].astype(str).isin(selected)].reset_index(drop=True)

    return TrainTables(
        trajectories=filter_frame(tables.trajectories),
        cells=filter_frame(tables.cells),
        events=filter_frame(tables.events),
        last_frames={key: value for key, value in tables.last_frames.items() if str(key) in selected},
        dt_min=tables.dt_min,
        frame=tables.frame,
        mode=tables.mode,
        holdout_descendants=tables.holdout_descendants,
    )


def loo_causal_anchors(tables: TrainTables) -> dict[str, CausalAnchor]:
    embryos = tuple(sorted(str(x) for x in tables.trajectories["embryo"].astype(str).unique()))
    return {
        embryo: CausalAnchor.fit(subset_train_tables(tables, [other for other in embryos if other != embryo]))
        for embryo in embryos
    }


@dataclass(frozen=True)
class DeviationSet:
    anchor_cen: tuple[np.ndarray, ...]
    delta_d: np.ndarray
    supervised: np.ndarray
    sigma_z: np.ndarray
    dropped_by_window: dict[str, int]


def _window_for_time(t_min: float) -> str:
    if 10.0 <= t_min <= 40.0:
        return "10-40"
    if 50.0 <= t_min <= 90.0:
        return "50-90"
    if 100.0 <= t_min <= 140.0:
        return "100-140"
    if 150.0 <= t_min <= 200.0:
        return "150-200"
    return "other"


def build_deviation_set(train: TrainingSet, sources: Mapping[str, AnchorSource]) -> DeviationSet:
    anchors: list[np.ndarray] = []
    table_masks: list[np.ndarray] = []
    for state in train.frames:
        if state.embryo not in sources:
            raise KeyError(state.embryo)
        anchor, mask = centered_anchor(sources[state.embryo], state)
        anchors.append(anchor)
        table_masks.append(mask)

    frame_lookup = {(state.embryo, int(state.frame)): (index, state) for index, state in enumerate(train.frames)}
    delta_d = np.empty_like(train.migration.delta, dtype=np.float64)
    supervised = np.zeros(len(train.migration.delta), dtype=bool)
    dropped = {key: 0 for key in ("10-40", "50-90", "100-140", "150-200", "other")}
    for row, (frame_idx, cell_idx) in enumerate(
        zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)
    ):
        frame_index = int(frame_idx)
        state = train.frames[frame_index]
        next_item = frame_lookup.get((state.embryo, int(state.frame) + 1))
        if next_item is None:
            raise ValueError(f"missing next frame for {state.embryo}:{state.frame}")
        next_index, next_state = next_item
        key = str(state.attrs.keys[int(cell_idx)])
        try:
            next_cell = next_state.attrs.keys.index(key)
        except ValueError as exc:
            raise ValueError(f"missing next-frame cell {state.embryo}:{state.frame}:{key}") from exc
        delta_d[row] = train.migration.delta[row] - (
            anchors[next_index][next_cell] - anchors[frame_index][int(cell_idx)]
        )
        supervised[row] = bool(table_masks[frame_index][int(cell_idx)] and table_masks[next_index][next_cell])
        if not supervised[row]:
            dropped[_window_for_time(float(state.t_min))] += 1

    if not np.any(supervised):
        raise ValueError("no supervised migration rows")
    sigma_z = np.std(delta_d[supervised], axis=0, ddof=0)
    return DeviationSet(tuple(anchors), delta_d, supervised, sigma_z, dropped)
