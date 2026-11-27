"""M2 level-1 B2 rollout generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from embryo4d.baselines.base import B2TestInputs, BaseGenerator, SAMPLE_COLUMNS, TrainTables
from embryo4d.baselines.l2 import L2Generator, _positive_daughter_is_d1, sample_vmf_3d
from embryo4d.eval.harness_m2 import build_inner_split
from embryo4d.models.division import DivisionOperator
from embryo4d.models.features import (
    DT_MIN,
    GROUPS,
    B2EventCursor,
    FrameState,
    apply_lineage_step,
    build_training_set,
    encode_frame,
    t0_attrs_b2,
)


class _L2VelocityMigration:
    def __init__(self, l2: L2Generator) -> None:
        self.l2 = l2

    def displacement(self, keys: Sequence[str], cell_lifespans: dict[str, dict[str, Any]]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for key in keys:
            lifespan = cell_lifespans[str(key)]
            velocity = self.l2._get_vel(
                str(key), str(lifespan["founder"]), int(lifespan["generation"])
            )
            rows.append(np.asarray(velocity, dtype=np.float64) * DT_MIN)
        if not rows:
            return np.empty((0, 3), dtype=np.float64)
        return np.stack(rows, axis=0)


class M2Generator(BaseGenerator):
    """B2 generator using an M2 or L2 division source and L2 velocity migration."""

    name = "M2"
    last_fit_seconds: dict[tuple[str, str], float] = {}
    last_sample_seconds: dict[tuple[str, str], float] = {}
    last_loss_curves: dict[tuple[str, str], list[float]] = {}

    def __init__(
        self,
        group: str,
        division: str,
        migration: str,
        fold_id: int,
        c: int,
        all_embryos: Sequence[str],
        sigma_aug_um: float = 0.5,
        epochs_div: int = 200,
        hidden: int = 128,
        division_weights: str | None = None,
    ) -> None:
        self.group = str(group)
        self.division = str(division)
        self.migration = str(migration)
        self.fold_id = int(fold_id)
        self.c = int(c)
        self.all_embryos = tuple(sorted(str(x) for x in all_embryos))
        self.sigma_aug_um = float(sigma_aug_um)
        self.epochs_div = int(epochs_div)
        self.hidden = int(hidden)
        self.division_weights = division_weights
        self.l2: L2Generator | None = None
        self.division_op: DivisionOperator | None = None
        self.migration_plug: _L2VelocityMigration | None = None
        self.division_loss_curve: list[float] = []
        self.envelope_axes = np.ones(3, dtype=np.float64)

    def _validate_fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> tuple[list[str], dict[str, Any]]:
        if mode != "B2":
            raise ValueError(f"M2Generator requires mode='B2', got {mode!r}")
        if frame != "centered":
            raise ValueError(f"M2Generator requires frame='centered', got {frame!r}")
        if self.migration != "l2_velocity":
            raise ValueError(f"unsupported migration: {self.migration!r}")
        if self.division not in {"m2", "l2"}:
            raise ValueError(f"unsupported division: {self.division!r}")
        if self.division == "m2" and self.group not in {"B2", "C2"}:
            raise ValueError(f"M2 division requires group B2 or C2, got {self.group!r}")
        if self.division == "l2" and self.group != "B2":
            raise ValueError("L2 division is only available for group B2")
        if self.group not in GROUPS:
            raise ValueError(f"unknown group: {self.group!r}")

        train_from_tables = sorted(train_tables.trajectories["embryo"].astype(str).unique().tolist())
        registered = sorted(str(x) for x in registration.get("train_embryos", []))
        envelopes = registration.get("train_envelopes")
        if not isinstance(envelopes, dict):
            raise ValueError("registration must contain train_envelopes")
        envelope_embryos = sorted(str(x) for x in envelopes)
        _, inner_embryos, _ = build_inner_split(self.fold_id, list(self.all_embryos))
        expected = sorted(str(x) for x in inner_embryos)
        if not (train_from_tables == registered == envelope_embryos == expected):
            raise ValueError(
                "training embryo sets do not match: "
                f"tables={train_from_tables}, registration={registered}, "
                f"envelopes={envelope_embryos}, inner={expected}"
            )
        return train_from_tables, envelopes

    @staticmethod
    def _weight_metadata_path(weights: str | Path) -> Path:
        path = Path(weights)
        return path.with_suffix(".json")

    def _expected_weight_metadata(self, train_embryos: Sequence[str]) -> dict[str, Any]:
        return {
            "group": self.group,
            "seed": 20261130 + 10000 * GROUPS[self.group].generator_idx + 100 * self.fold_id + self.c,
            "epochs": self.epochs_div,
            "sigma_aug_um": self.sigma_aug_um,
            "train_embryos": sorted(str(x) for x in train_embryos),
            "hidden": self.hidden,
        }

    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> None:
        fit_start = time.perf_counter()
        train_embryos, envelopes = self._validate_fit(train_tables, registration, mode, frame)
        self.l2 = L2Generator()
        self.l2.fit(train_tables, registration, mode, frame)
        self.migration_plug = _L2VelocityMigration(self.l2)
        self.division_loss_curve = []

        if self.division != "m2":
            self.division_op = None
            self.last_fit_seconds[(self.group, self.division)] = time.perf_counter() - fit_start
            self.last_loss_curves[(self.group, self.division)] = []
            return

        training = build_training_set(train_tables, envelopes)
        self.envelope_axes = training.envelope_axes.copy()
        seed = int(self._expected_weight_metadata(train_embryos)["seed"])
        self.division_op = DivisionOperator(self.group, hidden=self.hidden)
        if self.division_weights is not None:
            weight_path = Path(self.division_weights)
            metadata_path = self._weight_metadata_path(weight_path)
            if not weight_path.is_file() or not metadata_path.is_file():
                raise ValueError(f"division_weights requires .pt and matching metadata: {weight_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected = self._expected_weight_metadata(train_embryos)
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise ValueError(f"division weight metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")
            state_dict = torch.load(weight_path, map_location="cpu")
            self.division_op.net = self.division_op.net or None
            from embryo4d.models.division import DivisionNet

            self.division_op.net = DivisionNet(self.group, hidden=self.hidden)
            self.division_op.net.load_state_dict(state_dict)
            self.division_op.net.eval()
        else:
            self.division_loss_curve = self.division_op.fit(
                training,
                sigma_aug_um=self.sigma_aug_um,
                epochs=self.epochs_div,
                seed=seed,
            )
        self.last_fit_seconds[(self.group, self.division)] = time.perf_counter() - fit_start
        self.last_loss_curves[(self.group, self.division)] = list(self.division_loss_curve)

    def _check_grid(self, test_inputs: B2TestInputs) -> tuple[dict[int, list[tuple[int | None, int, float, tuple[str, ...]]]], int]:
        by_grid: dict[int, list[tuple[int | None, int, float, tuple[str, ...]]]] = {}
        max_grid = 0
        for query in test_inputs.eval_schedule:
            t_min = float(query[2])
            grid = int(round(t_min / DT_MIN))
            if t_min < -1e-6 or abs(t_min - grid * DT_MIN) > 1e-6:
                raise ValueError(f"query time {t_min!r} is not on the DT_MIN grid")
            by_grid.setdefault(grid, []).append(query)
            max_grid = max(max_grid, grid)
        return by_grid, max_grid

    @staticmethod
    def _append_queries(
        rows: list[tuple[int, str, float, float, float, float]],
        sample_id: int,
        queries: Sequence[tuple[int | None, int, float, tuple[str, ...]]],
        attrs_keys: Sequence[str],
        pos: np.ndarray,
    ) -> None:
        positions = {str(key): pos[i] for i, key in enumerate(attrs_keys)}
        for _, _, t_min, active in queries:
            for key in active:
                point = positions[str(key)]
                rows.append((sample_id, str(key), float(t_min), float(point[0]), float(point[1]), float(point[2])))

    def _sample_m2_divisions(
        self,
        frame: FrameState,
        divisions,
        envelope_axes: np.ndarray,
        generator: torch.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.division_op is not None
        mothers = np.asarray([frame.attrs.keys.index(record.mother_key) for record in divisions], dtype=np.int64)
        mother_pos = frame.pos[mothers]
        features = encode_frame(frame, self.group, envelope_axes, pos=frame.pos)
        return self.division_op.sample(features, mothers, mother_pos, generator)

    def _sample_l2_divisions(
        self,
        test_inputs: B2TestInputs,
        frame: FrameState,
        divisions,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.l2 is not None
        key_to_idx = {key: i for i, key in enumerate(frame.attrs.keys)}
        letter_axis = {str(ev[1]): str(ev[4]) for ev in test_inputs.lineage_events}
        first: list[np.ndarray] = []
        second: list[np.ndarray] = []
        for record in divisions:
            mother = record.mother_key
            d1, d2 = record.daughter_keys
            lifespan = test_inputs.cell_lifespans[mother]
            params = self.l2._get_div_params(
                mother,
                str(lifespan["founder"]),
                int(lifespan["generation"]),
                letter_axis[mother],
            )
            mother_pos = frame.pos[key_to_idx[mother]]
            direction = sample_vmf_3d(params["mu"], params["kappa"], rng, size=1)
            dists = params["dists"]
            distance = float(dists[int(rng.integers(0, len(dists)))])
            midpoint = mother_pos + params["mid_offset"]
            positive = midpoint + 0.5 * distance * direction
            negative = midpoint - 0.5 * distance * direction
            if _positive_daughter_is_d1(d1, d2, letter_axis[mother]):
                first.append(positive)
                second.append(negative)
            else:
                first.append(negative)
                second.append(positive)
        return np.asarray(first, dtype=np.float64).reshape((-1, 3)), np.asarray(second, dtype=np.float64).reshape((-1, 3))

    def sample(self, test_inputs: B2TestInputs, M: int, seeds: list[int]) -> pd.DataFrame:
        sample_start = time.perf_counter()
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("M2Generator requires B2TestInputs")
        if self.l2 is None or self.migration_plug is None:
            raise RuntimeError("fit must be called before sample")
        if self.division == "m2" and self.division_op is None:
            raise RuntimeError("m2 division operator is not fitted")
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")
        queries_by_grid, max_grid = self._check_grid(test_inputs)
        envelope_axes = self.envelope_axes

        rows: list[tuple[int, str, float, float, float, float]] = []
        for sample_id in range(int(M)):
            torch_rng = torch.Generator().manual_seed(int(seeds[sample_id]))
            np_rng = np.random.default_rng(int(seeds[sample_id]))
            attrs, pos = t0_attrs_b2(test_inputs)
            pos = pos - pos.mean(axis=0, keepdims=True)
            frame = FrameState(test_inputs.embryo, 0, 0.0, attrs, pos)
            cursor = B2EventCursor(test_inputs)
            if 0 in queries_by_grid:
                self._append_queries(rows, sample_id, queries_by_grid[0], attrs.keys, pos)

            for grid in range(max_grid):
                t_next = (grid + 1) * DT_MIN
                divisions, disappear = cursor.pop_until(t_next)
                old_frame = frame
                if divisions:
                    if self.division == "m2":
                        first, second = self._sample_m2_divisions(old_frame, divisions, envelope_axes, torch_rng)
                    else:
                        first, second = self._sample_l2_divisions(test_inputs, old_frame, divisions, np_rng)
                else:
                    first = np.empty((0, 3), dtype=np.float64)
                    second = np.empty((0, 3), dtype=np.float64)

                new_attrs, kept_idx = apply_lineage_step(old_frame.attrs, divisions, disappear)
                kept_keys = [old_frame.attrs.keys[int(i)] for i in kept_idx]
                kept_pos = old_frame.pos[kept_idx]
                if kept_keys:
                    kept_pos = kept_pos + self.migration_plug.displacement(kept_keys, test_inputs.cell_lifespans)
                daughter_pos = np.stack([first, second], axis=1).reshape((-1, 3)) if divisions else np.empty((0, 3), dtype=np.float64)
                raw_pos = np.concatenate([kept_pos, daughter_pos], axis=0)
                pos = raw_pos - raw_pos.mean(axis=0, keepdims=True)
                frame = FrameState(test_inputs.embryo, grid + 1, t_next, new_attrs, pos)
                if grid + 1 in queries_by_grid:
                    self._append_queries(rows, sample_id, queries_by_grid[grid + 1], new_attrs.keys, pos)

        output = pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
        self.last_sample_seconds[(self.group, self.division)] = (
            self.last_sample_seconds.get((self.group, self.division), 0.0)
            + time.perf_counter() - sample_start
        )
        return output

    def start_b1(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("3b")

