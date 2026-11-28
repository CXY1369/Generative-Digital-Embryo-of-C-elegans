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
from embryo4d.models.migration import MigrationNet, MigrationOperator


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
    """B2 generator using an M2 or L2 division source and M2/L2 migration."""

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
        migration_target: str = "clean",
        sigma_aug_mig_um: float | None = None,
        epochs_div: int = 200,
        hidden: int = 128,
        division_weights: str | None = None,
        migration_weights: str | None = None,
        epochs_mig: int = 20,
        multistep: bool = False,
        base_c: int | None = None,
        sampling_mode: str = "full",
    ) -> None:
        self.group = str(group)
        self.division = str(division)
        self.migration = str(migration)
        self.fold_id = int(fold_id)
        self.c = int(c)
        self.all_embryos = tuple(sorted(str(x) for x in all_embryos))
        self.sigma_aug_um = float(sigma_aug_um)
        self.migration_target = str(migration_target)
        self.sigma_aug_mig_um = float(self.sigma_aug_um if sigma_aug_mig_um is None else sigma_aug_mig_um)
        self.epochs_div = int(epochs_div)
        self.hidden = int(hidden)
        self.division_weights = division_weights
        self.migration_weights = migration_weights
        self.epochs_mig = int(epochs_mig)
        self.multistep = bool(multistep)
        self.base_c = self.c if base_c is None else int(base_c)
        self.sampling_mode = str(sampling_mode)
        self.l2: L2Generator | None = None
        self.division_op: DivisionOperator | None = None
        self.migration_plug: _L2VelocityMigration | None = None
        self.migration_op: MigrationOperator | None = None
        self.division_loss_curve: list[float] = []
        self.migration_loss_curve: list[float] = []
        self.finetune_result: dict[str, object] | None = None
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
        if self.migration not in {"l2_velocity", "m2"}:
            raise ValueError(f"unsupported migration: {self.migration!r}")
        if self.migration_target not in {"clean", "noisy_current"}:
            raise ValueError(f"unsupported migration_target: {self.migration_target!r}")
        if self.division not in {"m2", "l2"}:
            raise ValueError(f"unsupported division: {self.division!r}")
        if self.division == "m2" and self.group not in {"B2", "C2"}:
            raise ValueError(f"M2 division requires group B2 or C2, got {self.group!r}")
        if self.migration == "l2_velocity" and self.division == "l2" and self.group != "B2":
            raise ValueError("L2 division with l2_velocity is only available for group B2")
        if self.migration == "m2" and self.group not in {"B2", "C2"}:
            raise ValueError(f"M2 migration requires group B2 or C2, got {self.group!r}")
        if self.multistep and self.division != "m2" and self.migration_weights is None:
            raise ValueError("multistep finetune requires division='m2'")
        if self.multistep and self.migration_target != "clean":
            raise ValueError("noisy_current migration_target cannot use multistep finetune")
        if not self.multistep and self.base_c != self.c and self.migration_target == "clean":
            raise ValueError("base_c must equal c when multistep is False")
        if self.sampling_mode not in {"full", "migration_mean", "all_mean", "no_delta_g2_5"}:
            raise ValueError(f"unsupported sampling_mode: {self.sampling_mode!r}")
        if self.sampling_mode == "no_delta_g2_5" and self.division != "m2":
            raise ValueError("no_delta_g2_5 requires division='m2'")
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
            "seed": self._seed(self.base_c),
            "epochs": self.epochs_div,
            "sigma_aug_um": self.sigma_aug_um,
            "train_embryos": sorted(str(x) for x in train_embryos),
            "hidden": self.hidden,
        }

    def _seed(self, config: int) -> int:
        return 20261130 + 10000 * GROUPS[self.group].generator_idx + 100 * self.fold_id + int(config)

    def _expected_migration_metadata(self, train_embryos: Sequence[str], sigma_z: np.ndarray) -> dict[str, Any]:
        finetune = None
        if self.multistep:
            finetune = {
                "seed": self._seed(self.c),
                "steps": 2000,
                "n_start": 4,
                "horizon": 4,
                "lr": 1e-4,
                "division_seed": self._seed(self.base_c),
                "division_epochs": self.epochs_div,
            }
        return {
            "group": self.group,
            "seed": self._seed(self.base_c),
            "epochs": self.epochs_mig,
            "sigma_aug_um": self.sigma_aug_mig_um,
            "train_embryos": sorted(str(x) for x in train_embryos),
            "hidden": self.hidden,
            "sigma_z": [float(x) for x in np.asarray(sigma_z, dtype=np.float64)],
            "multistep": self.multistep,
            "finetune": finetune,
            "migration_target": self.migration_target,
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
        self.l2 = None
        self.migration_plug = None
        if self.division == "l2" or self.migration == "l2_velocity":
            self.l2 = L2Generator()
            self.l2.fit(train_tables, registration, mode, frame)
            self.migration_plug = _L2VelocityMigration(self.l2)
        self.division_loss_curve = []
        self.migration_loss_curve = []
        self.finetune_result = None

        training = build_training_set(train_tables, envelopes)
        self.envelope_axes = training.envelope_axes.copy()
        seed = int(self._seed(self.base_c))
        if self.division != "m2":
            self.division_op = None
        else:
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

        if self.migration == "m2":
            self.migration_op = MigrationOperator(self.group, hidden=self.hidden)
            if self.migration_weights is not None:
                weight_path = Path(self.migration_weights)
                metadata_path = self._weight_metadata_path(weight_path)
                if not weight_path.is_file() or not metadata_path.is_file():
                    raise ValueError(f"migration_weights requires .pt and matching metadata: {weight_path}")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                expected = self._expected_migration_metadata(train_embryos, training.sigma_z)
                for key, value in expected.items():
                    if key == "migration_target":
                        continue
                    if metadata.get(key) != value:
                        raise ValueError(f"migration weight metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")
                metadata_target = metadata.get("migration_target", "clean")
                if metadata_target != self.migration_target:
                    raise ValueError(
                        f"migration weight metadata mismatch for migration_target: "
                        f"{metadata_target!r} != {self.migration_target!r}"
                    )
                self.migration_op.sigma_z = np.asarray(metadata["sigma_z"], dtype=np.float64)
                self.migration_op.net = MigrationNet(self.group, hidden=self.hidden)
                self.migration_op.net.load_state_dict(torch.load(weight_path, map_location="cpu"))
                self.migration_op.net.eval()
                self.migration_loss_curve = list(metadata.get("loss_curve", []))
                self.finetune_result = metadata.get("finetune_result")
            else:
                self.migration_loss_curve = self.migration_op.fit(
                    training,
                    sigma_aug_um=self.sigma_aug_mig_um,
                    epochs=self.epochs_mig,
                    seed=seed,
                    target_mode=self.migration_target,
                )
                if self.multistep:
                    assert self.division_op is not None
                    self.finetune_result = self.migration_op.finetune(
                        train_tables,
                        training,
                        self.division_op,
                        steps=2000,
                        n_start=4,
                        horizon=4,
                        seed=self._seed(self.c),
                        lr=1e-4,
                        weight_decay=1e-4,
                    )
        else:
            self.migration_op = None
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
        features=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.division_op is not None
        mothers = np.asarray([frame.attrs.keys.index(record.mother_key) for record in divisions], dtype=np.int64)
        mother_pos = frame.pos[mothers]
        if features is None:
            features = encode_frame(frame, self.group, envelope_axes, pos=frame.pos)
        mean = self.sampling_mode == "all_mean"
        delta_mask = None
        if self.sampling_mode == "no_delta_g2_5":
            delta_mask = np.asarray([int(frame.attrs.generation[idx]) not in {2, 3, 4, 5} for idx in mothers], dtype=bool)
        if not mean and delta_mask is None:
            return self.division_op.sample(features, mothers, mother_pos, generator)
        return self.division_op.sample(
            features,
            mothers,
            mother_pos,
            generator,
            mean=mean,
            delta_noise_mask=delta_mask,
        )

    def _sample_l2_divisions(
        self,
        test_inputs: B2TestInputs,
        frame: FrameState,
        divisions,
        rng: np.random.Generator,
        *,
        mean: bool = False,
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
            direction = np.asarray(params["mu"], dtype=np.float64).reshape(1, 3) if mean else sample_vmf_3d(params["mu"], params["kappa"], rng, size=1)
            dists = params["dists"]
            distance = float(np.mean(dists)) if mean else float(dists[int(rng.integers(0, len(dists)))])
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

    def rollout_trajectory(self, test_inputs: B2TestInputs, seed: int) -> list[FrameState]:
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("M2Generator requires B2TestInputs")
        if self.migration == "l2_velocity":
            if self.l2 is None or self.migration_plug is None:
                raise RuntimeError("fit must be called before rollout_trajectory")
        elif self.migration_op is None:
            raise RuntimeError("fit must be called before rollout_trajectory")
        if self.division == "m2" and self.division_op is None:
            raise RuntimeError("m2 division operator is not fitted")
        _, max_grid = self._check_grid(test_inputs)
        torch_rng = torch.Generator().manual_seed(int(seed))
        np_rng = np.random.default_rng(int(seed))
        mig_rng = None
        if self.migration == "m2":
            mig_seed = int(np.random.SeedSequence([int(seed), 1]).generate_state(1)[0])
            mig_rng = torch.Generator().manual_seed(mig_seed)
        attrs, pos = t0_attrs_b2(test_inputs)
        pos = pos - pos.mean(axis=0, keepdims=True)
        frame = FrameState(test_inputs.embryo, 0, 0.0, attrs, pos)
        trajectory = [frame]
        cursor = B2EventCursor(test_inputs)
        for grid in range(max_grid):
            t_next = (grid + 1) * DT_MIN
            divisions, disappear = cursor.pop_until(t_next)
            old_frame = frame
            features = None
            if divisions or len(old_frame.attrs.keys) > len(disappear):
                features = encode_frame(old_frame, self.group, self.envelope_axes, pos=old_frame.pos)
            if divisions:
                if self.division == "m2":
                    first, second = self._sample_m2_divisions(
                        old_frame, divisions, self.envelope_axes, torch_rng, features=features
                    )
                else:
                    first, second = self._sample_l2_divisions(
                        test_inputs, old_frame, divisions, np_rng, mean=self.sampling_mode == "all_mean"
                    )
            else:
                first = np.empty((0, 3), dtype=np.float64)
                second = np.empty((0, 3), dtype=np.float64)

            new_attrs, kept_idx = apply_lineage_step(old_frame.attrs, divisions, disappear)
            kept_pos = old_frame.pos[kept_idx]
            if len(kept_idx):
                if self.migration == "l2_velocity":
                    assert self.migration_plug is not None
                    kept_keys = [old_frame.attrs.keys[int(i)] for i in kept_idx]
                    kept_pos = kept_pos + self.migration_plug.displacement(kept_keys, test_inputs.cell_lifespans)
                else:
                    assert self.migration_op is not None and mig_rng is not None and features is not None
                    z_scale = 0.0 if self.sampling_mode in {"migration_mean", "all_mean"} else 1.0
                    kept_pos = kept_pos + self.migration_op.sample(features, kept_idx, mig_rng, z_scale=z_scale)
            daughter_pos = np.stack([first, second], axis=1).reshape((-1, 3)) if divisions else np.empty((0, 3), dtype=np.float64)
            raw_pos = np.concatenate([kept_pos, daughter_pos], axis=0)
            pos = raw_pos - raw_pos.mean(axis=0, keepdims=True)
            frame = FrameState(test_inputs.embryo, grid + 1, t_next, new_attrs, pos)
            trajectory.append(frame)
        return trajectory

    def sample(self, test_inputs: B2TestInputs, M: int, seeds: list[int]) -> pd.DataFrame:
        sample_start = time.perf_counter()
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")
        queries_by_grid, _ = self._check_grid(test_inputs)
        rows: list[tuple[int, str, float, float, float, float]] = []
        for sample_id, seed in enumerate(seeds):
            for grid, frame in enumerate(self.rollout_trajectory(test_inputs, int(seed))):
                if grid in queries_by_grid:
                    self._append_queries(rows, sample_id, queries_by_grid[grid], frame.attrs.keys, frame.pos)
        output = pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
        self.last_sample_seconds[(self.group, self.division)] = (
            self.last_sample_seconds.get((self.group, self.division), 0.0)
            + time.perf_counter() - sample_start
        )
        return output

    def start_b1(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("3b")

