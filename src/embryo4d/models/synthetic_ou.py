"""Synthetic named-cell OU data used by the M2 direction-A precheck."""

from __future__ import annotations

from itertools import product

import numpy as np

from embryo4d.models.features import (
    DT_MIN,
    GROUPS,
    CellAttrs,
    DivisionSamples,
    FrameState,
    MigrationSamples,
    TrainingSet,
)


OU_BETA = np.array([-0.0426, -0.0456, -0.0235], dtype=np.float64)
OU_NOISE_STD = np.array([0.42, 0.36, 0.40], dtype=np.float64)
SYN_ENVELOPE_AXES = np.array([25.0, 17.0, 15.0], dtype=np.float64)


def synthetic_keys(n_letters: int) -> tuple[str, ...]:
    """Return ``AB`` followed by all a/p lineage paths, in sorted order."""
    if int(n_letters) != n_letters or n_letters < 0:
        raise ValueError("n_letters must be a non-negative integer")
    return tuple(sorted("AB" + "".join(path) for path in product("ap", repeat=int(n_letters))))


def _axis_array(value: np.ndarray | list[float] | tuple[float, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    return array


def make_canonical(
    keys: tuple[str, ...] | list[str],
    r2: np.ndarray | list[float] | tuple[float, ...],
    scale: np.ndarray | list[float] | tuple[float, ...],
    sigma_v: np.ndarray | list[float] | tuple[float, ...],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct additive-plus-residual canonical positions and drift velocities."""
    keys = tuple(str(key) for key in keys)
    if not keys or any(not key.startswith("AB") for key in keys):
        raise ValueError("keys must be non-empty AB lineage names")
    n_letters = len(keys[0]) - 2
    if any(len(key) != n_letters + 2 or any(letter not in "ap" for letter in key[2:]) for key in keys):
        raise ValueError("keys must have a common a/p lineage depth")
    r2 = _axis_array(r2, "r2")
    scale = _axis_array(scale, "scale")
    sigma_v = _axis_array(sigma_v, "sigma_v")
    if np.any((r2 < 0.0) | (r2 > 1.0)) or np.any(scale < 0.0) or np.any(sigma_v < 0.0):
        raise ValueError("r2 must be in [0, 1] and scales must be non-negative")

    rng = np.random.default_rng(seed)
    n_cells = len(keys)
    effects = rng.normal(size=(n_letters, 2, 3))
    tree = np.zeros((n_cells, 3), dtype=np.float64)
    for i, key in enumerate(keys):
        for depth, letter in enumerate(key[2:]):
            tree[i] += effects[depth, 0 if letter == "a" else 1]
    residual = rng.normal(size=(n_cells, 3))

    def standardize(array: np.ndarray) -> np.ndarray:
        centered = array - array.mean(axis=0, keepdims=True)
        std = centered.std(axis=0, ddof=0)
        if np.any(std <= 0.0):
            raise ValueError("canonical component has zero variance")
        return centered / std

    tree = standardize(tree)
    residual = standardize(residual)
    mu0 = scale[None, :] * (np.sqrt(r2)[None, :] * tree + np.sqrt(1.0 - r2)[None, :] * residual)
    mu0 -= mu0.mean(axis=0, keepdims=True)
    velocity = rng.normal(size=(n_cells, 3)) * sigma_v[None, :]
    velocity -= velocity.mean(axis=0, keepdims=True)
    return mu0, velocity


def canonical_at(mu0: np.ndarray, v: np.ndarray, k: int, k_mid: int = 72) -> np.ndarray:
    """Return the uncentered canonical position at integer frame ``k``."""
    return np.asarray(mu0, dtype=np.float64) + np.asarray(v, dtype=np.float64) * (int(k) - int(k_mid))


def make_ou_training_set(
    group: str,
    keys: tuple[str, ...] | list[str],
    mu0: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray | list[float] | tuple[float, ...],
    noise_std: np.ndarray | list[float] | tuple[float, ...],
    n_embryos: int,
    n_frames: int,
    seed: int,
    embryo_prefix: str = "syn",
) -> tuple[TrainingSet, np.ndarray]:
    """Generate centered named-cell OU trajectories and migration samples."""
    if group not in {"B2", "C2"}:
        raise ValueError(f"synthetic OU supports only B2 and C2, got {group!r}")
    keys = tuple(str(key) for key in keys)
    mu0 = np.asarray(mu0, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if mu0.shape != (len(keys), 3) or v.shape != (len(keys), 3):
        raise ValueError("mu0 and v must both have shape (n_cells, 3)")
    beta = _axis_array(beta, "beta")
    noise_std = _axis_array(noise_std, "noise_std")
    if np.any((1.0 + beta) ** 2 >= 1.0):
        raise ValueError("OU process must be stationary on every axis")
    if int(n_embryos) <= 0 or int(n_frames) <= 0:
        raise ValueError("n_embryos and n_frames must be positive")

    rng = np.random.default_rng(seed)
    n_cells = len(keys)
    sigma_eq = noise_std / np.sqrt(1.0 - (1.0 + beta) ** 2)
    attrs = CellAttrs(
        keys,
        np.zeros(n_cells, dtype=np.int64),
        np.zeros(n_cells, dtype=np.float64),
        np.ones(n_cells, dtype=bool),
    )
    frames: list[FrameState] = []
    frame_idx: list[int] = []
    cell_idx: list[int] = []
    deltas: list[np.ndarray] = []
    centered_deviations = np.empty((int(n_embryos), int(n_frames), n_cells, 3), dtype=np.float64)
    for embryo_no in range(int(n_embryos)):
        deviation = rng.normal(0.0, sigma_eq[None, :], size=(n_cells, 3))
        embryo = f"{embryo_prefix}{embryo_no:02d}"
        for frame_no in range(int(n_frames)):
            mu = canonical_at(mu0, v, frame_no)
            mu -= mu.mean(axis=0, keepdims=True)
            position = mu + deviation
            position -= position.mean(axis=0, keepdims=True)
            frame_idx_global = len(frames)
            frames.append(FrameState(embryo, frame_no, frame_no * DT_MIN, attrs, position.copy()))
            centered_deviations[embryo_no, frame_no] = position - mu
            if frame_no + 1 >= int(n_frames):
                continue
            next_deviation = deviation + beta[None, :] * deviation + rng.normal(
                0.0, noise_std[None, :], size=(n_cells, 3)
            )
            next_mu = canonical_at(mu0, v, frame_no + 1)
            next_mu -= next_mu.mean(axis=0, keepdims=True)
            next_position = next_mu + next_deviation
            next_position -= next_position.mean(axis=0, keepdims=True)
            for cell_no in range(n_cells):
                frame_idx.append(frame_idx_global)
                cell_idx.append(cell_no)
                deltas.append(next_position[cell_no] - position[cell_no])
            deviation = next_deviation

    delta = np.asarray(deltas, dtype=np.float64).reshape((-1, 3))
    empty_i = np.empty(0, dtype=np.int64)
    empty_v = np.empty((0, 3), dtype=np.float64)
    train = TrainingSet(
        GROUPS[group].mode,
        "centered",
        tuple(f"{embryo_prefix}{i:02d}" for i in range(int(n_embryos))),
        tuple(frames),
        MigrationSamples(np.asarray(frame_idx, dtype=np.int64), np.asarray(cell_idx, dtype=np.int64), delta),
        DivisionSamples(empty_i, empty_i, empty_v, empty_v),
        SYN_ENVELOPE_AXES.copy(),
        delta.std(axis=0, ddof=0),
    )
    return train, centered_deviations
