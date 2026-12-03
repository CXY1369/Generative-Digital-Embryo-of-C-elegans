"""Fold-local diagnostics for causal anchor deviations and cell geometry."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from embryo4d.models.features import FrameState


def eta_fingerprint(
    states: Sequence[FrameState],
    dd_by_state: Sequence[np.ndarray],
    moving_by_state: Sequence[np.ndarray],
    band: tuple[float, float] = (0.8, 1.25),
    whiten: bool = False,
    *,
    graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Pool relative radial and transverse innovations from fixed contact graphs."""
    from embryo4d.models.noise_prior import bond_graph

    values = [np.asarray(dd, dtype=np.float64) for dd in dd_by_state]
    if len(values) != len(states) or len(moving_by_state) != len(states):
        raise ValueError("states, displacement arrays, and moving indices must align")
    if graphs is not None and len(graphs) != len(states):
        raise ValueError("cached graphs must align with states")
    if any(dd.shape != (len(moving), 3) for dd, moving in zip(values, moving_by_state, strict=True)):
        raise ValueError("displacements must have one 3-vector per moving cell")

    n_zero_axes = 0
    if whiten and any(len(dd) for dd in values):
        sigma = np.concatenate(values, axis=0).std(axis=0)
        n_zero_axes = int(np.count_nonzero(sigma == 0.0))
        sigma[sigma == 0.0] = 1.0
        values = [dd / sigma for dd in values]

    radial = []
    transverse = []
    variances = []
    skipped = 0
    for i, (state, dd, moving) in enumerate(zip(states, values, moving_by_state, strict=True)):
        variance = float(dd.var(axis=0).mean()) if len(dd) else 0.0
        if variance == 0.0:
            skipped += 1
            continue
        variances.append(variance)
        pairs, distances, directions = bond_graph(state.pos, moving) if graphs is None else graphs[i]
        contact = (distances >= band[0]) & (distances < band[1])
        ixs, jxs = pairs[contact].T
        unit = directions[contact]
        relative = dd[ixs] - dd[jxs]
        along = np.einsum("ij,ij->i", relative, unit)
        orthogonal = relative - along[:, None] * unit
        radial.append(along)
        transverse.append(np.einsum("ij,ij->i", orthogonal, orthogonal) / 2.0)

    n_pairs = sum(map(len, radial))
    eta_par = eta_perp = ratio = float("nan")
    if n_pairs:
        variance_scale = 2.0 * float(np.mean(variances))
        eta_par = float(np.var(np.concatenate(radial)) / variance_scale)
        eta_perp = float(np.mean(np.concatenate(transverse)) / variance_scale)
        if eta_perp > 0.0:
            ratio = eta_par / eta_perp
    return {
        "eta_par": eta_par, "eta_perp": eta_perp, "ratio": ratio, "n_pairs": n_pairs,
        "n_states": len(variances), "n_skipped": skipped, "n_zero_axes": n_zero_axes,
    }
