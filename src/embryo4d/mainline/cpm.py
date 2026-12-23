"""Three-dimensional Cellular Potts updates on a fixed six-neighbor lattice."""

import numpy as np


def _contact_delta(contact, old, new, neighbors):
    return (contact[new, neighbors] - contact[old, neighbors]).sum(axis=0)


def _volume_delta(coefficient, imbalance, old, new):
    # Changes to (V - V0)^2 for a removal and an addition, respectively.
    return (coefficient[old] * (1 - 2 * imbalance[old])
            + coefficient[new] * (1 + 2 * imbalance[new]))


class CPM:
    """Run seeded checkerboard sweeps with a bounded volume update batch.

    A Monte Carlo sweep offers one directed neighbor copy for every site inside
    the domain. A random color order lets the second parity see the updates in
    the first. Within a parity, targets cannot share a face. The contact-energy
    delta of a proposed copy is exact when it is applied. Volume costs use a
    shared snapshot for each batch of at most `batch_size` possible copies.
    Their net changes are applied before the next batch. This kinetic
    approximation and the asymmetric proposal probabilities of directed copies
    do not sample an exact Gibbs distribution.
    """

    def __init__(self, labels, domain, contact, temperature, volume_strength, seed, *, batch_size=1024):
        raw = np.asarray(labels)
        mask = np.asarray(domain, dtype=bool)
        if (raw.ndim != 3 or raw.shape != mask.shape or not mask.any()
                or not np.issubdtype(raw.dtype, np.integer) or raw.min() < 0):
            raise ValueError("expected nonnegative integer labels on a nonempty three-dimensional domain")
        if np.any(raw[~mask]):
            raise ValueError("nonzero label outside the domain")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be an explicit nonnegative integer")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not np.all(np.isfinite([temperature, volume_strength])) or min(temperature, volume_strength) < 0:
            raise ValueError("temperature and volume strength must be finite and nonnegative")
        size = int(raw.max()) + 1
        energy = np.asarray(contact, dtype=np.float64)
        if (energy.shape != (size, size) or not np.isfinite(energy).all()
                or not np.array_equal(energy, energy.T) or np.any(energy.diagonal())):
            raise ValueError("contact must be a finite symmetric matrix with zero diagonal and one row per label")
        targets = np.bincount(raw[mask].astype(np.intp, copy=False), minlength=size)
        if np.any(targets[1:] == 0):
            raise ValueError("cell labels must be dense and present at initialization")

        self._dtype = raw.dtype
        self._padded = np.full(tuple(n + 2 for n in raw.shape), -1, dtype=np.int32)
        interior = self._padded[1:-1, 1:-1, 1:-1]
        interior[mask] = raw[mask]
        self._grid = self._padded.ravel()
        self._contact = np.pad(energy, [(0, 1), (0, 1)])  # Last index: neutral wall.
        self._temperature = float(temperature)
        self._batch_size = batch_size
        self._targets = targets
        self._volumes = targets.copy()
        self._coefficient = np.zeros(size)
        self._coefficient[1:] = volume_strength / (2. * targets[1:])
        self._rng = np.random.default_rng(seed)

        z_stride = self._padded.shape[2]
        plane = self._padded.shape[1] * z_stride
        self._offsets = np.array([-plane, plane, -z_stride, z_stride, -1, 1])
        x, y, z = np.nonzero(mask)
        indices = (x + 1) * plane + (y + 1) * z_stride + z + 1
        parity = (x + y + z) % 2
        self._sites = tuple(indices[parity == color] for color in (0, 1))
        self._site_count = len(indices)
        self.mcs = self.attempts = self.accepted = 0

    def labels(self):
        """Return a copy of the current labeling in the input dtype and shape."""
        return np.maximum(self._padded[1:-1, 1:-1, 1:-1], 0).astype(self._dtype, copy=False)

    @property
    def volumes(self):
        """Current voxel counts, with medium counted only inside the shell."""
        return self._volumes.copy()

    def _turn(self, sites):
        if not len(sites):
            return
        # Consume the random stream before geometry-dependent filtering so
        # corresponding sites have common proposals across paired simulations.
        direction = self._rng.integers(0, 6, size=len(sites), dtype=np.int8)
        noise = self._rng.random(len(sites), dtype=np.float32)
        first_site = self._rng.integers(len(sites))
        reverse = bool(self._rng.integers(2))
        old = self._grid[sites]
        new = self._grid[sites + self._offsets[direction]]
        valid = (new >= 0) & (old != new)
        choices = np.flatnonzero(valid)
        if not len(choices):
            return
        shift = np.searchsorted(choices, first_site)
        choices = np.roll(choices, -shift)
        if reverse:
            choices = choices[::-1]
        indices, old, new = sites[choices], old[choices], new[choices]
        neighbors = self._grid[self._offsets[:, None] + indices]
        contact_change = _contact_delta(self._contact, old, new, neighbors)
        draws = noise[choices]
        for lower in range(0, len(indices), self._batch_size):
            block = slice(lower, lower + self._batch_size)
            before, after = old[block], new[block]
            delta = contact_change[block] + _volume_delta(
                self._coefficient, self._volumes - self._targets, before, after
            )
            accept = delta <= 0
            if self._temperature:
                accept |= draws[block] < np.exp(-np.maximum(delta, 0.) / self._temperature)
            if not accept.any():
                continue
            removals = np.bincount(before[accept], minlength=len(self._volumes))
            # Protect one voxel of each cell even when withdrawals are accepted in parallel.
            endangered = np.flatnonzero(removals[1:] >= self._volumes[1:]) + 1
            for label in endangered:
                loss = np.flatnonzero(accept & (before == label))
                accept[loss[self._volumes[label] - 1:]] = False
                removals[label] = self._volumes[label] - 1
            additions = np.bincount(after[accept], minlength=len(self._volumes))
            self._grid[indices[block][accept]] = after[accept]
            self._volumes += additions - removals
            self.accepted += int(additions.sum())

    def step(self, n=1):
        """Advance `n` MCS in place, keeping the seeded random stream continuous."""
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("steps must be a nonnegative integer")
        for _ in range(n):
            first = int(self._rng.integers(2))
            self._turn(self._sites[first])
            self._turn(self._sites[1 - first])
            self.mcs += 1
            self.attempts += self._site_count
