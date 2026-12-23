"""Empirical graph generators and proper scores on a fixed root-edge support."""

import numpy as np
from scipy.spatial.distance import pdist

from .exam_a_arms import THRESHOLD

GENERATORS = ("G0", "G1", "G2", "G2c")
N_SAMPLES = 200


def sample_graphs(training, offset, rng, n_samples=N_SAMPLES):
    """Sample empirical residuals; the conditional arm shares the joint draw."""
    n_train, n_edges = training.shape
    template = training.mean(axis=0)
    residuals = training - template
    marginal = rng.integers(n_train, size=(n_samples, n_edges))
    joint = rng.integers(n_train, size=n_samples)
    vectors = {
        "G0": np.broadcast_to(template, (n_samples, n_edges)),
        "G1": template + residuals[marginal, np.arange(n_edges)],
        "G2": template + residuals[joint],
        "G2c": template + offset + residuals[joint],
    }
    samples = {k: np.where(v >= THRESHOLD, v, 0.) for k, v in vectors.items()}
    return samples, {"G1": marginal, "G2": joint, "G2c": joint}


def jaccard_distances(vectors):
    i, j = np.triu_indices(len(vectors), 1)
    l1 = pdist(vectors, metric="cityblock")
    totals = vectors.sum(axis=1)
    union = (totals[i] + totals[j] + l1) / 2
    return np.divide(l1, union, out=np.full_like(l1, np.nan), where=union > 0)


def dispersion(vectors):
    distances = jaccard_distances(vectors)
    valid = distances[np.isfinite(distances)]
    return float(np.median(valid)) if len(valid) else np.nan


def score_graphs(samples, observation):
    """Return scores and the per-draw energy contributions."""
    i, j = np.triu_indices(samples.shape[1], 1)
    # Chunk edge pairs so the largest window doesn't allocate an M × edges² tensor.
    variogram_sum = 0.
    for start in range(0, len(i), 4096):
        edges_i, edges_j = i[start:start + 4096], j[start:start + 4096]
        differences = np.abs(samples[:, edges_i] - samples[:, edges_j])
        np.sqrt(differences, out=differences)
        expected = differences.mean(axis=0)
        actual = np.sqrt(np.abs(observation[edges_i] - observation[edges_j]))
        variogram_sum += float(np.square(actual - expected).sum())

    n = len(samples)
    a, b = np.triu_indices(n, 1)
    pair_distances = pdist(samples)
    mean_distance = (np.bincount(a, pair_distances, minlength=n)
                     + np.bincount(b, pair_distances, minlength=n)) / n
    actual_distance = np.linalg.norm(samples - observation, axis=1)
    scores = dict(variogram=variogram_sum / len(i) if len(i) else np.nan,
                  energy=float((actual_distance - mean_distance / 2).mean()),
                  dispersion=dispersion(samples))
    return scores, dict(distance_observed=actual_distance, mean_distance_sample=mean_distance)
