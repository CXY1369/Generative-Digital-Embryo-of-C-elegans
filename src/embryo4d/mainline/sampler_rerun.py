"""Replay the frozen empirical graphs with a larger eligible window set."""

import numpy as np
import pandas as pd

from . import population_sampler as sampler, template_check as previous
from .contact_study import EMBRYOS
from .exam_a_arms import THRESHOLD
from .exam_a_arms_summary import SEED

GENERATORS = (*sampler.GENERATORS, "G1c")
MIN_TRAIN = 12
ALPHABET = "0123456789abcdef"
KEYS = ["embryo", "window", "representation"]


def conditioned_generators(training, offset, rng):
    graphs, ids = sampler.sample_graphs(training, offset, rng)
    # Apply the offset to the uncut draws, including subthreshold training values.
    template = training.mean(axis=0)
    residuals = training - template
    marginal = template + offset + residuals[ids["G1"], np.arange(training.shape[1])]
    graphs["G1c"] = np.where(marginal >= THRESHOLD, marginal, 0.)
    return graphs, ids | {"G1c": ids["G1"]}


def encode_draw(selected):
    return "".join(ALPHABET[i] for i in np.atleast_1d(selected))


def vector(text):
    return np.fromstring(text, sep=";")


def score_windows(targets, training):
    """Use the exact previous stage match, source indices, and fold random streams."""
    if len(targets) != 102 or targets.duplicated(KEYS).any():
        raise ValueError("expected the 51 A windows in both representations")
    if set(targets.embryo) != set(EMBRYOS):
        raise ValueError("invalid held-out cohort")
    windows, draws, coverage = [], [], []
    match = training.groupby(KEYS)
    for r in targets.itertuples(index=False):
        key = {k: getattr(r, k) for k in KEYS} | dict(pre=r.pre, post=r.post)
        group = match.get_group((r.embryo, r.window, r.representation))
        if set(group.donor) != set(EMBRYOS) - {r.embryo} or len(group) != 16:
            raise ValueError(f"{key}: invalid training cohort")
        eligible = group.loc[group.status.eq("ok")].sort_values("index")
        n = len(eligible)
        if list(eligible["index"]) != list(range(n)):
            raise ValueError(f"{key}: graph indices changed")
        status = "ok" if n >= MIN_TRAIN else "incomplete_training"
        observed = vector(r.observation)
        info = key | dict(status=status, n_train=n, n_edges=len(observed), full_training=n == 16)
        coverage.append(info | dict(train_embryos=";".join(eligible.donor)))
        if n < MIN_TRAIN:
            windows.extend(info | dict(generator=g) for g in GENERATORS)
            continue
        matrix = np.stack(eligible.areas.map(vector))
        if matrix.shape[1] != len(observed) or len(r.edges.split(";")) != len(observed):
            raise ValueError(f"{key}: target and training graph dimensions differ")
        offset = .5 * (vector(r.start) - vector(r.start_template))
        rng = np.random.default_rng(np.random.SeedSequence([
            SEED, EMBRYOS.index(r.embryo), r.window, previous.PRIMARY.index(r.representation)
        ]))
        samples, selected = conditioned_generators(matrix, offset, rng)
        ref_spread = sampler.dispersion(matrix)
        for name, synthetic in samples.items():
            scores, _ = sampler.score_graphs(synthetic, observed)
            windows.append(info | scores | dict(generator=name, training_dispersion=ref_spread))
            for i in range(len(synthetic)):
                indices = selected[name][i] if name in selected else ()
                draws.append(key | dict(generator=name, sample=i, donor_indices=encode_draw(indices)))
    return windows, draws, coverage


def check_full_subset(windows, draws, old_windows, old_draws):
    compare = [*KEYS, "generator"]
    subset = windows.loc[windows.full_training & windows.generator.isin(sampler.GENERATORS)]
    old = old_windows.loc[old_windows.status.eq("ok")]
    a = subset.set_index(compare).sort_index()
    b = old.set_index(compare).sort_index()
    if not a.index.equals(b.index) or len(a) != 20 * 2 * len(sampler.GENERATORS):
        raise ValueError("the 16-training-graph subset differs from the previous run")
    columns = ["n_train", "n_edges", "variogram", "energy", "dispersion", "training_dispersion"]
    np.testing.assert_allclose(a[columns], b[columns], rtol=1e-12, atol=1e-12)
    subset_draws = draws.merge(subset[compare], on=compare, validate="many_to_one")
    draw_keys = [*compare, "sample"]
    a_ids = subset_draws.set_index(draw_keys).sort_index()["donor_indices"]
    b_ids = old_draws.set_index(draw_keys).sort_index()["donor_indices"]
    pd.testing.assert_series_equal(a_ids, b_ids)
    return [dict(n_windows=20, n_score_rows=len(a), n_draw_rows=len(a_ids),
                 max_score_difference=float((a[columns] - b[columns]).abs().max().max()),
                 indices_identical=True)]
