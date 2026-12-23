import pandas as pd
import pytest

from embryo4d.mainline.cpm_seamless_exam import compare_observations, select_scales
from embryo4d.mainline.exam_a_arms import Prediction


def prediction(area, volumes):
    return Prediction(set(volumes), {("A", "B"): area} if area is not None else {},
                      {name: {"volume": v, "sphericity": 0.5, "elongation": 1.}
                       for name, v in volumes.items()})


def test_comparison_matches_physical_units_across_representations():
    active = {1: {"A", "B", "C"}, 2: {"A", "B", "C"}}
    old = {1: prediction(4., {"A": 2., "B": 2., "C": 1.}),
           2: prediction(8., {"A": 4., "B": 1., "C": 3.})}
    new = {1: prediction(4., {"A": 2., "B": 2.}),
           2: prediction(4., {"A": 2., "B": 2.})}
    rows = compare_observations(active, (), 1, 1, 2, {"original": old, "seamless": new})
    by_key = {(r["representation"], r["metric"]): r for r in rows}
    assert by_key["original", "volume_relative"]["value"] == 0.75
    assert by_key["original", "volume_relative"]["signed"] == 0.25
    assert by_key["original", "volume_relative"]["n_units"] == 2
    assert by_key["original", "jaccard"]["value"] == 0.5
    assert by_key["seamless", "jaccard"]["value"] == 0.


def test_scales_require_every_applicable_perturbation_and_equal_embryo_weight():
    rows = []
    for metric in ("jaccard", "neighbor_tv", "sphericity", "elongation", "volume_relative"):
        variants = {"shift_minus": 0.1, "shift_plus": 0.2}
        if metric in ("jaccard", "neighbor_tv"):
            variants |= {"threshold_1": 0.3, "threshold_4": 0.4}
        for perturbation, center in variants.items():
            for i in range(12):
                for value in [center] if i else [0.01] * 30:
                    rows.append(dict(metric=metric, series=perturbation, embryo=str(i), value=value))
    complete = pd.DataFrame(rows)
    scales, details = select_scales(complete)
    by_metric = scales.set_index("metric")
    assert by_metric.loc["jaccard", "value"] == 0.4
    assert by_metric.loc["volume_relative", "value"] == 0.2
    assert by_metric.loc["jaccard", "perturbation"] == "threshold_4"
    assert len(details) == 14
    missing = complete[~((complete.series == "threshold_4") & (complete.embryo == "0"))]
    with pytest.raises(ValueError, match="coverage"):
        select_scales(missing)
