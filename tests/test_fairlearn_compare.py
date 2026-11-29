"""Array-only checks for the held-out comparison."""

import warnings

import numpy as np
import pytest
from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)
from sklearn.metrics import accuracy_score

from audit.fairlearn_compare import (
    bootstrap, comparison_markdown, fairness_metrics, group_rates, run_comparison,
)
from audit.real_data import ADULT_FULL_CSV, load_adult, load_adult_full


def test_metrics_match_fairlearn():
    rng = np.random.default_rng(13)
    y, pred = rng.integers(0, 2, size=(2, 2000))
    groups = rng.integers(0, 3, size=2000)
    actual = fairness_metrics(y, pred, groups, 3)
    expected = {
        "accuracy": accuracy_score(y, pred),
        "dir": demographic_parity_ratio(y, pred, sensitive_features=groups),
        "dpd": demographic_parity_difference(y, pred, sensitive_features=groups),
        "eod": equalized_odds_difference(y, pred, sensitive_features=groups),
    }
    for metric in expected:
        np.testing.assert_allclose(actual[metric], expected[metric], atol=1e-12, rtol=0)


def test_undefined_rates_and_absent_groups():
    y = np.array([0, 0, 0, 1, 1, 1])
    pred = np.array([0, 1, 0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1, 2, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rates, tpr, fpr = group_rates(y, pred, groups, 4)
        metrics = fairness_metrics(y, pred, groups, 4)
    assert np.isnan(tpr[0])
    assert np.isnan(fpr[2])
    assert np.isnan(rates[3])
    assert np.isfinite(metrics["eod"])
    assert metrics == fairness_metrics(y, pred, groups, 3)


def test_bootstrap_paired_and_reproducible():
    rng = np.random.default_rng(7)
    y, pred = rng.integers(0, 2, size=(2, 2000))
    groups = rng.integers(0, 3, size=2000)
    args = (y, {"a": pred, "b": pred.copy()}, groups, 3)
    first = bootstrap(*args, n_boot=100, seed=9, paired=[("a", "b")])
    assert first == bootstrap(*args, n_boot=100, seed=9, paired=[("a", "b")])
    methods, differences = first
    for values in methods.values():
        for point, lo, hi in values.values():
            assert lo <= point <= hi
    for values in differences.values():
        for interval in values.values():
            assert interval == (0.0, 0.0, 0.0)


def test_comparison_markdown():
    metrics = {m: {"point": 0.8, "lo": 0.7, "hi": 0.9}
               for m in ("accuracy", "dir", "dpd", "eod")}
    result = {
        "attribute": "sex", "n_train": 80, "n_test": 20, "n_boot": 100,
        "rows": [{"key": key, "label": label, "uses_attribute_at_predict": uses, **metrics}
                 for key, label, uses in [("eg_dp", "Fairlearn DP", False),
                                           ("space_rw", "Reweighing", False)]],
        "paired": [{"a": "eg_dp", "b": "space_rw", **metrics}],
        "metric_definitions": {"accuracy": "Fraction correct"},
    }
    rendered = comparison_markdown(result)
    assert "sex — 5 numeric features, logistic regression — train: 80" in rendered
    assert "reused-data results" in rendered
    assert "0.800 [0.700, 0.900]" in rendered
    assert "Fairlearn DP minus Reweighing" in rendered
    assert "| Method minus Reweighing |" in rendered
    assert r"**\***" in rendered
    assert "CIs: percentile bootstrap over test rows, single split and seed" in rendered


def test_full_comparison_explains_missing_columns():
    with pytest.raises(ValueError, match="Full Adult features require columns:.*workclass"):
        run_comparison(load_adult(), "sex", features="full", base="lr", n_boot=50)


@pytest.mark.skipif(not ADULT_FULL_CSV.is_file(), reason="Full Adult CSV has not been built")
def test_full_features_run_for_all_logistic_methods():
    result = run_comparison(load_adult_full(), "sex", features="full", base="lr", n_boot=50)
    assert result["features"] == "full" and result["base"] == "lr"
    assert len(result["rows"]) == 8
    for row in result["rows"]:
        accuracy = row["accuracy"]["point"]
        assert isinstance(accuracy, float) and 0.5 < accuracy < 1


def test_compare_scorecard_matches_audit_on_the_same_race_holdout():
    import app
    from audit.real_data import ADULT_LABEL_COL, holdout_split

    adult = load_adult()
    preds, _, _, audit_test = app._train_and_predict(adult, ADULT_LABEL_COL, "race")
    _, test = holdout_split(adult[ADULT_LABEL_COL], adult["race"])
    np.testing.assert_array_equal(test, audit_test)
    rates = adult.iloc[test].assign(selected=preds[test]).groupby("race")["selected"].mean()
    _, comparison = app.compare_fairlearn("race")
    scorecard = next(row for row in comparison["rows"] if row["key"] == "space_baseline")
    assert round(scorecard["dir"]["point"], 6) == round(rates.min() / rates.max(), 6)
