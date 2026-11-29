"""Joint cell resampling must reproduce row-level metrics."""

import numpy as np

from audit.fairlearn_compare import fairness_metrics
from audit.fairness_metrics import compute_all_metrics
from audit.fast_bootstrap import (
    between_group_metrics,
    draw_counts,
    group_stats,
    joint_cells,
    percentile_interval,
    reference_metrics,
)


def _data():
    rng = np.random.default_rng(13)
    y, a, b = rng.integers(0, 2, size=(3, 2000))
    return y, {"a": a, "b": b}, rng.integers(0, 4, size=len(y))


def _assert_between(stats, y, pred, groups, n_groups):
    actual = between_group_metrics(stats)
    expected = fairness_metrics(y, pred, groups, n_groups)
    for metric, values in actual.items():
        np.testing.assert_allclose(values, [expected[metric]], atol=1e-12, rtol=0)


def _assert_reference(stats, y, pred, groups):
    actual = reference_metrics(stats, rule="highest_rate")
    expected = compute_all_metrics(y, pred, groups)
    for metric, values in actual.items():
        # The row-level table rounds its point estimates to four decimals.
        np.testing.assert_allclose(values[0], expected[metric], atol=0.000050000001, rtol=0)


def test_observed_between_group_metrics_match_row_metrics():
    y, preds, groups = _data()
    cells, n_cells, decode = joint_cells(y, preds, groups, 4)
    _, observed = draw_counts(cells, n_cells, n_boot=1, seed=12)
    for key, pred in preds.items():
        _assert_between(group_stats(observed, decode, key), y, pred, groups, 4)


def test_observed_reference_metrics_match_row_metrics():
    y, preds, groups = _data()
    cells, n_cells, decode = joint_cells(y, preds, groups, 4)
    observed = np.bincount(cells, minlength=n_cells)
    for key, pred in preds.items():
        _assert_reference(group_stats(observed, decode, key), y, pred, groups)


def test_explicit_row_resample_matches_its_cell_counts():
    y, preds, groups = _data()
    cells, n_cells, decode = joint_cells(y, preds, groups, 4)
    idx = np.random.default_rng(21).integers(0, len(y), size=len(y))
    counts = np.bincount(cells[idx], minlength=n_cells)
    for key, pred in preds.items():
        stats = group_stats(counts, decode, key)
        _assert_between(stats, y[idx], pred[idx], groups[idx], 4)
        _assert_reference(stats, y[idx], pred[idx], groups[idx])


def test_accuracy_bootstrap_matches_binomial_standard_deviation():
    y, preds, groups = _data()
    cells, n_cells, decode = joint_cells(y, preds, groups, 4)
    draws, _ = draw_counts(cells, n_cells, n_boot=2000, seed=42)
    accuracy = between_group_metrics(group_stats(draws, decode, "a"))["accuracy"]
    p = np.mean(y == preds["a"])
    np.testing.assert_allclose(accuracy.std(ddof=1), np.sqrt(p * (1 - p) / len(y)), rtol=0.10)


def test_reference_tie_uses_first_present_group_and_ignores_empty_groups():
    y = np.array([1, 0, 1, 0])
    pred = np.array([1, 0, 0, 1])
    groups = np.array([1, 1, 2, 2])
    cells, n_cells, decode = joint_cells(y, {"model": pred}, groups, 3)
    counts = np.bincount(cells, minlength=n_cells)
    stats = group_stats(counts, decode, "model")
    metrics = reference_metrics(stats, rule="highest_rate")
    np.testing.assert_allclose(metrics["dir"], [[np.nan, 1, 1]])
    np.testing.assert_allclose(metrics["eod"], [[np.nan, 0, 1]])
    lo, hi = percentile_interval(metrics["eod"])
    np.testing.assert_allclose(lo, [np.nan, 0, 1])
    np.testing.assert_allclose(hi, lo)
