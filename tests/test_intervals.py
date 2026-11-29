"""Verdicts must separate real bias from sampling noise."""
import numpy as np
import pandas as pd

import app
from audit.bias_detector import (
    FindingCode, Severity, audit_predictions, detect_bias, group_status, interval_level,
    run_full_detection,
)
from audit.data_generator import generate_dataset
from audit.fairness_metrics import bootstrap_intervals


def _status_by_group(attribute):
    df = generate_dataset(n_samples=4000, random_state=42)
    y_true = df["loan_approved"].to_numpy(dtype=int)
    y_pred, _, _, _ = app._train_and_predict(df, "loan_approved", attribute)
    metrics, findings = run_full_detection(y_true, y_pred, df[attribute].astype(str).to_numpy(), attribute)
    return {g: app._status(g, r, findings) for g, r in metrics.iterrows() if not r["is_reference"]}


def test_injected_bias_is_confirmed():
    status = _status_by_group("race")
    assert status["Black"] == "FAIL" and status["Hispanic"] == "FAIL"


def test_attribute_without_injected_bias_does_not_fail():
    assert "FAIL" not in _status_by_group("gender").values()


def test_breach_inside_sampling_noise_is_inconclusive():
    n = 120
    sens = np.repeat(["A", "B"], n)
    y_true = np.tile([0, 1], n)
    # Both TPR and FPR differ by 7/60, so the point estimates breach 0.10.
    y_pred = np.repeat(np.r_[np.arange(n // 2) < 37, np.arange(n // 2) < 30], 2).astype(int)
    metrics, findings = run_full_detection(y_true, y_pred, sens, "grp")
    row = metrics.loc["B"]
    assert app._passes(row) is False
    assert app._status("B", row, findings) == "INCONCLUSIVE"
    group_findings = [f for f in findings if f.group == "B"]
    assert group_findings and all(f.extra["confirmed"] is False for f in group_findings)


def test_unconfirmed_finding_is_downgraded_and_explained():
    metrics = pd.DataFrame(
        {"is_reference": [True, False], "n": [100, 100], "approval_rate": [0.9, 0.7],
         "dpd": [0.0, 0.2], "eod": [0.0, 0.05], "dir": [1.0, 0.78]},
        index=["ref", "grp"],
    )
    wide = pd.DataFrame({f"{c}_{e}": [0.0, v] for c, (lo, hi) in
                         {"dir": (0.6, 0.95), "dpd": (0.05, 0.3), "eod": (0.0, 0.1)}.items()
                         for e, v in (("lo", lo), ("hi", hi))}, index=["ref", "grp"])
    found = detect_bias(metrics, "grp", wide)
    assert found and all(f.severity == Severity.MEDIUM and f.extra["confirmed"] is False for f in found)
    assert all("Inconclusive" in f.description for f in found)


def test_bootstrap_can_reselect_or_hold_the_reference():
    groups = np.repeat(["A", "B"], 40)
    y = np.tile([0, 1], 40)
    pred = np.tile([1, 1, 0, 0], 20)
    automatic = bootstrap_intervals(y, pred, groups, rule="highest_rate")
    fixed = bootstrap_intervals(y, pred, groups, reference_group="A")
    assert list(automatic.index) == list(fixed.index) == ["A", "B"]
    assert automatic.loc["A", "dir_lo"] < 1
    assert automatic.loc["B", "dir_hi"] == 1
    assert fixed.loc["A", "dir_lo"] == fixed.loc["A", "dir_hi"] == 1
    assert fixed.loc["B", "dir_hi"] > 1


def _audit_groups(groups):
    """Each group specifies positives, negatives, and selections within each label."""
    labels, predictions, names = [], [], []
    for name, (positives, negatives, tp, fp) in zip("ABCDEFGHIJ", groups):
        labels.append(np.arange(positives + negatives) < positives)
        predictions.append(np.r_[np.arange(positives) < tp, np.arange(negatives) < fp])
        names.append(np.repeat(name, positives + negatives))
    return audit_predictions(
        np.concatenate(labels).astype(int),
        np.concatenate(predictions).astype(int),
        np.concatenate(names),
    )


def test_bonferroni_interval_level_for_ten_groups():
    assert interval_level(10) == 1 - 0.05 / 9


def test_disparate_impact_can_fail_with_few_positive_labels():
    metrics, _, findings = _audit_groups([(1000, 1000, 300, 300), (10, 490, 1, 24)])
    assert group_status("B", metrics.loc["B"], findings) == "FAIL"
    assert any(f.group == "B" and f.code == FindingCode.FOUR_FIFTHS_FLAG
               and f.extra["confirmed"] for f in findings)


def test_equalized_odds_alone_is_inconclusive_with_few_positive_labels():
    metrics, intervals, findings = _audit_groups([(1000, 1000, 300, 300), (10, 490, 10, 140)])
    assert intervals.loc["B", "eod_lo"] > 0.10
    assert len(findings) == 1
    assert "at least 30 of each" in findings[0].description
    assert group_status("B", metrics.loc["B"], findings) == "INCONCLUSIVE"


def test_fifty_rows_with_zero_selections_can_fail():
    metrics, _, findings = _audit_groups([(1000, 1000, 300, 300), (10, 40, 0, 0)])
    assert group_status("B", metrics.loc["B"], findings) == "FAIL"


def test_exact_guard_blocks_zero_selection_breach_in_small_group():
    # Nine comparisons give the exact bound the same correction as the bootstrap.
    groups = [(10000, 10000, 2150, 2150), (10, 21, 0, 0)] + [(600, 600, 129, 129)] * 8
    metrics, intervals, findings = _audit_groups(groups)
    assert intervals.loc["B", "dir_hi"] == 0
    assert intervals.loc["B", "dpd_lo"] > 0.10
    guarded = [f for f in findings if f.group == "B" and "exact" in f.description]
    assert len(guarded) == 2
    assert group_status("B", metrics.loc["B"], findings) == "INCONCLUSIVE"
