"""
Bias detector: applies screening thresholds to fairness metrics and
returns a structured list of findings with severity levels.

Screening thresholds (rules of thumb, not legal tests):
  - Disparate Impact < 0.8  ->  FOUR_FIFTHS_FLAG   (Critical)
  - DPD > 0.1               ->  FAIRNESS_WARNING   (High)
  - EOD > 0.1               ->  EOD_WARNING        (High)

The 0.8 floor is the "four-fifths rule" of the EEOC Uniform Guidelines on
Employee Selection Procedures (29 CFR 1607.4(D)). It is used here as a
screening signal only; a finding is not a legal finding under the EEOC
guidelines, ECOA or any other law.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from audit.fairness_metrics import bootstrap_intervals, compute_all_metrics, largest_group


class Severity(str, Enum):
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    INFO = "Info"


class FindingCode(str, Enum):
    FOUR_FIFTHS_FLAG = "FOUR_FIFTHS_FLAG"
    FAIRNESS_WARNING = "FAIRNESS_WARNING"
    EOD_WARNING = "EOD_WARNING"
    INFO = "INFO"


# Screening thresholds
DIR_FOUR_FIFTHS_THRESHOLD = 0.80   # below this the four-fifths rule of thumb flags the group
DPD_WARNING_THRESHOLD = 0.10
EOD_WARNING_THRESHOLD = 0.10
# Equalized-odds breaches are confirmed (FAIL) only for a group with at least this
# many rows of each label: TPR and FPR are estimated from the positives and the
# negatives alone, and percentile intervals on a handful of labels were too narrow
# in simulation. Selection-rate checks (disparate impact, demographic
# parity) need no labels, so this minimum does not apply to them.
MIN_LABEL_COUNT = 30
LABEL_MIN_METRICS = ("eod",)
# Every non-reference group is tested, so the intervals that decide FAIL are
# Bonferroni-corrected: level 1 - ALPHA / (number of non-reference groups).
ALPHA = 0.05
# Draws for the corrected intervals; a 0.3% tail needs several thousand draws.
N_BOOT = 4000
# Selection-rate breaches must also clear an exact (Clopper-Pearson) bound on the
# group's own selection rate at the same level. The percentile bootstrap is too
# narrow for groups with few rows; at a true DI of exactly 0.80 groups under 100
# rows were flagged about three times as often as the nominal rate in simulations
# on development seeds (CHANGES.md, Round 3). The guard needs no labels.
EXACT_GUARD_METRICS = ("dir", "dpd")
METRIC_KEYS = {"Disparate Impact Ratio": "dir", "Demographic Parity Difference": "dpd",
               "Equalized Odds Difference": "eod"}


def exact_rate_bounds(selected: int, n: int, level: float) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval for a selection rate of selected / n."""
    from scipy.stats import beta

    tail = (1 - level) / 2
    lo = 0.0 if selected == 0 else float(beta.ppf(tail, selected, n - selected + 1))
    hi = 1.0 if selected == n else float(beta.ppf(1 - tail, selected + 1, n - selected))
    return lo, hi


def _exact_guard(key: str, row, reference_rate: float, threshold: float, level: float) -> bool:
    """True when the breach also holds at the exact bound of the group's selection rate."""
    lo, hi = exact_rate_bounds(int(row["n_selected"]), int(row["n"]), level)
    if key == "dir":
        return reference_rate > 0 and hi / reference_rate < threshold
    rate = row["n_selected"] / row["n"]
    return (reference_rate - hi > threshold) if rate < reference_rate else (lo - reference_rate > threshold)


def interval_level(n_groups: int, correction: str = "bonferroni", alpha: float = ALPHA) -> float:
    """Two-sided interval level used to confirm breaches among ``n_groups`` groups."""
    if correction not in ("bonferroni", "none"):
        raise ValueError(f"Unknown correction {correction!r}; choose 'bonferroni' or 'none'")
    tests = max(n_groups - 1, 1) if correction == "bonferroni" else 1
    return 1 - alpha / tests


@dataclass
class AuditFinding:
    """A single fairness screening finding."""
    code: FindingCode
    severity: Severity
    group: str
    protected_attribute: str
    metric_name: str
    metric_value: float
    threshold: float
    description: str
    recommendation: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "code": self.code.value,
            "severity": self.severity.value,
            "group": self.group,
            "protected_attribute": self.protected_attribute,
            "metric_name": self.metric_name,
            "metric_value": round(self.metric_value, 4),
            "threshold": self.threshold,
            "description": self.description,
            "recommendation": self.recommendation,
            "confirmed": self.extra.get("confirmed"),
        }


def detect_bias(
    metrics_df: pd.DataFrame,
    protected_attribute: str = "race",
    intervals: pd.DataFrame | None = None,
    min_label_count: int = MIN_LABEL_COUNT,
    label_min_metrics: tuple[str, ...] = LABEL_MIN_METRICS,
    exact_guard_metrics: tuple[str, ...] = EXACT_GUARD_METRICS,
) -> list[AuditFinding]:
    """
    Apply screening thresholds to a fairness metrics DataFrame.

    Args:
        metrics_df: Output of ``compute_all_metrics`` (indexed by group name).
        protected_attribute: Name of the protected attribute being audited.
        intervals: Optional output of ``bootstrap_intervals``. A finding whose
            interval still contains its threshold is kept but downgraded to
            Medium and marked inconclusive (``extra["confirmed"] = False``).
        min_label_count: Rows of each label a group needs before a breach of a
            metric in ``label_min_metrics`` can be confirmed.
        exact_guard_metrics: Selection-rate metrics whose breach must also hold
            at the exact binomial bound of the group's own selection rate.

    Returns:
        List of AuditFinding objects, sorted by severity (Critical first).
    """
    findings: list[AuditFinding] = []

    for group, row in metrics_df.iterrows():
        if row["is_reference"]:
            continue  # reference group is the baseline; skip

        # ── Disparate Impact Ratio (four-fifths rule of thumb) ─────────────
        dir_val = row["dir"]
        if not np.isnan(dir_val) and dir_val < DIR_FOUR_FIFTHS_THRESHOLD:
            findings.append(
                AuditFinding(
                    code=FindingCode.FOUR_FIFTHS_FLAG,
                    severity=Severity.CRITICAL,
                    group=str(group),
                    protected_attribute=protected_attribute,
                    metric_name="Disparate Impact Ratio",
                    metric_value=float(dir_val),
                    threshold=DIR_FOUR_FIFTHS_THRESHOLD,
                    description=(
                        f"Group '{group}' has a Disparate Impact Ratio of "
                        f"{dir_val:.3f}, below the {DIR_FOUR_FIFTHS_THRESHOLD} "
                        f"four-fifths rule of thumb (EEOC Uniform Guidelines, "
                        f"29 CFR 1607.4(D)). This is a statistical screening "
                        f"signal, not a legal finding."
                    ),
                    recommendation=(
                        "Investigate the cause (proxy features, label bias, "
                        "sampling). Compare mitigations such as reweighing, "
                        "in-processing constraints or group-specific thresholds, "
                        "and check the accuracy cost of each."
                    ),
                )
            )

        # ── Demographic Parity Difference ──────────────────────────────────
        dpd_val = row["dpd"]
        if dpd_val > DPD_WARNING_THRESHOLD:
            findings.append(
                AuditFinding(
                    code=FindingCode.FAIRNESS_WARNING,
                    severity=Severity.HIGH,
                    group=str(group),
                    protected_attribute=protected_attribute,
                    metric_name="Demographic Parity Difference",
                    metric_value=float(dpd_val),
                    threshold=DPD_WARNING_THRESHOLD,
                    description=(
                        f"Group '{group}' has a Demographic Parity Difference "
                        f"of {dpd_val:.3f} (threshold: {DPD_WARNING_THRESHOLD}). "
                        f"The model produces meaningfully different approval rates "
                        f"across protected groups."
                    ),
                    recommendation=(
                        "Review feature engineering for proxy variables correlated "
                        "with protected attributes. Consider in-processing fairness "
                        "constraints or pre-processing reweighing."
                    ),
                )
            )

        # ── Equalized Odds Difference ──────────────────────────────────────
        eod_val = row["eod"]
        if eod_val > EOD_WARNING_THRESHOLD:
            findings.append(
                AuditFinding(
                    code=FindingCode.EOD_WARNING,
                    severity=Severity.HIGH,
                    group=str(group),
                    protected_attribute=protected_attribute,
                    metric_name="Equalized Odds Difference",
                    metric_value=float(eod_val),
                    threshold=EOD_WARNING_THRESHOLD,
                    description=(
                        f"Group '{group}' has an Equalized Odds Difference of "
                        f"{eod_val:.3f} (threshold: {EOD_WARNING_THRESHOLD}). "
                        f"The model's error rates differ significantly between "
                        f"groups, meaning qualified applicants in the affected "
                        f"group are denied at a higher rate."
                    ),
                    recommendation=(
                        "Apply post-processing threshold calibration per group, "
                        "or use in-processing methods (e.g. fairlearn's "
                        "EqualizedOdds constraint) during model training."
                    ),
                )
            )

    if intervals is not None:
        level = intervals.attrs.get("level", 0.95)
        ref_row = metrics_df.loc[metrics_df["is_reference"]].iloc[0]
        for f in findings:
            key = METRIC_KEYS[f.metric_name]
            lo, hi = intervals.loc[f.group, f"{key}_lo"], intervals.loc[f.group, f"{key}_hi"]
            # dir breaches when it is too low, dpd/eod when too high
            confirmed = bool(hi < f.threshold) if key == "dir" else bool(lo > f.threshold)
            row = metrics_df.loc[next(g for g in metrics_df.index if str(g) == f.group)]
            n_pos = int(row["n_pos"]) if "n_pos" in row else None
            n_neg = int(row["n"]) - n_pos if n_pos is not None else None
            too_small = (key in label_min_metrics and n_pos is not None
                         and min(n_pos, n_neg) < min_label_count)
            exact_ok = True
            if confirmed and key in exact_guard_metrics and "n_selected" in row:
                exact_ok = _exact_guard(key, row, ref_row["n_selected"] / ref_row["n"], f.threshold, level)
            f.extra["confirmed"] = confirmed and not too_small and exact_ok
            if too_small:
                f.severity = Severity.MEDIUM
                f.description += (
                    f" Inconclusive: the group has {n_pos} positive and {n_neg} negative "
                    f"labels; at least {min_label_count} of each are needed to confirm an "
                    f"error-rate breach."
                )
            elif not confirmed:
                f.severity = Severity.MEDIUM
                f.description += (
                    f" Inconclusive: the {level:.1%} bootstrap interval [{lo:.3f}, {hi:.3f}] "
                    f"includes the threshold."
                )
            elif not exact_ok:
                f.severity = Severity.MEDIUM
                f.description += (
                    f" Inconclusive: the bootstrap interval clears the threshold, but the exact "
                    f"{level:.1%} binomial bound on the group's {int(row['n_selected'])} of "
                    f"{int(row['n'])} selections does not."
                )

    # Sort: Critical → High → Medium → Info
    _order = {Severity.CRITICAL: 0, Severity.HIGH: 1, Severity.MEDIUM: 2, Severity.INFO: 3}
    findings.sort(key=lambda f: _order[f.severity])
    return findings


def audit_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    sensitive: np.ndarray | pd.Series,
    protected_attribute: str = "race",
    rule: str = "largest",
    fixed_reference: bool = True,
    min_label_count: int = MIN_LABEL_COUNT,
    label_min_metrics: tuple[str, ...] = LABEL_MIN_METRICS,
    correction: str = "bonferroni",
    n_boot: int = N_BOOT,
    exact_guard_metrics: tuple[str, ...] = EXACT_GUARD_METRICS,
) -> tuple[pd.DataFrame, pd.DataFrame, list[AuditFinding]]:
    """Metrics, bootstrap intervals and findings for one set of predictions.

    ``rule`` picks the reference group: "largest" (most rows, the default) or
    "highest_rate" (the 4/5ths-rule convention). By default the reference is
    held fixed in every bootstrap draw; group size does not depend on outcomes,
    so the largest group needs no re-selection. ``fixed_reference=False``
    re-applies the rule inside each draw. The intervals have level
    ``interval_level(n_groups, correction)``, stored in ``intervals.attrs``.
    """
    sensitive = np.asarray(sensitive)
    reference = largest_group(sensitive) if rule == "largest" else None
    metrics_df = compute_all_metrics(y_true, y_pred, sensitive, reference_group=reference)
    point_ref = metrics_df.index[metrics_df["is_reference"]][0]
    level = interval_level(len(metrics_df), correction)
    intervals = bootstrap_intervals(y_true, y_pred, sensitive, n_boot=n_boot, rule=rule,
                                    reference_group=point_ref if fixed_reference else None,
                                    level=level)
    intervals.attrs.update(level=level, correction=correction, n_boot=n_boot)
    findings = detect_bias(metrics_df, protected_attribute, intervals, min_label_count,
                           label_min_metrics, exact_guard_metrics)
    return metrics_df, intervals, findings


METRIC_RULES = {
    "dir": lambda v: np.isnan(v) or v >= DIR_FOUR_FIFTHS_THRESHOLD,
    "dpd": lambda v: v <= DPD_WARNING_THRESHOLD,
    "eod": lambda v: v <= EOD_WARNING_THRESHOLD,
}


def passes(row) -> bool:
    """True when every point estimate meets its threshold."""
    return all(METRIC_RULES[k](row[k]) for k in METRIC_RULES)


def group_status(group, row, findings) -> str:
    """PASS, FAIL (a breach confirmed by its interval) or INCONCLUSIVE."""
    if passes(row):
        return "PASS"
    mine = [f for f in findings if f.group == str(group)]
    return "FAIL" if any(f.extra.get("confirmed", True) for f in mine) else "INCONCLUSIVE"


def run_full_detection(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    sensitive: np.ndarray | pd.Series,
    protected_attribute: str = "race",
) -> tuple[pd.DataFrame, list[AuditFinding]]:
    """
    Convenience wrapper: compute metrics then detect bias in one call.

    Returns:
        (metrics_df, findings_list)
    """
    metrics_df, _, findings = audit_predictions(y_true, y_pred, sensitive, protected_attribute)
    return metrics_df, findings


def findings_summary(findings: list[AuditFinding]) -> dict[str, int]:
    """Return count of findings by severity."""
    counts: dict[str, int] = {s.value: 0 for s in Severity}
    for f in findings:
        counts[f.severity.value] += 1
    return counts


if __name__ == "__main__":
    # Quick integration test. train_models lives outside the shipped package, so skip
    # cleanly when it is absent instead of raising ModuleNotFoundError.
    import numpy as np
    from audit.data_generator import generate_dataset

    try:
        from audit.model_trainer import train_models
    except ModuleNotFoundError:
        import sys

        print("Skipping self-test: audit.model_trainer is not available in this checkout.")
        sys.exit(0)

    df = generate_dataset(n_samples=2000)
    result = train_models(df, save=False)
    y_pred = result["biased_model"].predict(result["X_test"])
    y_true = result["y_test"].values
    sensitive = result["s_test"].values

    metrics_df, findings = run_full_detection(y_true, y_pred, sensitive)
    print("\n[Fairness Metrics]")
    print(metrics_df.round(3))
    print(f"\n[Findings] ({len(findings)} total)")
    for f in findings:
        print(f"  [{f.severity.value}] {f.code.value} — {f.group}: {f.metric_name}={f.metric_value:.3f}")
    print("\n[Summary]", findings_summary(findings))
