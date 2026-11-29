"""Simulate the audit verdict: false FAILs, detection rate (power) and interval coverage.

Every simulated data set is audited by every rule variant, so the variants are
compared on the same data.
"""

from __future__ import annotations

import numpy as np

from audit.bias_detector import audit_predictions, group_status
from audit.fairness_metrics import bootstrap_intervals

# Test-split group sizes of UCI Adult sex x race (largest first).
ADULT_TEST_GROUP_SIZES = (5747, 2605, 475, 462, 200, 104, 55, 47, 39, 34)
SIZE_DESIGNS = {
    "two groups (2,000 + 500 rows)": (2000, 500),
    "Adult sex x race sizes (10 groups, 5,747 to 34 rows)": ADULT_TEST_GROUP_SIZES,
}
PLANTED_DI = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# The reference group has base rate 0.4, TPR 0.6 and FPR 0.1 (selection rate 0.30).
# Every other group has the same TPR and FPR, so the true equalized-odds gap is 0,
# and a base rate chosen so that its selection rate is 0.30 x DI. The true
# demographic-parity gap is 0.30 x (1 - DI), at most 0.06 when DI >= 0.8, so for
# DI >= 0.8 no threshold is truly breached and every FAIL is false.
REF_BASE, TPR, FPR = 0.4, 0.6, 0.1
# Unbiased designs that stress the equalized-odds check (labels near the minimum).
NULL_DESIGNS = {
    "null, Adult sizes, base rate 0.24": (ADULT_TEST_GROUP_SIZES, 0.24, 0.55, 0.07),
    "null, 3,000 + 11 x 110 rows (about 33 positives each)": ((3000,) + (110,) * 11, 0.3, 0.6, 0.1),
}
SIZE_BANDS = ((400, "groups of 400+ rows"), (100, "groups of 100-399 rows"), (0, "groups under 100 rows"))

# name: keyword arguments for audit_predictions
VARIANTS = {
    "round-2 rule: 30 labels for every check, per-group 95%": dict(
        min_label_count=30, label_min_metrics=("dir", "dpd", "eod"), correction="none", n_boot=1000,
        exact_guard_metrics=()),
    "30 labels for EOD only, per-group 95%, no exact guard": dict(
        min_label_count=30, label_min_metrics=("eod",), correction="none", n_boot=1000,
        exact_guard_metrics=()),
    "30 labels for EOD only, Bonferroni, no exact guard": dict(
        min_label_count=30, label_min_metrics=("eod",), correction="bonferroni", n_boot=4000,
        exact_guard_metrics=()),
    "current: 30 labels for EOD only, Bonferroni, exact guard": dict(
        min_label_count=30, label_min_metrics=("eod",), correction="bonferroni", n_boot=4000,
        exact_guard_metrics=("dir", "dpd")),
}
CURRENT = "current: 30 labels for EOD only, Bonferroni, exact guard"


def planted_base(di):
    """Base rate giving selection rate 0.30 x di with TPR 0.6 and FPR 0.1."""
    ref_selection = REF_BASE * TPR + (1 - REF_BASE) * FPR
    return (ref_selection * di - FPR) / (TPR - FPR)


def wilson(count, n, z=1.96):
    """95% Wilson interval for a binomial rate."""
    if n == 0:
        return float("nan"), float("nan")
    p = count / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def _simulate(sizes, base, tpr, fpr, n_sims, seed, variants):
    """Draw n_sims data sets and audit each with every variant.

    Returns per-variant counts: simulations with any FAIL, any INCONCLUSIVE, and
    FAIL counts per non-reference group, plus the metrics that caused the FAILs.
    """
    sizes = tuple(int(s) for s in sizes)
    n_groups = len(sizes)
    codes = np.repeat(np.arange(n_groups), sizes)
    names = np.array([f"{code:02d}" for code in range(n_groups)])
    sensitive = names[codes]
    base = np.broadcast_to(np.asarray(base, dtype=float), (n_groups,))
    rng = np.random.default_rng(seed)
    out = {name: {"any_fail": 0, "any_inconclusive": 0, "group_fail": np.zeros(n_groups, int),
                  "group_inconclusive": np.zeros(n_groups, int),
                  "fail_metric": {"dir": 0, "dpd": 0, "eod": 0}} for name in variants}
    for _ in range(n_sims):
        y = rng.binomial(1, base[codes])
        pred = rng.binomial(1, np.where(y == 1, tpr, fpr))
        for name, kwargs in variants.items():
            metrics, _, findings = audit_predictions(y, pred, sensitive, "group", **kwargs)
            counts = out[name]
            statuses = {}
            for group, row in metrics.iterrows():
                if row["is_reference"]:
                    continue
                statuses[group] = group_status(group, row, findings)
                if statuses[group] == "FAIL":
                    counts["group_fail"][int(group)] += 1
                elif statuses[group] == "INCONCLUSIVE":
                    counts["group_inconclusive"][int(group)] += 1
            counts["any_fail"] += "FAIL" in statuses.values()
            counts["any_inconclusive"] += "INCONCLUSIVE" in statuses.values()
            for f in findings:
                if f.extra.get("confirmed"):
                    key = {"Disparate Impact Ratio": "dir", "Demographic Parity Difference": "dpd",
                           "Equalized Odds Difference": "eod"}[f.metric_name]
                    counts["fail_metric"][key] += 1
    return sizes, out


def _rate(count, n):
    lo, hi = wilson(count, n)
    return {"rate": count / n, "lo": lo, "hi": hi, "count": int(count)}


def simulate_planted(design, di, n_sims, seed, variants=None):
    """One planted-disparity scenario: every non-reference group has true DI ``di``."""
    variants = VARIANTS if variants is None else variants
    sizes = SIZE_DESIGNS[design]
    base = [REF_BASE] + [planted_base(di)] * (len(sizes) - 1)
    sizes, out = _simulate(sizes, base, TPR, FPR, n_sims, seed, variants)
    rows = []
    others = np.arange(1, len(sizes))
    for name, counts in out.items():
        fails, unsure = counts["group_fail"], counts["group_inconclusive"]
        bands, unsure_bands = {}, {}
        for floor, label in SIZE_BANDS:
            upper = min([b for b, _ in SIZE_BANDS if b > floor], default=np.inf)
            members = [g for g in others if floor <= sizes[g] < upper]
            if members:
                bands[label] = _rate(int(fails[members].sum()), n_sims * len(members))
                unsure_bands[label] = _rate(int(unsure[members].sum()), n_sims * len(members))
        rows.append({
            "kind": "planted", "design": design, "true_di": di, "variant": name,
            "n_sims": n_sims, "seed": seed, "n_boot": variants[name]["n_boot"],
            "breach": di < 0.8,
            "any_fail": _rate(counts["any_fail"], n_sims),
            "group_fail": _rate(int(fails[others].sum()), n_sims * len(others)),
            "group_fail_by_size": bands,
            "any_inconclusive": _rate(counts["any_inconclusive"], n_sims),
            "group_inconclusive": _rate(int(unsure[others].sum()), n_sims * len(others)),
            "group_inconclusive_by_size": unsure_bands,
            "confirmed_findings_by_metric": counts["fail_metric"],
        })
    return rows


def simulate_null(design, n_sims, seed, variants=None):
    """An unbiased design: every group has the same base rate, TPR and FPR."""
    variants = VARIANTS if variants is None else variants
    sizes, base, tpr, fpr = NULL_DESIGNS[design]
    sizes, out = _simulate(sizes, base, tpr, fpr, n_sims, seed, variants)
    return [{
        "kind": "null", "design": design, "true_di": 1.0, "variant": name,
        "n_sims": n_sims, "seed": seed, "n_boot": variants[name]["n_boot"], "breach": False,
        "any_fail": _rate(counts["any_fail"], n_sims),
        "any_inconclusive": _rate(counts["any_inconclusive"], n_sims),
        "group_inconclusive": _rate(int(counts["group_inconclusive"][1:].sum()), n_sims * (len(sizes) - 1)),
        "confirmed_findings_by_metric": counts["fail_metric"],
    } for name, counts in out.items()]


def simulate_coverage(n_sims, seed):
    """Coverage of the per-group 95% and the Bonferroni-corrected intervals."""
    designs = [
        ([400, 400], [0.25, 0.1375], 0.9, 0.1),
        ([1000, 600, 300, 150, 80], [0.60, 0.40, 0.30, 0.20, 0.15], 0.8, 0.05),
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for sizes, base_rate, tpr, fpr in designs:
        n_groups = len(sizes)
        codes = np.repeat(np.arange(n_groups), sizes)
        sensitive = np.array([f"{code:02d}" for code in range(n_groups)])[codes]
        base = np.asarray(base_rate, dtype=float)
        selection = base * tpr + (1 - base) * fpr
        truth = np.column_stack([selection / selection[0], np.abs(selection[0] - selection)])[1:]
        per_group = np.zeros_like(truth, dtype=int)
        joint = 0
        for _ in range(n_sims):
            y = rng.binomial(1, base[codes])
            pred = rng.binomial(1, np.where(y == 1, tpr, fpr))
            plain = bootstrap_intervals(y, pred, sensitive, reference_group="00", n_boot=1000)
            _, corrected, _ = audit_predictions(y, pred, sensitive, "group", **VARIANTS[CURRENT])
            for frame, is_joint in ((plain, False), (corrected, True)):
                lo = frame[["dir_lo", "dpd_lo"]].to_numpy()[1:]
                hi = frame[["dir_hi", "dpd_hi"]].to_numpy()[1:]
                inside = (lo <= truth) & (truth <= hi)
                if is_joint:
                    joint += bool(inside.all())
                else:
                    per_group += inside
        for group in range(1, n_groups):
            for col, metric in enumerate(("DIR", "DPD")):
                rows.append({"kind": "coverage", "design": f"{n_groups} groups", "group": f"{group:02d}",
                             "metric": f"per-group 95% {metric} coverage", "n_sims": n_sims, "seed": seed,
                             "true_value": float(truth[group - 1, col]),
                             **_rate(int(per_group[group - 1, col]), n_sims)})
        rows.append({"kind": "coverage", "design": f"{n_groups} groups", "group": "all",
                     "metric": "corrected intervals cover every group's DIR and DPD", "n_sims": n_sims,
                     "seed": seed, **_rate(joint, n_sims)})
    return rows
