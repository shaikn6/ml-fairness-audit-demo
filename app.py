"""
ML Fairness Audit — interactive demo.

The default input is the real UCI Adult dataset. Synthetic loan data and
uploaded CSVs are also supported.

See audit/__init__.py for changes to the adapted metrics code.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit.acs_report import load as load_acs_result, report_markdown, round3_markdown, tradeoff_figure
from audit.bias_detector import (
    DIR_FOUR_FIFTHS_THRESHOLD,
    DPD_WARNING_THRESHOLD,
    EOD_WARNING_THRESHOLD,
    MIN_LABEL_COUNT,
    audit_predictions,
    findings_summary,
    group_status,
    passes,
)
from audit.data_generator import generate_dataset
from audit.fairlearn_compare import (
    METRICS, bootstrap, comparison_markdown, run_comparison,
)
from audit.mitigation import MITIGATION_METHODS, mitigate_predictions
from audit.real_data import (
    ADULT_LABEL_COL,
    INTERSECTION_COL,
    add_intersection,
    holdout_split,
    load_adult,
    scorecard_feature_columns,
)

# Group names like "$0-$10K" are literal text, not LaTeX; without this a "$" in a
# label makes matplotlib raise a mathtext ParseException and the whole audit fails.
matplotlib.rcParams["text.parse_math"] = False

# ── Theme ──────────────────────────────────────────────────────────────────
PASS_COLOR = "#16a34a"
FAIL_COLOR = "#dc2626"
REF_COLOR = "#94a3b8"
WARN_COLOR = "#d97706"

_passes = passes
_status = group_status
_split_indices = holdout_split


def _train_and_predict(
    df: pd.DataFrame, label_col: str, attribute: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit on training rows and return all-row predictions, features and split."""
    feature_cols = scorecard_feature_columns(df, label_col, attribute)
    if not feature_cols:
        raise ValueError("No numeric feature columns available to train a model.")

    X_num = df[feature_cols].to_numpy(dtype=float)
    y = df[label_col].to_numpy(dtype=int)
    sensitive = df[attribute].astype(str).to_numpy()
    train_idx, test_idx = _split_indices(y, sensitive)
    categories = np.unique(sensitive[train_idx])
    onehot = pd.get_dummies(pd.Categorical(sensitive, categories=categories), dtype=float)
    X = np.column_stack([X_num, onehot])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X[train_idx], y[train_idx])
    return model.predict(X).astype(int), X_num, train_idx, test_idx


def _ci(intervals, group, metric: str) -> str:
    """Format a metric's bootstrap interval as ``[lo, hi]`` when available."""
    if intervals is None or group not in intervals.index:
        return ""
    lo, hi = intervals.loc[group, f"{metric}_lo"], intervals.loc[group, f"{metric}_hi"]
    if np.isnan(lo) or np.isnan(hi):
        return ""
    return f" [{lo:.2f}, {hi:.2f}]"


def _verdict_table(metrics_df: pd.DataFrame, findings, intervals=None) -> pd.DataFrame:
    rows = []
    for group, row in metrics_df.iterrows():
        is_reference = row["is_reference"]
        verdict = "BASELINE" if is_reference else _status(group, row, findings)
        if np.isnan(row["dir"]):
            dir_disp = "n/a"
        elif int(row["n_pos"]) == 0:
            # No approvals in this group: the ratio is 0 and its bootstrap CI collapses
            # to [0.00, 0.00], which is a degeneracy (every resample has zero positives),
            # not a real confidence interval — so omit the CI and say why.
            dir_disp = "0.000 (no approvals in group)"
        else:
            dir_disp = f"{row['dir']:.3f}" + _ci(intervals, group, "dir")
        # TPR needs positive-label rows and FPR needs negative-label rows; a group with
        # rows of only one label has an undefined equalized-odds gap, so show n/a rather
        # than a figure built on a rate that defaulted to 0.
        n_pos = int(row["n_pos"])
        eod_disp = ("n/a" if n_pos == 0 or n_pos == int(row["n"])
                    else f"{row['eod']:.3f}" + _ci(intervals, group, "eod"))
        rows.append(
            {
                "Group": f"{group} (reference)" if is_reference else str(group),
                "N": int(row["n"]),
                "Positives": int(row["n_pos"]),
                "Approval Rate": f"{row['approval_rate']:.3f}",
                "Disparate impact vs largest group (CI)": dir_disp,
                "Dem. parity diff vs largest group (CI)": f"{row['dpd']:.3f}" + _ci(intervals, group, "dpd"),
                "Equalized odds diff vs largest group (CI)": eod_disp,
                "Verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


def _bar_chart(metrics_df: pd.DataFrame, attribute: str, findings):
    groups = list(metrics_df.index)
    rates = metrics_df["approval_rate"].to_list()
    colors = []
    for _, row in metrics_df.iterrows():
        if row["is_reference"]:
            colors.append(REF_COLOR)
        else:
            status = _status(_, row, findings)
            colors.append({"PASS": PASS_COLOR, "FAIL": FAIL_COLOR}.get(status, WARN_COLOR))

    # A standalone figure avoids pyplot's shared registry during cache warm-up.
    fig = Figure(figsize=(7, 4.2), dpi=120)
    ax = fig.subplots()
    bars = ax.bar(groups, rates, color=colors, edgecolor="white", linewidth=1.2)
    ref_rate = float(
        metrics_df.loc[metrics_df["is_reference"], "approval_rate"].iloc[0]
    )
    ax.axhline(
        ref_rate * DIR_FOUR_FIFTHS_THRESHOLD,
        color=FAIL_COLOR,
        linestyle="--",
        linewidth=1.1,
        label=f"4/5ths floor ({DIR_FOUR_FIFTHS_THRESHOLD}× ref)",
    )
    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{rate:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Approval rate")
    ax.set_title(f"Approval rate by {attribute}", fontweight="bold")
    ax.set_ylim(0, max(rates) * 1.18 + 0.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def _summary_markdown(findings, metrics_df, attribute: str) -> str:
    counts = findings_summary(findings)
    n_audited = int((~metrics_df["is_reference"]).sum())
    statuses = [
        _status(g, row, findings)
        for g, row in metrics_df.iterrows()
        if not row["is_reference"]
    ]
    n_fail = statuses.count("FAIL")
    n_incl = statuses.count("INCONCLUSIVE")
    # When the reference group's approval rate is 0 the four-fifths ratio is undefined
    # (NaN), so an all-metrics-pass is vacuous: the model may simply approve nobody.
    # Do not certify fairness in that case — say so instead of showing a green PASS.
    ref_rate = float(metrics_df.loc[metrics_df["is_reference"], "approval_rate"].iloc[0])
    degenerate = ref_rate == 0
    if n_fail:
        overall, color = "FAIL — potential disparate impact detected", FAIL_COLOR
    elif degenerate:
        overall, color = ("INCONCLUSIVE — the reference group's approval rate is 0, so the "
                          "four-fifths ratio is undefined and fairness cannot be certified "
                          "(check whether the model is approving anyone)", WARN_COLOR)
    elif n_incl:
        overall, color = "INCONCLUSIVE — threshold breached, but within sampling noise or too few rows to confirm", WARN_COLOR
    else:
        overall, color = "PASS — no threshold breaches", PASS_COLOR

    lines = [
        f"### Audit verdict: <span style='color:{color}'>{overall}</span>",
        f"Protected attribute: **{attribute}** &nbsp;|&nbsp; "
        f"groups audited (vs reference): **{n_audited}** &nbsp;|&nbsp; "
        f"groups failing: **{n_fail}**"
        + (f" &nbsp;|&nbsp; inconclusive: **{n_incl}**" if n_incl else ""),
        "",
        f"**Findings** &nbsp; Critical (four-fifths rule): **{counts['Critical']}** &nbsp;|&nbsp; "
        f"High: **{counts['High']}**",
    ]
    if findings:
        # A group with rows of only one label has an undefined equalized-odds gap; report
        # n/a instead of the figure the engine built on a rate that defaulted to 0.
        eod_undefined = {
            str(g) for g, row in metrics_df.iterrows()
            if int(row["n_pos"]) == 0 or int(row["n_pos"]) == int(row["n"])
        }
        lines.append("")
        for f in findings[:6]:
            if f.metric_name == "Equalized Odds Difference" and f.group in eod_undefined:
                value = "n/a — equalized-odds gap undefined (the group has rows of only one label)"
            else:
                value = f"`{f.metric_value:.3f}` (threshold `{f.threshold}`)"
            lines.append(
                f"- **[{f.severity.value}] {f.code.value}** — group `{f.group}`: "
                f"{f.metric_name} = {value}"
            )
    return "\n".join(lines)


def _mitigation_values(X_num, sensitive, y_true, y_pred_base, method, train_idx, test_idx) -> dict:
    y_test, s_test, y_base = y_true[test_idx], sensitive[test_idx], y_pred_base[test_idx]
    groups, codes = np.unique(s_test, return_inverse=True)
    y_mit = mitigate_predictions(
        X_num[train_idx], sensitive[train_idx], y_true[train_idx],
        X_num[test_idx], s_test, method=method,
    )
    methods, differences = bootstrap(
        y_test, {"before": y_base, "after": y_mit}, codes, len(groups),
        n_boot=1000, seed=42, paired=[("after", "before")],
    )
    return {**methods, "difference": differences[("after", "before")], "n_test": len(test_idx)}


def _interval_cell(values) -> str:
    if not np.all(np.isfinite(values)):
        return "n/a"
    point, lo, hi = values
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def _mitigation_markdown(X_num, sensitive, y_true, y_pred_base, method, train_idx, test_idx) -> str:
    try:
        values = _mitigation_values(X_num, sensitive, y_true, y_pred_base, method, train_idx, test_idx)
    except ValueError as exc:
        return f"**Mitigation not applied:** {exc}"
    rows = [
        ("dir", "Min/max selection-rate ratio across groups", f"≥ {DIR_FOUR_FIFTHS_THRESHOLD}"),
        ("dpd", "Demographic Parity Diff", f"≤ {DPD_WARNING_THRESHOLD}"),
        ("eod", "Equalized Odds Diff", f"≤ {EOD_WARNING_THRESHOLD}"),
        ("accuracy", "Model accuracy", "—"),
    ]
    lines = [
        f"### Mitigation applied: {MITIGATION_METHODS[method]}",
        "",
        "Values in brackets are 95% bootstrap intervals.",
        "",
        "| Metric | Before | After | After minus Before (paired) | Pass rule |",
        "|---|---|---|---|---|",
    ]
    for metric, name, rule in rows:
        cells = [_interval_cell(values[key][metric]) for key in ("before", "after", "difference")]
        lines.append("| " + " | ".join([name, *cells, rule]) + " |")
    lines += [
        "",
        f"Before and After are both scored on the {values['n_test']:,} held-out rows.",
        "Before uses the protected attribute as a model input. CorrelationRemover and "
        "Reweighing fit the scorecard without it. ThresholdOptimizer also fits the scorecard "
        "without it, but uses it at prediction time to pick a group-specific threshold.",
    ]
    return "\n".join(lines)


def _benchmark_markdown(X_num, sensitive, y_true, y_pred_base, train_idx, test_idx, note="") -> str:
    y_test, s_test, y_base = y_true[test_idx], sensitive[test_idx], y_pred_base[test_idx]
    groups, codes = np.unique(s_test, return_inverse=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X_num[train_idx], y_true[train_idx])
    predictions = {"baseline": y_base, "blind": model.predict(X_num[test_idx])}
    labels = {"baseline": "Baseline scorecard (attribute as input)", "blind": "Attribute-blind LR"}
    errors = {}
    for method, label in MITIGATION_METHODS.items():
        if method == "none":
            continue
        labels[method] = label
        try:
            predictions[method] = mitigate_predictions(
                X_num[train_idx], sensitive[train_idx], y_true[train_idx],
                X_num[test_idx], s_test, method=method,
            )
        except ValueError as exc:
            errors[method] = str(exc).replace("|", r"\|").replace("\n", " ")

    intervals, _ = bootstrap(y_test, predictions, codes, len(groups), n_boot=1000, seed=42)

    rows = []
    for key, label in labels.items():
        uses = "Yes" if key in ("baseline", "threshold_optimizer") else "No"
        cells = [_interval_cell(intervals[key][metric]) for metric in METRICS] if key in intervals else ["n/a"] * 4
        rows.append("| " + " | ".join([label, *cells, uses, errors.get(key, "")]) + " |")

    lines = [
        "### Mitigation benchmark (95% CIs)",
        "",
        "| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict | Note |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"Scored on all {len(test_idx):,} held-out rows (20% split, seed 42), with "
        "1,000 shared bootstrap resamples (seed 42).",
        f"Pass rules: DIR ≥ {DIR_FOUR_FIFTHS_THRESHOLD}, DPD ≤ {DPD_WARNING_THRESHOLD}, "
        f"EOD ≤ {EOD_WARNING_THRESHOLD}.",
        "Accuracy is the fraction correct. DIR is min/max group selection rate, DPD is max "
        "minus min selection rate, and EOD is the larger of the group TPR and FPR ranges.",
        "Intervals cover test-row sampling on one split; they do not cover refitting.",
    ]
    if note:
        lines.extend(["", note])
    return "\n".join(lines)


def run_audit(df: pd.DataFrame, attribute: str, label_col: str, mitigation: str = "none"):
    started = time.perf_counter()
    if attribute not in df.columns:
        raise gr.Error(f"Protected attribute '{attribute}' not found in data.")
    if label_col not in df.columns:
        raise gr.Error(f"Label column '{label_col}' not found in data.")

    prep_note = ""
    if df[attribute].isna().any():
        n_blank = int(df[attribute].isna().sum())
        df = df[df[attribute].notna()]
        prep_note = f"\n\n_Dropped {n_blank:,} row(s) with a blank '{attribute}' before auditing._"

    if df[label_col].isna().any():
        n_blank = int(df[label_col].isna().sum())
        raise gr.Error(
            f"Label column '{label_col}' has {n_blank} empty/NaN value(s); every row needs a 0 or 1 label."
        )
    values = set(pd.unique(df[label_col].dropna()))
    if not values <= {0, 1, 0.0, 1.0}:
        raise gr.Error(
            f"Label column '{label_col}' must hold only 0 and 1; found {sorted(map(str, values))[:6]}."
        )
    counts = df[label_col].value_counts()
    if len(df) < 40 or counts.min() < 10 or len(counts) < 2:
        raise gr.Error(
            f"Need at least 40 rows with at least 10 of each label (0 and 1); "
            f"got {len(df)} rows, label counts {counts.to_dict()}."
        )
    n_groups = df[attribute].nunique()
    if n_groups < 2:
        raise gr.Error(f"Protected attribute '{attribute}' has only one group, so there is nothing to compare.")
    if n_groups > MAX_GROUPS:
        raise gr.Error(
            f"Protected attribute '{attribute}' has {n_groups:,} distinct values. "
            f"A fairness audit compares a handful of demographic groups; pick a categorical "
            f"column with at most {MAX_GROUPS} groups (an ID-like column is not a protected attribute)."
        )

    y_true = df[label_col].to_numpy(dtype=int)
    y_pred, X_num, train_idx, test_idx = _train_and_predict(df, label_col, attribute)
    sensitive = df[attribute].astype(str).to_numpy()

    y_test, pred_test, s_test = y_true[test_idx], y_pred[test_idx], sensitive[test_idx]
    metrics_df, intervals, findings = audit_predictions(y_test, pred_test, s_test, attribute)
    if int((~metrics_df["is_reference"]).sum()) < 1:
        raise gr.Error(
            "After the 20% held-out split, only one group had rows to score, so there is "
            "nothing to compare. A group is too small to survive the split — provide more "
            "rows per group, or choose a coarser protected attribute."
        )
    dropped = sorted(set(np.unique(sensitive)) - set(np.unique(s_test)))
    if dropped:
        prep_note += (
            "\n\n> ⚠️ Not audited (no rows in the 20% held-out split): "
            + ", ".join(f"`{g}`" for g in dropped)
            + ". Their fairness is unverified; provide more rows for them to include them."
        )

    table = _verdict_table(metrics_df, findings, intervals)
    chart = _bar_chart(metrics_df, attribute, findings)
    summary = _summary_markdown(findings, metrics_df, attribute)
    groups, codes = np.unique(s_test, return_inverse=True)
    model_intervals, _ = bootstrap(
        y_test, {"model": pred_test}, codes, len(groups), n_boot=1000, seed=42,
    )
    level, n_boot = intervals.attrs["level"], intervals.attrs["n_boot"]
    n_comparisons = len(metrics_df) - 1
    summary += (
        f"\n\nScored on {len(test_idx):,} held-out rows (20% split never used to fit the scorecard). "
        "The reference is the group with the most held-out rows. In earlier simulations, "
        "using the group with the highest approval rate flagged unbiased data too often. "
        "A ratio above 1.0 means the group is approved more often than the reference."
        f"\n\nIntervals are {level:.1%} bootstrap intervals ({n_boot:,} draws), "
        f"Bonferroni-corrected across {n_comparisons} non-reference "
        f"{'group' if n_comparisons == 1 else 'groups'} for about 95% coverage across groups. "
        "A FAIL requires the interval to clear the threshold. Equalized-odds breaches also "
        f"need at least {MIN_LABEL_COUNT} rows of each label. Selection-rate breaches must also clear an "
        "exact binomial bound on the group's selection rate. The Verdict calibration tab "
        "shows how often the rule flags a disparity correctly and how often it flags one by mistake."
        f"\n\n**Model min/max selection-rate ratio across all groups (95% interval)** "
        f"{_interval_cell(model_intervals['model']['dir'])}. This is the definition used in "
        "the Compare, Benchmark, mitigation and ACSIncome tables."
    )

    mitigation_md = ""
    if mitigation and mitigation != "none":
        mitigation_md = _mitigation_markdown(
            X_num, sensitive, y_true, y_pred, mitigation, train_idx, test_idx
        )
    summary += (
        f"\n\n_Computed in {time.perf_counter() - started:.1f} s on this Space's CPU "
        "(sample-dataset results are cached afterwards)._"
    )
    summary += prep_note
    return summary, table, chart, mitigation_md


def _sample_df() -> pd.DataFrame:
    return generate_dataset(n_samples=4000, random_state=42)


# Dataset registry for the sample tab. Adult is the real-world default; the
# synthetic loan set stays available (and is the offline fallback).
APP_DIR = Path(__file__).resolve().parent
SAMPLE_UPLOAD_CSV = str(APP_DIR / "data" / "sample_upload.csv")
ADULT_DATASET = "UCI Adult Income (real)"
SYNTHETIC_DATASET = "Synthetic loan data"
DATASET_CHOICES = [ADULT_DATASET, SYNTHETIC_DATASET]
DATASET_ATTRS = {
    ADULT_DATASET: ["sex", "race", INTERSECTION_COL],
    SYNTHETIC_DATASET: ["race", "gender", "age_group"],
}


def _load_sample(dataset: str) -> tuple[pd.DataFrame, str, str]:
    """Return (df, label_col, note) for the chosen sample dataset.

    Falls back to the synthetic generator (with a note) if the real dataset
    cannot be loaded — e.g. no bundled copy and no network on the Space.
    """
    if dataset == SYNTHETIC_DATASET:
        return _sample_df(), "loan_approved", ""
    try:
        return load_adult(), ADULT_LABEL_COL, ""
    except Exception as exc:  # noqa: BLE001 — any load failure → labelled fallback
        note = (
            f"\n\n> ⚠️ Could not load the UCI Adult dataset ({exc}); "
            "showing the synthetic loan data instead."
        )
        return _sample_df(), "loan_approved", note


def _prepare_sample(dataset: str, attribute: str) -> tuple[pd.DataFrame, str, str, str]:
    """Load the dataset, add the intersectional column if requested, and resolve
    the attribute to one that exists after any fallback."""
    df, label_col, note = _load_sample(dataset)
    if attribute == INTERSECTION_COL:
        if {"sex", "race"} <= set(df.columns):
            df = add_intersection(df)
        else:  # synthetic fallback has no sex × race
            attribute = "race"
    if attribute not in df.columns:
        attribute = "race"
    return df, label_col, attribute, note


_audit_cache = {}
_audit_lock = threading.Lock()


def audit_sample(dataset: str, attribute: str, mitigation: str = "none"):
    key = (dataset, attribute, mitigation)
    with _audit_lock:
        cached = _audit_cache.get(key)
    if cached is not None:
        return cached

    df, label_col, attribute, note = _prepare_sample(dataset, attribute)
    summary, table, chart, mitigation_md = run_audit(
        df, attribute, label_col, mitigation=mitigation
    )
    result = (summary + note, table, chart, mitigation_md)
    with _audit_lock:
        return _audit_cache.setdefault(key, result)


def benchmark_sample(dataset: str, attribute: str):
    """Run the full mitigation benchmark on the chosen sample + attribute."""
    df, label_col, attribute, load_note = _prepare_sample(dataset, attribute)
    try:
        y_true = df[label_col].to_numpy(dtype=int)
        y_pred, X_num, train_idx, test_idx = _train_and_predict(df, label_col, attribute)
        sensitive = df[attribute].astype(str).to_numpy()
        return _benchmark_markdown(X_num, sensitive, y_true, y_pred, train_idx, test_idx, load_note)
    except Exception as e:  # never leave the panel silently blank
        return f"**Benchmark failed:** {type(e).__name__}: {e}"


def _update_attrs(dataset: str):
    choices = DATASET_ATTRS[dataset]
    return gr.update(choices=choices, value=choices[0])


MAX_UPLOAD_ROWS = 100_000
MAX_UPLOAD_COLS = 200  # a scorecard needs a handful of columns; cap width to bound memory
# A protected attribute is a handful of demographic groups. One-hot encoding it in
# _train_and_predict builds a (rows × groups) matrix, so an ID-like column with
# thousands of distinct values would exhaust memory and crash the worker; cap it.
MAX_GROUPS = 50

# (label, value) pairs for the mitigation dropdowns.
MITIGATION_CHOICES = [(label, value) for value, label in MITIGATION_METHODS.items()]


def audit_upload(file, attribute: str, label_col: str, mitigation: str = "none"):
    if file is None:
        raise gr.Error("Upload a CSV first, or use the bundled sample dataset.")
    try:
        path = getattr(file, "name", file)
        # Read only the header first so a pathologically wide file is rejected
        # before pandas materializes every column in memory.
        ncols = pd.read_csv(path, nrows=0).shape[1]
        if ncols > MAX_UPLOAD_COLS:
            raise gr.Error(f"Upload at most {MAX_UPLOAD_COLS} columns; this file has {ncols}.")
        df = pd.read_csv(path, nrows=MAX_UPLOAD_ROWS + 1)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise gr.Error("Could not read this file as a CSV with a header row and data rows.") from exc
    if len(df) > MAX_UPLOAD_ROWS:
        raise gr.Error(f"Upload at most {MAX_UPLOAD_ROWS:,} rows; this file has more.")
    attribute = (attribute or "").strip()
    label_col = (label_col or "").strip()
    if not attribute or not label_col:
        raise gr.Error(
            "Specify both the protected-attribute column and the label column."
        )
    try:
        return run_audit(df, attribute, label_col, mitigation=mitigation)
    except gr.Error:
        raise
    except ValueError as exc:
        cause = str(exc).rstrip(".")
        raise gr.Error(
            f"Could not audit this data: {cause}. "
            "Check that the label is binary and the features are numeric."
        ) from exc


_comparison_cache = {}
_comparison_lock = threading.Lock()


def compare_fairlearn(attribute):
    if attribute not in ("sex", "race"):
        raise gr.Error("Choose sex or race for the comparison.")
    with _comparison_lock:
        if attribute not in _comparison_cache:
            result = run_comparison(load_adult(), attribute)
            _comparison_cache[attribute] = (comparison_markdown(result), result)
        return _comparison_cache[attribute]


INTRO = """
# ⚖️ ML Fairness Audit

Fits a logistic scorecard and audits it with metrics code adapted from the
`ml-fairness-audit` project. The changes to the adapted code are listed in `audit/__init__.py`.

The scorecard is audited across a protected attribute using these metrics and
thresholds.

| Metric | Meaning | Pass rule |
|---|---|---|
| **Disparate Impact Ratio** | group approval ÷ largest group's approval | ≥ 0.80 (four-fifths rule of thumb from the EEOC Uniform Guidelines. This is a screening signal and does not establish a legal finding.) |
| **Demographic Parity Diff** | gap in approval rate vs the largest group | ≤ 0.10 |
| **Equalized Odds Diff** | gap in true or false positive rates vs the largest group | ≤ 0.10 |

The Compare, Benchmark, mitigation and ACSIncome tables divide the lowest group
selection rate by the highest across all groups. The per-group ratio instead
uses the largest group as its reference.

The demo opens on the real **UCI Adult Income** dataset (48,842 US census
records). The main audit scores only the held-out 20% split and shows
bootstrap confidence intervals corrected across groups.

Pick a **Mitigation** method to see the fairness gap **before → after** with the
accuracy trade-off. **Benchmark all mitigations** compares the baseline,
attribute-blind scorecard and dropdown methods on all held-out rows with 95%
confidence intervals. Reweighing is implemented in this Space. The other two
dropdown methods use Fairlearn.
The **Compare with Fairlearn** tab compares mitigations on held-out UCI Adult rows.
"""


with gr.Blocks(
    title="ML Fairness Audit",
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
) as demo:
    gr.Markdown(INTRO)

    with gr.Tab("Sample dataset"):
        gr.Markdown(
            "Audit a real, recognizable bias case: the **UCI Adult Income** "
            "dataset (48,842 US census records; predict income > $50K). Protected "
            "attributes are **sex** and **race**, with an intersectional "
            "**sex × race** option. Switch to the synthetic loan data to compare. "
            "The audit and benchmark score all held-out rows."
        )
        with gr.Row():
            sample_dataset = gr.Dropdown(
                choices=DATASET_CHOICES,
                value=ADULT_DATASET,
                label="Dataset",
                scale=2,
            )
            sample_attr = gr.Dropdown(
                choices=DATASET_ATTRS[ADULT_DATASET],
                value="sex",
                label="Protected attribute",
                scale=2,
            )
            sample_mit = gr.Dropdown(
                choices=MITIGATION_CHOICES,
                value="none",
                label="Mitigation (show before → after)",
                scale=2,
            )
        with gr.Row():
            sample_btn = gr.Button("Run audit", variant="primary")
            bench_btn = gr.Button("Benchmark all mitigations (held-out rows, 95% CIs)")
        sample_dataset.change(_update_attrs, inputs=[sample_dataset], outputs=[sample_attr])

        out_summary = gr.Markdown()
        out_table = gr.Dataframe(label="Per-group fairness metrics & verdict", wrap=True)
        out_chart = gr.Plot(label="Approval rate by group")
        out_mitigation = gr.Markdown()
        out_benchmark = gr.Markdown()
        sample_btn.click(
            audit_sample,
            inputs=[sample_dataset, sample_attr, sample_mit],
            outputs=[out_summary, out_table, out_chart, out_mitigation],
            api_name="audit_sample",
        )
        bench_btn.click(
            benchmark_sample,
            inputs=[sample_dataset, sample_attr],
            outputs=[out_benchmark],
            api_name="benchmark_sample",
        )

    with gr.Tab("Upload CSV"):
        gr.Markdown(
            "Upload a CSV with a binary label column (0/1), at least one numeric "
            "feature column, and a categorical protected-attribute column. "
            "The bundled sample CSV has the same 4,000 synthetic loan applications (seed 42) "
            "as the Sample tab, with bias planted on race."
        )
        up_file = gr.File(label="CSV file", file_types=[".csv"])
        with gr.Row():
            up_attr = gr.Textbox(label="Protected-attribute column", value="race")
            up_label = gr.Textbox(label="Label column (0/1)", value="loan_approved")
        up_mit = gr.Dropdown(
            choices=MITIGATION_CHOICES,
            value="none",
            label="Mitigation (show before → after)",
        )
        up_btn = gr.Button("Run audit", variant="primary")
        if Path(SAMPLE_UPLOAD_CSV).is_file():
            gr.DownloadButton("Download sample CSV", value=SAMPLE_UPLOAD_CSV)
            gr.Examples(
                examples=[[SAMPLE_UPLOAD_CSV, "race", "loan_approved", "none"]],
                inputs=[up_file, up_attr, up_label, up_mit],
            )

        up_summary = gr.Markdown()
        up_table = gr.Dataframe(label="Per-group fairness metrics & verdict", wrap=True)
        up_chart = gr.Plot(label="Approval rate by group")
        up_mitigation = gr.Markdown()
        up_btn.click(
            audit_upload,
            inputs=[up_file, up_attr, up_label, up_mit],
            outputs=[up_summary, up_table, up_chart, up_mitigation],
            api_name="audit_upload",
        )

    with gr.Tab("Compare with Fairlearn"):
        gr.Markdown(
            "The two Space dropdown rows use Fairlearn's own classes. Reweighing is "
            "the mitigation implemented in this Space. All methods are scored on "
            "the same held-out UCI Adult rows."
        )
        compare_attr = gr.Dropdown(choices=["sex", "race"], value="sex", label="Protected attribute")
        compare_btn = gr.Button("Run comparison")
        compare_md = gr.Markdown()
        compare_json = gr.JSON(label="Raw results")
        compare_btn.click(
            compare_fairlearn,
            inputs=[compare_attr],
            outputs=[compare_md, compare_json],
            api_name="compare_fairlearn",
        )
        spread_path = APP_DIR / "results" / "comparison_seeds.md"
        if spread_path.is_file():
            gr.Markdown(
                "### Spread over 5 train/test splits (precomputed by scripts/reproduce.py)\n\n"
                + spread_path.read_text(encoding="utf-8")
            )

    with gr.Tab("Verdict calibration"):
        gr.Markdown(
            "These simulations measure how often the audit flags groups when the data "
            "is within the thresholds and how often it detects a planted disparity. "
            "The table compares the current verdict rule with earlier versions."
        )
        calibration_path = APP_DIR / "results" / "calibration.md"
        if calibration_path.is_file():
            gr.Markdown(calibration_path.read_text(encoding="utf-8"))

    with gr.Tab("Fresh data: ACSIncome"):
        acs_dir = APP_DIR / "results"
        acs_result = load_acs_result(acs_dir / "acs_income.json")
        if acs_result is None:
            gr.Markdown("ACSIncome results are not available in this copy.")
        else:
            gr.Markdown("Compare accuracy and fairness on ACSIncome records from held-out states.")
            gr.Plot(value=tradeoff_figure(acs_result))
            acs_markdown = acs_dir / "acs_income.md"
            if acs_markdown.is_file():
                gr.Markdown(acs_markdown.read_text(encoding="utf-8"))
            else:
                gr.Markdown(report_markdown(acs_result, load_acs_result(acs_dir / "acs_cruz_hardt.json")))

            round3 = load_acs_result(acs_dir / "acs_income_r3.json")
            if round3 is not None:
                gr.Markdown(round3_markdown(round3, acs_result))

    # Open directly on the default bias case (UCI Adult, sex) instead of a blank page.
    demo.load(
        audit_sample,
        inputs=[sample_dataset, sample_attr, sample_mit],
        outputs=[out_summary, out_table, out_chart, out_mitigation],
        api_name=False,
    )

    gr.Markdown(
        "Source: the Files tab of this Space · "
        "Contact: github.com/shaikn6/ml-fairness-audit-demo · Metrics computed live, no fabricated values."
    )


if __name__ == "__main__":
    threading.Thread(target=audit_sample, args=(ADULT_DATASET, "sex", "none"), daemon=True).start()
    demo.launch()
