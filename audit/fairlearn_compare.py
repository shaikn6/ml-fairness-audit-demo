"""Held-out Adult comparison with shared between-group metrics."""

from __future__ import annotations

import inspect
import time

import numpy as np
import pandas as pd

from audit.fast_bootstrap import (
    between_group_metrics, draw_counts, group_stats, joint_cells, percentile_interval,
)
from audit.mitigation import reweighing_weights
from audit.real_data import (
    ADULT_CATEGORICAL_FEATURES, ADULT_FEATURE_COLUMNS, holdout_split, scorecard_feature_columns,
)

METRICS = ("accuracy", "dir", "dpd", "eod")


def group_rates(y_true, y_pred, g_codes, n_groups):
    y_true, y_pred, g_codes = map(np.asarray, (y_true, y_pred, g_codes))
    counts = np.bincount(g_codes, minlength=n_groups)
    positives = np.bincount(g_codes, weights=y_true, minlength=n_groups)
    selected = np.bincount(g_codes, weights=y_pred, minlength=n_groups)
    tp = np.bincount(g_codes, weights=y_true * y_pred, minlength=n_groups)
    fp = np.bincount(g_codes, weights=(1 - y_true) * y_pred, minlength=n_groups)

    def divide(num, den):
        return np.divide(num, den, out=np.full(n_groups, np.nan), where=den > 0)

    return divide(selected, counts), divide(tp, positives), divide(fp, counts - positives)


def _range(values):
    values = values[np.isfinite(values)]
    return float(np.max(values) - np.min(values)) if len(values) else np.nan


def fairness_metrics(y_true, y_pred, g_codes, n_groups):
    selection, tpr, fpr = group_rates(y_true, y_pred, g_codes, n_groups)
    selection = selection[np.isfinite(selection)]
    maximum = np.max(selection) if len(selection) else 0
    odds = np.array([_range(tpr), _range(fpr)])
    odds = odds[np.isfinite(odds)]
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == y_pred)),
        "dir": float(np.min(selection) / maximum) if maximum > 0 else np.nan,
        "dpd": _range(selection),
        "eod": float(np.max(odds)) if len(odds) else np.nan,
    }


def bootstrap(y_true, preds, g_codes, n_groups, n_boot=1000, seed=42, paired=None):
    """Return method intervals and paired differences using shared row draws."""
    cells, n_cells, decode = joint_cells(y_true, preds, g_codes, n_groups)
    counts, observed = draw_counts(cells, n_cells, n_boot, seed)
    points, samples = {}, {}
    for key in preds:
        point = between_group_metrics(group_stats(observed, decode, key))
        points[key] = {metric: values[0] for metric, values in point.items()}
        samples[key] = between_group_metrics(group_stats(counts, decode, key))

    def interval(point, draws):
        lo, hi = percentile_interval(draws)
        return float(point), float(lo), float(hi)

    methods = {key: {m: interval(points[key][m], samples[key][m]) for m in METRICS}
               for key in preds}
    differences = {(a, b): {m: interval(points[a][m] - points[b][m],
                                        samples[a][m] - samples[b][m])
                             for m in METRICS} for a, b in (paired or [])}
    return methods, differences


def run_comparison(df, attribute, label_col="income_over_50k",
                   feature_cols=ADULT_FEATURE_COLUMNS, n_boot=1000, seed=42, *,
                   split_seed=42, features="numeric5", base="lr"):
    from fairlearn.postprocessing import ThresholdOptimizer
    from fairlearn.preprocessing import CorrelationRemover
    from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if features not in ("numeric5", "full"):
        raise ValueError(f"Unknown feature set {features!r}; choose 'numeric5' or 'full'")
    if base not in ("lr", "hgb"):
        raise ValueError(f"Unknown base estimator {base!r}; choose 'lr' or 'hgb'")
    if features == "full":
        feature_cols = ADULT_FEATURE_COLUMNS
        missing = sorted(set([*feature_cols, *ADULT_CATEGORICAL_FEATURES]) - set(df))
        if missing:
            raise ValueError("Full Adult features require columns: " + ", ".join(missing))

    def make_estimator():
        if base == "hgb":
            return HistGradientBoostingClassifier(random_state=0)
        return LogisticRegression(max_iter=2000)

    started = time.perf_counter()
    train_idx, test_idx = holdout_split(df[label_col], df[attribute], random_state=split_seed)
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[list(feature_cols)])
    x_test = scaler.transform(test[list(feature_cols)])
    if features == "full":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        tr_cat, te_cat = (
            part[ADULT_CATEGORICAL_FEATURES].astype("string").fillna("missing")
            for part in (train, test)
        )
        x_train = np.column_stack([x_train, encoder.fit_transform(tr_cat)])
        x_test = np.column_stack([x_test, encoder.transform(te_cat)])
    y_train, y_test = (part[label_col].to_numpy(dtype=int) for part in (train, test))
    s_train, s_test = (part[attribute].astype(str).to_numpy() for part in (train, test))
    one_train = pd.get_dummies(pd.Series(s_train), prefix="s", dtype=float)
    one_test = pd.get_dummies(pd.Series(s_test), prefix="s", dtype=float).reindex(
        columns=one_train.columns, fill_value=0)
    full_train = np.column_stack([x_train, one_train])
    full_test = np.column_stack([x_test, one_test])
    base_label = base.upper()
    labels = {
        "space_baseline": "Scorecard (attribute as input, unmitigated)",
        "unaware": f"Unmitigated {base_label} (attribute not an input)",
        "space_rw": f"Reweighing, Kamiran-Calders (implemented here) + {base_label}",
        "space_cr": f"Fairlearn CorrelationRemover + {base_label} (Space dropdown)",
        "space_to_dp": "Fairlearn ThresholdOptimizer DP (Space dropdown)",
        "eg_dp": "Fairlearn ExponentiatedGradient (DemographicParity)",
        "eg_eo": "Fairlearn ExponentiatedGradient (EqualizedOdds)",
        "to_eo": "Fairlearn ThresholdOptimizer (EqualizedOdds)",
    }
    predictions, timings = {}, {}
    for key in labels:
        tick = time.perf_counter()
        estimator = make_estimator()
        if key == "space_baseline" and features == "numeric5":
            cols = scorecard_feature_columns(df, label_col, attribute)
            tr = np.column_stack([train[cols].to_numpy(dtype=float), one_train])
            te = np.column_stack([test[cols].to_numpy(dtype=float), one_test])
            scorecard = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            scorecard.fit(tr, y_train)
            timings[key] = time.perf_counter() - tick
            pred = scorecard.predict(te)
        elif key in ("space_baseline", "unaware", "space_rw", "space_cr"):
            tr, te = (full_train, full_test) if key == "space_baseline" else (x_train, x_test)
            if key == "space_cr":
                remover = CorrelationRemover(
                    sensitive_feature_ids=list(range(x_train.shape[1], full_train.shape[1])))
                tr = remover.fit_transform(full_train)
                te = remover.transform(full_test)
            weights = reweighing_weights(s_train, y_train) if key == "space_rw" else None
            estimator.fit(tr, y_train, sample_weight=weights)
            timings[key] = time.perf_counter() - tick
            pred = estimator.predict(te)
        else:
            if key.startswith("eg_"):
                constraint = DemographicParity() if key == "eg_dp" else EqualizedOdds()
                model = ExponentiatedGradient(estimator, constraint)
            else:
                model = ThresholdOptimizer(
                    estimator=estimator,
                    constraints="demographic_parity" if key == "space_to_dp" else "equalized_odds",
                    objective="accuracy_score", predict_method="predict_proba", prefit=False)
            model.fit(x_train, y_train, sensitive_features=s_train)
            timings[key] = time.perf_counter() - tick
            kwargs = {} if key.startswith("eg_") else {"sensitive_features": s_test}
            if "random_state" in inspect.signature(model.predict).parameters:
                kwargs["random_state"] = seed
            pred = model.predict(x_test, **kwargs)
        predictions[key] = np.asarray(pred, dtype=int)
    names, codes = np.unique(s_test, return_inverse=True)
    pairs = [(a, "space_rw") for a in ("unaware", "space_cr", "space_to_dp", "eg_dp", "eg_eo", "to_eo")]
    methods, differences = bootstrap(y_test, predictions, codes, len(names), n_boot, seed, pairs)

    def packed(values):
        return {name: float(v) if np.isfinite(v) else None
                for name, v in zip(("point", "lo", "hi"), values)}

    return {
        "attribute": attribute, "features": features, "base": base, "n_train": len(train), "n_test": len(test),
        "groups": [{"name": str(name), "n": int(np.sum(codes == i)),
                    "positives": int(np.sum(y_test[codes == i]))} for i, name in enumerate(names)],
        "metric_definitions": {
            "accuracy": "Fraction of correct predictions",
            "dir": "Minimum / maximum group selection rate",
            "dpd": "Maximum - minimum group selection rate",
            "eod": "Maximum of between-group TPR and FPR ranges over defined rates",
        },
        "rows": [{"key": key, "label": label,
                  "uses_attribute_at_predict": key in ("space_baseline", "space_to_dp", "to_eo"),
                  **{m: packed(methods[key][m]) for m in METRICS},
                  "fit_seconds": float(timings[key])} for key, label in labels.items()],
        "paired": [{"a": a, "b": b, **{m: packed(values[m]) for m in METRICS}}
                   for (a, b), values in differences.items()],
        "n_boot": int(n_boot), "seed": int(seed),
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def comparison_markdown(result):
    def cell(values, mark=False):
        if any(values[k] is None for k in ("point", "lo", "hi")):
            return "n/a"
        text = f"{values['point']:.3f} [{values['lo']:.3f}, {values['hi']:.3f}]"
        if mark and (values["lo"] > 0 or values["hi"] < 0):
            text += r" **\***"
        return text

    feature_name = {"numeric5": "5 numeric features", "full": "full features"}[result.get("features", "numeric5")]
    base_name = {"lr": "logistic regression", "hgb": "histogram gradient boosting"}[result.get("base", "lr")]
    lines = [f"### {result['attribute']} — {feature_name}, {base_name} — train: {result['n_train']:,}; "
             f"test: {result['n_test']:,}; bootstrap resamples: {result['n_boot']:,}", "",
             "| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |",
             "|---|---|---|---|---|---|"]
    for row in result["rows"]:
        lines.append("| " + " | ".join([row["label"], *[cell(row[m]) for m in METRICS],
                                           "Yes" if row["uses_attribute_at_predict"] else "No"]) + " |")
    lines += ["", r"Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)", "",
              "| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |",
              "|---|---|---|---|---|"]
    labels = {row["key"]: row["label"] for row in result["rows"]}
    for pair in result["paired"]:
        lines.append("| " + " | ".join([f"{labels[pair['a']]} minus {labels[pair['b']]}",
                                           *[cell(pair[m], True) for m in METRICS]]) + " |")
    lines += ["", "Metrics: " + "; ".join(result["metric_definitions"].values()) + ".",
              "CIs: percentile bootstrap over test rows, single split and seed.",
              "The Adult rows were already used in earlier versions of this demo, "
              "so these are reused-data results, not a fresh held-out test."]
    return "\n".join(lines)
