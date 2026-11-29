"""Uploads that cannot be audited must say why, in terms of the user's file."""
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import pytest

import app
from audit.mitigation import reweighing_weights


def _frame(n=60, label=None, groups=("A", "B")):
    return pd.DataFrame({
        "race": [groups[i % len(groups)] for i in range(n)],
        "income": range(n),
        "loan_approved": label if label is not None else [i % 2 for i in range(n)],
    })


def test_non_binary_labels_are_named():
    with pytest.raises(gr.Error, match="only 0 and 1"):
        app.run_audit(_frame(label=[i % 3 for i in range(60)]), "race", "loan_approved")


def test_too_few_rows_or_a_rare_label_is_explained():
    with pytest.raises(gr.Error, match="at least 40 rows"):
        app.run_audit(_frame(n=8), "race", "loan_approved")
    with pytest.raises(gr.Error, match="at least 10 of each label"):
        app.run_audit(_frame(label=[1] * 55 + [0] * 5), "race", "loan_approved")


def test_single_group_attribute_is_explained():
    with pytest.raises(gr.Error, match="only one group"):
        app.run_audit(_frame(groups=("A",)), "race", "loan_approved")


def test_valid_file_still_audits():
    summary, table, _, mitigation = app.run_audit(_frame(), "race", "loan_approved")
    assert "Audit verdict" in summary and len(table) == 2
    assert table["N"].sum() == 12
    assert "Scored on 12 held-out rows" in summary
    assert mitigation == ""  # no mitigation requested → measurement-only


def test_mitigation_reduces_the_gap_on_the_biased_sample():
    """On the planted race bias, mitigation narrows the between-group DPD."""
    df = app._sample_df()
    y_pred, features, train_idx, test_idx = app._train_and_predict(df, "loan_approved", "race")
    sensitive = df["race"].to_numpy()
    y_true = df["loan_approved"].to_numpy(dtype=int)
    for method in ("correlation_remover", "threshold_optimizer", "reweighing"):
        values = app._mitigation_values(
            features, sensitive, y_true, y_pred, method, train_idx, test_idx
        )
        assert values["n_test"] == 800
        assert values["after"]["dpd"][0] < values["before"]["dpd"][0]


def test_threshold_optimizer_explains_unseen_test_group():
    df = _frame(n=61, label=[(i // 2) % 2 for i in range(61)])
    df.loc[60, "race"] = "C"
    X_num = df[["income"]].to_numpy()
    sensitive = df["race"].to_numpy()
    y_true = df["loan_approved"].to_numpy()
    y_pred_base = y_true.copy()
    train_idx, test_idx = np.arange(48), np.arange(48, 61)

    message = app._mitigation_markdown(
        X_num, sensitive, y_true, y_pred_base, "threshold_optimizer", train_idx, test_idx
    )
    assert message.startswith("**Mitigation not applied:**")
    assert "'C'" in message


def test_bundled_sample_upload_audits():
    path = app.SAMPLE_UPLOAD_CSV
    summary, table, _, _ = app.audit_upload(path, "race", "loan_approved", "none")
    assert "FAIL" in summary.splitlines()[0]
    df = pd.read_csv(path)
    assert len(df) == 4000
    _, test = app._split_indices(df["loan_approved"], df["race"])
    assert len(table) == df.iloc[test]["race"].nunique()
    assert table["N"].sum() == len(test)


def test_upload_without_numeric_features_explains_cause_once(tmp_path):
    file = tmp_path / "strings.csv"
    df = _frame().drop(columns="income").assign(colour=["red", "blue"] * 30)
    df.to_csv(file, index=False)
    with pytest.raises(gr.Error) as excinfo:
        app.audit_upload(str(file), "race", "loan_approved")
    message = str(excinfo.value)
    assert message.count("No numeric feature columns available to train a model") == 1
    assert ".." not in message


def test_reweighing_makes_group_and_label_independent():
    groups = np.array(["A", "A", "A", "A", "B", "B", "B"])
    labels = np.array([0, 0, 0, 1, 0, 1, 1])
    weights = reweighing_weights(groups, labels)
    weights /= weights.sum()
    for group in np.unique(groups):
        for label in np.unique(labels):
            in_group, has_label = groups == group, labels == label
            joint = weights[in_group & has_label].sum()
            marginal_product = weights[in_group].sum() * weights[has_label].sum()
            np.testing.assert_allclose(joint, marginal_product, atol=1e-12, rtol=0)


def test_public_endpoints_and_separate_audit_outputs():
    endpoints = {dep["api_name"]: dep for dep in app.demo.config["dependencies"]
                 if isinstance(dep.get("api_name"), str)}
    assert {"audit_sample", "benchmark_sample", "audit_upload", "compare_fairlearn"} <= endpoints.keys()
    assert not any(name.startswith("audit_sample_") for name in endpoints)
    sample = endpoints["audit_sample"]["outputs"]
    upload = endpoints["audit_upload"]["outputs"]
    assert len(sample) == len(upload) == 4
    assert set(sample).isdisjoint(upload)


def test_adapted_code_and_verdict_names():
    assert "README lists every change" not in app.INTRO
    root = Path(app.__file__).resolve().parent
    for path in [root / "app.py", root / "README.md", *(root / "audit").glob("*.py")]:
        assert "ECOA_VIOLATION" not in path.read_text(encoding="utf-8"), path


def test_adult_sex_and_intersectional_verdicts():
    summary, _, _, _ = app.audit_sample(app.ADULT_DATASET, "sex", "none")
    assert "FAIL" in summary.splitlines()[0]
    _, table, _, _ = app.audit_sample(app.ADULT_DATASET, "sex × race", "none")
    assert table.loc[table["Group"] == "Female / Black", "Verdict"].item() == "FAIL"


def test_adult_mitigation_reports_before_after_and_paired_intervals():
    _, _, _, markdown = app.audit_sample(app.ADULT_DATASET, "sex", "reweighing")
    line = next(line for line in markdown.splitlines()
                if line.startswith("| Min/max selection-rate ratio across groups |"))
    before, after, difference = line.split("|")[2:5]
    assert all("[" in value for value in (before, after, difference))
