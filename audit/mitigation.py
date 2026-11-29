"""Fit two Fairlearn mitigations and local reweighing on training rows.

All three methods return predictions for scoring on held-out rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MITIGATION_METHODS = {
    "none": "None — measure only",
    "correlation_remover": "Fairlearn CorrelationRemover (pre-processing)",
    "threshold_optimizer": "Fairlearn ThresholdOptimizer, demographic parity (post-processing)",
    "reweighing": "Reweighing, Kamiran-Calders (implemented here; pre-processing)",
}


def reweighing_weights(sensitive, y) -> np.ndarray:
    """Return P(group) * P(label) / P(group, label) for each observed pair.

    Kamiran & Calders (2012), "Data preprocessing techniques for classification
    without discrimination".
    """
    rows = pd.DataFrame({"group": np.asarray(sensitive), "label": np.asarray(y)})
    groups = rows.groupby("group", dropna=False)["label"].transform("size")
    labels = rows.groupby("label", dropna=False)["group"].transform("size")
    joint = rows.groupby(["group", "label"], dropna=False)["label"].transform("size")
    return (groups.astype(float) * labels / (len(rows) * joint)).to_numpy(copy=True)


def mitigate_predictions(
    X_train: np.ndarray,
    s_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    s_test: np.ndarray,
    *,
    method: str,
    random_state: int = 42,
) -> np.ndarray:
    """Fit on training rows and return binary predictions for test rows."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    if method == "correlation_remover":
        from fairlearn.preprocessing import CorrelationRemover

        one_train = pd.get_dummies(pd.Series(s_train), dtype=float)
        one_test = pd.get_dummies(pd.Series(s_test), dtype=float).reindex(
            columns=one_train.columns, fill_value=0
        )
        scaler = StandardScaler()
        train = np.column_stack([scaler.fit_transform(X_train), one_train])
        test = np.column_stack([scaler.transform(X_test), one_test])
        # The remover drops the one-hot columns before the scorecard sees them.
        remover = CorrelationRemover(
            sensitive_feature_ids=list(range(X_train.shape[1], train.shape[1]))
        )
        model.fit(remover.fit_transform(train), y_train)
        return model.predict(remover.transform(test)).astype(int)

    if method == "threshold_optimizer":
        from fairlearn.postprocessing import ThresholdOptimizer

        unseen = np.setdiff1d(s_test, s_train)
        if len(unseen):
            raise ValueError(f"ThresholdOptimizer has no threshold for unseen groups: {unseen.tolist()}.")

        optimizer = ThresholdOptimizer(
            estimator=model,
            constraints="demographic_parity",
            objective="accuracy_score",
            predict_method="predict_proba",
            prefit=False,
        )
        optimizer.fit(X_train, y_train, sensitive_features=s_train)
        preds = optimizer.predict(
            X_test, sensitive_features=s_test, random_state=random_state
        )
        return np.asarray(preds, dtype=int)

    if method == "reweighing":
        model.fit(X_train, y_train, logisticregression__sample_weight=reweighing_weights(s_train, y_train))
        return model.predict(X_test).astype(int)

    raise ValueError(
        f"Unknown mitigation method {method!r}; expected one of "
        f"{sorted(k for k in MITIGATION_METHODS if k != 'none')}."
    )
