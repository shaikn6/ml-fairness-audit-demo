"""Check this pipeline against Cruz & Hardt (ICLR 2024) on their ACSIncome setup.

    python scripts/acs_cruz_hardt.py --data DIR

Their setup: ACS PUMS 2018 1-Year, all 50 states + PR, the four largest RAC1P
groups, a 60/20/20 train/test/validation split stratified by state (seed 42),
post-processing fitted on validation and scored on test. The paper reports no
ACSIncome table, so the comparable numbers are: the data size ("1.6M rows"),
the constant-predictor accuracy their committed preprocessing notebook prints
(62.41% train / 62.45% test, for its 2-group 70/30 setting) and the in-text
equalized-odds violation of their best unconstrained model (0.38 with four
groups, 0.16 with two). Their best model is a tuned LightGBM; this script fits
an untuned HistGradientBoosting model, so the violation is not like-for-like.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.acs_eval import FEATURES, GROUPS, summarise  # noqa: E402

PAPER = {"rows": "1.6M", "constant_acc_train": 0.6241, "constant_acc_test": 0.6245,
         "m_star_eo_violation_4_groups": 0.38, "m_star_eo_violation_2_groups": 0.16}


def split(df, test_size, val_size, seed=42):
    from sklearn.model_selection import train_test_split

    train, rest = train_test_split(df, test_size=test_size + (val_size or 0), stratify=df["ST"],
                                   random_state=seed, shuffle=True)
    if not val_size:
        return train, rest, None
    test, val = train_test_split(rest, test_size=val_size / (test_size + val_size), stratify=rest["ST"],
                                 random_state=seed, shuffle=True)
    return train, test, val


def main():
    from error_parity import RelaxedThresholdOptimizer
    from sklearn.ensemble import HistGradientBoostingClassifier

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=str(ROOT / "results"))
    args = parser.parse_args()
    data_dir = Path(args.data)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    df = pd.read_csv(data_dir / "acs_income_2018.csv.gz", dtype={"SERIALNO": str})
    out = {"paper": PAPER, "rows_four_groups": len(df),
           "rows_all_groups": len(df) + manifest["rows_other_race_dropped"]}

    two = df[df["group"].isin(["White", "Black"])]
    tr, te, _ = split(two, 0.3, None)
    out["constant_acc_two_groups_70_30"] = {"train": float(1 - tr["label"].mean()), "test": float(1 - te["label"].mean())}

    train, test, val = split(df, 0.2, 0.2)
    codes = {name: i for i, name in enumerate(GROUPS)}
    X = {k: p[FEATURES].to_numpy(dtype=float) for k, p in (("train", train), ("test", test), ("val", val))}
    y = {k: p["label"].to_numpy(dtype=int) for k, p in (("train", train), ("test", test), ("val", val))}
    g = {k: p["group"].map(codes).to_numpy(dtype=int) for k, p in (("train", train), ("test", test), ("val", val))}
    out["split_rows"] = {k: len(v) for k, v in y.items()}
    model = HistGradientBoostingClassifier(random_state=0).fit(X["train"], y["train"])
    s = {k: model.predict_proba(X[k])[:, 1] for k in X}
    pred = (s["test"] >= 0.5).astype(int)
    out["unconstrained_hgb_test"] = summarise(y["test"], pred, g["test"])
    white_black = np.isin(g["test"], [codes["White"], codes["Black"]])
    out["unconstrained_hgb_test_two_groups"] = summarise(y["test"][white_black], pred[white_black], g["test"][white_black])
    out["postprocessed_hgb_test"] = {}
    for tol in (0.0, 0.05):
        opt = RelaxedThresholdOptimizer(predictor=lambda a: a[:, 0], constraint="equalized_odds", tolerance=tol, seed=42)
        opt.fit(s["val"].reshape(-1, 1), y["val"], group=g["val"])
        p = np.asarray(opt.predict(s["test"].reshape(-1, 1), group=g["test"]), dtype=int)
        out["postprocessed_hgb_test"][str(tol)] = summarise(y["test"], p, g["test"])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / "acs_cruz_hardt.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("CH", json.dumps(out))


if __name__ == "__main__":
    main()
