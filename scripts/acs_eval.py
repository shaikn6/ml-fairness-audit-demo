"""Accuracy-vs-disparity trade-off curves on ACSIncome, test states held out.

    python scripts/acs_eval.py --data DIR --mode dev    # debug: fits, scores dev rows only
    python scripts/acs_eval.py --data DIR --mode test   # final: also scores the held-out states
    python scripts/acs_eval.py --data DIR --mode r3 --r3-data DIR3   # round 3, see below

DIR holds the files written by scripts/acs_build.py. Their sha256 must match
frozen/acs_income_heldout_states.sha256.txt or the run stops. Every grid and
the dev-only operating-point rule are fixed in that file before any model is
fitted. Test rows are loaded only in --mode test.

--mode r3 never loads the 2018 test ids (they are used up). It refits every
method on the same train rows, checks that the dev numbers reproduce
results/acs_income.json, adds an ExponentiatedGradient sweep over the
constraint's difference_bound (the eps sweep barely moved the dev gap), and
scores every point on two sets frozen in frozen/acs_round3.sha256.txt: the
rows of the 40 non-test states used for neither train nor dev ("unused"), and
ACS PUMS 2019 rows from the 10 held-out states ("fresh2019"). With
--dev-only it scores train and dev only and fits only the new sweep.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FROZEN = ROOT / "frozen" / "acs_income_heldout_states.sha256.txt"
FROZEN_R3 = ROOT / "frozen" / "acs_round3.sha256.txt"
NUMERIC = ["AGEP", "SCHL", "WKHP"]
CATEGORICAL = ["COW", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"]
FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]
GROUPS = ["White", "Black", "Asian", "Other"]
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
CR_ALPHAS = [0.25, 0.5, 0.75, 1.0]
EG_EPS = [0.01, 0.02, 0.05, 0.1]
# Round 3: the constraint bound itself (fairlearn's difference_bound, default 0.01)
# is swept with eps held at 0.01; dev rows only choose the operating point.
EG_BOUNDS = [0.01, 0.02, 0.05, 0.1]
EG_BOUND_EPS = 0.01
PP_TOL = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
TARGET = 0.05
N_BOOT, SEED = 1000, 42
METRICS = ("accuracy", "dir", "dpd", "eod")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_frozen(data_dir: Path, frozen: Path = FROZEN, skip=()) -> None:
    expected = {}
    for line in frozen.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            expected[parts[1]] = parts[0]
    assert expected, "no sha256 lines in the frozen file"
    expected = {name: digest for name, digest in expected.items() if name not in skip}
    for name, digest in expected.items():
        path = ROOT / name if "/" in name else data_dir / name
        actual = sha256(path)
        if actual != digest:
            raise SystemExit(f"FROZEN_MISMATCH {name}: {actual} != {digest}")
    print("FROZEN_OK", sorted(expected))


# ── metrics from (group, label, prediction) cell counts ──────────────────────
def cells(y, pred, g):
    return np.bincount((g * 2 + y) * 2 + pred, minlength=len(GROUPS) * 4)


def metrics_from_counts(counts):
    c = np.asarray(counts, dtype=float).reshape(counts.shape[:-1] + (len(GROUPS), 2, 2))
    n = c.sum(axis=(-2, -1))
    pos = c[..., 1, :].sum(axis=-1)
    sel = c[..., :, 1].sum(axis=-1)
    tp, fp = c[..., 1, 1], c[..., 0, 1]
    correct = (c[..., 0, 0] + c[..., 1, 1]).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n > 0, sel / n, np.nan)
        tpr = np.where(pos > 0, tp / pos, np.nan)
        fpr = np.where(n - pos > 0, fp / (n - pos), np.nan)
        hi, lo = np.nanmax(rate, axis=-1), np.nanmin(rate, axis=-1)
        eod = np.fmax(np.nanmax(tpr, -1) - np.nanmin(tpr, -1), np.nanmax(fpr, -1) - np.nanmin(fpr, -1))
        return {"accuracy": correct / n.sum(axis=-1), "dir": np.where(hi > 0, lo / hi, np.nan),
                "dpd": hi - lo, "eod": eod}


def summarise(y, pred, g, seed=SEED):
    counts = cells(y, pred, g)
    point = metrics_from_counts(counts)
    draws = metrics_from_counts(np.random.default_rng(seed).multinomial(counts.sum(), counts / counts.sum(), N_BOOT))
    out = {}
    for m in METRICS:
        lo, hi = np.nanpercentile(draws[m], [2.5, 97.5])
        out[m] = {"point": float(point[m]), "lo": float(lo), "hi": float(hi)}
    return out


# ── data ─────────────────────────────────────────────────────────────────────
def _read(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"SERIALNO": str})
    data["id"] = data["ST"].astype(str) + "," + data["SERIALNO"] + "," + data["SPORDER"].astype(str)
    return data.set_index("id")


def load(data_dir: Path, mode: str, r3_dir: Path | None = None, dev_only: bool = False):
    data = _read(data_dir / "acs_income_2018.csv.gz")
    parts = {}
    for name in (["train", "dev"] + (["test"] if mode == "test" else [])):
        ids = (data_dir / f"split_ids_{name}.txt").read_text(encoding="utf-8").split()
        parts[name] = data.loc[ids]
    if mode == "r3" and not dev_only:
        ids = (r3_dir / "split_ids_unused.txt").read_text(encoding="utf-8").split()
        parts["unused"] = data.loc[ids]
        fresh = _read(r3_dir / "acs_income_2019_heldout.csv.gz")
        ids = (r3_dir / "split_ids_fresh2019.txt").read_text(encoding="utf-8").split()
        parts["fresh2019"] = fresh.loc[ids]
        used = set(parts["train"].index) | set(parts["dev"].index)
        assert not used & set(parts["unused"].index)
        assert not set(parts["fresh2019"]["ST"]) & (set(parts["train"]["ST"]) | set(parts["unused"]["ST"]))
    assert not set(parts["train"].index) & set(parts["dev"].index)
    if "test" in parts:
        assert not set(parts["test"]["ST"]) & (set(parts["train"]["ST"]) | set(parts["dev"]["ST"]))
    return parts


def arrays(part):
    return (part["label"].to_numpy(dtype=int),
            part["group"].map({name: i for i, name in enumerate(GROUPS)}).to_numpy(dtype=int))


# ── methods ──────────────────────────────────────────────────────────────────
def _eg_job(X, y, g, constraint, eps, bound=None):
    from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
    from sklearn.linear_model import LogisticRegression

    moment = DemographicParity if constraint == "dp" else EqualizedOdds
    kwargs = {} if bound is None else {"difference_bound": bound}
    model = ExponentiatedGradient(LogisticRegression(max_iter=1000), moment(**kwargs), eps=eps)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y, sensitive_features=g)
    n_warn = sum("converge" in str(w.message).lower() for w in caught)
    return model, n_warn


def fit_all(parts, mode="dev", dev_only=False):
    from error_parity import RelaxedThresholdOptimizer
    from fairlearn.postprocessing import ThresholdOptimizer
    from fairlearn.preprocessing import CorrelationRemover
    from joblib import Parallel, delayed
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from audit.mitigation import reweighing_weights

    y_tr, g_tr = arrays(parts["train"])
    y_dev, g_dev = arrays(parts["dev"])
    encoder = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200, sparse_output=False), CATEGORICAL),
    ])
    X_lr = {"train": encoder.fit_transform(parts["train"][FEATURES])}
    for name in parts:
        if name != "train":
            X_lr[name] = encoder.transform(parts[name][FEATURES])
    X_hgb = {name: part[FEATURES].to_numpy(dtype=float) for name, part in parts.items()}
    race_cols = [i for i, col in enumerate(encoder.get_feature_names_out()) if col.startswith("cat__RAC1P_")]
    print("ENCODED", X_lr["train"].shape, "race columns", len(race_cols), flush=True)

    scores, preds, info, timing = {}, {}, {}, {}
    convergence = {}

    def lr():
        return LogisticRegression(max_iter=1000)

    def timed(key, fn):
        tick = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn()
        convergence[key] = sum("converge" in str(w.message).lower() for w in caught)
        timing[key] = time.perf_counter() - tick
        return result

    base = {
        "lr": timed("lr", lambda: lr().fit(X_lr["train"], y_tr)),
        "hgb": timed("hgb", lambda: HistGradientBoostingClassifier(random_state=0).fit(X_hgb["train"], y_tr)),
    }
    weights = reweighing_weights(g_tr, y_tr)
    rw = {
        "lr": timed("lr_rw", lambda: lr().fit(X_lr["train"], y_tr, sample_weight=weights)),
        "hgb": timed("hgb_rw", lambda: HistGradientBoostingClassifier(random_state=0).fit(
            X_hgb["train"], y_tr, sample_weight=weights)),
    }
    X = {"lr": X_lr, "hgb": X_hgb}
    for b in ("lr", "hgb"):
        scores[b] = {name: base[b].predict_proba(X[b][name])[:, 1] for name in parts}
        for t in THRESHOLDS:
            key = f"{b}_t{t:.2f}"
            preds[key] = {name: (s >= t).astype(int) for name, s in scores[b].items()}
            info[key] = {"family": "unconstrained, threshold sweep", "base": b, "knob": f"threshold {t:.2f}"}
        key = f"{b}_rw"
        preds[key] = {name: rw[b].predict(X[b][name]).astype(int) for name in parts}
        info[key] = {"family": "Reweighing (implemented here)", "base": b, "knob": "threshold 0.50"}

    eg_bound_jobs = [(c, b) for c in ("dp", "eo") for b in EG_BOUNDS] if mode == "r3" else []
    if dev_only:
        fitted = Parallel(n_jobs=len(eg_bound_jobs))(
            delayed(_eg_job)(X_lr["train"], y_tr, g_tr, c, EG_BOUND_EPS, b) for c, b in eg_bound_jobs)
        _add_eg_bounds(preds, info, convergence, timing, eg_bound_jobs, fitted, X_lr, parts, time.perf_counter())
        return preds, info, timing, convergence

    for alpha in CR_ALPHAS:
        key = f"lr_cr{alpha}"

        def fit_cr(alpha=alpha):
            remover = CorrelationRemover(sensitive_feature_ids=race_cols, alpha=alpha)
            model = lr().fit(remover.fit_transform(X_lr["train"]), y_tr)
            return remover, model
        remover, model = timed(key, fit_cr)
        preds[key] = {name: model.predict(remover.transform(X_lr[name])).astype(int) for name in parts}
        info[key] = {"family": "Fairlearn CorrelationRemover", "base": "lr", "knob": f"alpha {alpha}"}

    jobs = [(c, eps) for c in ("dp", "eo") for eps in EG_EPS]
    tick = time.perf_counter()
    fitted = Parallel(n_jobs=len(jobs) + len(eg_bound_jobs))(
        [delayed(_eg_job)(X_lr["train"], y_tr, g_tr, c, eps) for c, eps in jobs]
        + [delayed(_eg_job)(X_lr["train"], y_tr, g_tr, c, EG_BOUND_EPS, b) for c, b in eg_bound_jobs])
    fitted, fitted_bounds = fitted[:len(jobs)], fitted[len(jobs):]
    _add_eg_bounds(preds, info, convergence, timing, eg_bound_jobs, fitted_bounds, X_lr, parts, tick)
    for (c, eps), (model, n_warn) in zip(jobs, fitted):
        key = f"lr_eg_{c}{eps}"
        preds[key] = {name: np.asarray(model.predict(X_lr[name], random_state=SEED), dtype=int) for name in parts}
        info[key] = {"family": f"Fairlearn ExponentiatedGradient ({'DemographicParity' if c == 'dp' else 'EqualizedOdds'})",
                     "base": "lr", "knob": f"eps {eps}"}
        convergence[key] = n_warn
        timing[key] = time.perf_counter() - tick  # parallel wall time for all EG fits

    # Post-processing is fitted on dev rows (as in Cruz & Hardt), so its dev scores are in-sample.
    for b in ("lr", "hgb"):
        for c, name_c in (("eo", "equalized_odds"), ("dp", "demographic_parity")):
            for tol in PP_TOL:
                key = f"{b}_pp_{c}{tol}"
                try:
                    opt = RelaxedThresholdOptimizer(predictor=lambda s: s[:, 0], constraint=name_c,
                                                    tolerance=tol, seed=SEED)
                    timed(key, lambda: opt.fit(scores[b]["dev"].reshape(-1, 1), y_dev, group=g_dev))
                    preds[key] = {name: np.asarray(opt.predict(s.reshape(-1, 1), group=arrays(parts[name])[1]), dtype=int)
                                  for name, s in scores[b].items()}
                except Exception as exc:  # recorded and printed; the curve shows the gap
                    print("PP_FAIL", key, type(exc).__name__, exc, flush=True)
                    info[key] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
                info[key] = {"family": f"error-parity relaxed thresholds ({name_c})", "base": b, "knob": f"tolerance {tol}"}
            key = f"{b}_fl_to_{c}"
            opt = ThresholdOptimizer(estimator=base[b], constraints=name_c, prefit=True, predict_method="predict_proba")
            timed(key, lambda: opt.fit(X[b]["dev"], y_dev, sensitive_features=g_dev))
            preds[key] = {name: np.asarray(opt.predict(X[b][name], sensitive_features=arrays(parts[name])[1],
                                                       random_state=SEED), dtype=int) for name in parts}
            info[key] = {"family": f"Fairlearn ThresholdOptimizer ({name_c}, strict)", "base": b, "knob": "fit on dev"}
    return preds, info, timing, convergence


def _add_eg_bounds(preds, info, convergence, timing, jobs, fitted, X_lr, parts, tick):
    for (c, bound), (model, n_warn) in zip(jobs, fitted):
        key = f"lr_egb_{c}{bound}"
        preds[key] = {name: np.asarray(model.predict(X_lr[name], random_state=SEED), dtype=int) for name in parts}
        info[key] = {"family": f"Fairlearn ExponentiatedGradient ({'DemographicParity' if c == 'dp' else 'EqualizedOdds'}, "
                               "difference_bound sweep)", "base": "lr",
                     "knob": f"difference_bound {bound}, eps {EG_BOUND_EPS}"}
        convergence[key] = n_warn
        timing[key] = time.perf_counter() - tick  # parallel wall time for all EG fits


def select(points, family, base, metric):
    """Dev-only rule: most accurate dev point with dev `metric` <= TARGET."""
    pool = [p for p in points if p.get("family") == family and p.get("base") == base]
    ok = [p for p in pool if p["dev"][metric]["point"] <= TARGET]
    if not ok:
        return None
    return max(ok, key=lambda p: p["dev"]["accuracy"]["point"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--mode", choices=("dev", "test", "r3"), required=True)
    parser.add_argument("--r3-data", help="directory with the round-3 files (mode r3)")
    parser.add_argument("--dev-only", action="store_true", help="mode r3: fit the new sweep, score train/dev only")
    parser.add_argument("--out", default=str(ROOT / "results"))
    args = parser.parse_args()
    started = time.perf_counter()
    data_dir = Path(args.data)
    r3_dir = Path(args.r3_data) if args.r3_data else None
    # The 2018 test ids are never read in mode r3, so their hash is not checked there.
    check_frozen(data_dir, skip=("split_ids_test.txt",) if args.mode == "r3" else ())
    if args.mode == "r3" and not args.dev_only:
        check_frozen(r3_dir, FROZEN_R3)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    parts = load(data_dir, args.mode, r3_dir, args.dev_only)
    print("ROWS", {k: len(v) for k, v in parts.items()}, flush=True)
    preds, info, timing, convergence = fit_all(parts, args.mode, args.dev_only)

    points = []
    for key, by_split in preds.items():
        row = {"key": key, **info[key], "fit_seconds": timing.get(key), "convergence_warnings": convergence.get(key, 0)}
        for name, pred in by_split.items():
            y, g = arrays(parts[name])
            row[name] = summarise(y, pred, g)
        points.append(row)
    failures = {k: v["error"] for k, v in info.items() if "error" in v}

    selections = []
    families = sorted({(p["family"], p["base"]) for p in points})
    for metric in ("eod", "dpd"):
        for family, base in families:
            chosen = select(points, family, base, metric)
            selections.append({"constraint": f"dev {metric} <= {TARGET}", "family": family, "base": base,
                               "key": chosen["key"] if chosen else None})

    if args.mode == "r3" and not args.dev_only:
        # The refit must reproduce the round-2 dev numbers, or the new rows describe other models.
        saved = {p["key"]: p["dev"] for p in json.loads((ROOT / "results" / "acs_income.json").read_text())["points"]}
        reproduction = {}
        for p in points:
            if p["key"] in saved:
                reproduction[p["key"]] = max(abs(p["dev"][m][e] - saved[p["key"]][m][e])
                                             for m in METRICS for e in ("point", "lo", "hi"))
        print("DEV_REPRODUCTION max_abs_diff", max(reproduction.values()), "points", len(reproduction), flush=True)
    else:
        reproduction = None

    result = {
        "mode": args.mode + ("_dev_only" if args.dev_only else ""), "manifest": manifest,
        "dev_reproduction_max_abs_diff": reproduction, "groups": GROUPS, "n_boot": N_BOOT, "seed": SEED,
        "rows": {name: len(part) for name, part in parts.items()},
        "group_counts": {name: part["group"].value_counts().reindex(GROUPS).fillna(0).astype(int).to_dict()
                         for name, part in parts.items()},
        "positives": {name: int(part["label"].sum()) for name, part in parts.items()},
        "grids": {"thresholds": THRESHOLDS, "cr_alpha": CR_ALPHAS, "eg_eps": EG_EPS, "pp_tolerance": PP_TOL,
                  "target": TARGET, **({"eg_bounds": EG_BOUNDS, "eg_bound_eps": EG_BOUND_EPS}
                                       if args.mode == "r3" else {})},
        "points": points, "selections": selections, "failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
    }
    # Per-state spread of the selected points (dev states in --mode dev, held-out states in --mode test).
    split = {"dev": "dev", "test": "test"}.get(args.mode, "fresh2019" if "fresh2019" in parts else "dev")
    per_state = {}
    y_s, g_s = arrays(parts[split])
    states = parts[split]["ST"].to_numpy()
    for sel in selections:
        if sel["key"] is None or sel["key"] in per_state:
            continue
        pred = preds[sel["key"]][split]
        per_state[sel["key"]] = {st: {m: float(v) for m, v in metrics_from_counts(
            cells(y_s[states == st], pred[states == st], g_s[states == st])).items()}
            for st in sorted(set(states))}
    result["per_state_split"], result["per_state"] = split, per_state
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = {"test": "acs_income.json", "dev": "acs_income_dev.json"}.get(
        args.mode, "acs_income_r3_dev.json" if args.dev_only else "acs_income_r3.json")
    (out / name).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("WROTE", out / name, "points", len(points), "failures", failures, "elapsed", round(result["elapsed_seconds"], 1))


if __name__ == "__main__":
    main()
