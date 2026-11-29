"""Exact row bootstrap using joint cell counts."""

from __future__ import annotations

import warnings

import numpy as np


def joint_cells(y_true, preds: dict[str, np.ndarray], g_codes, n_groups):
    """Encode group, label and predictions in dict order."""
    cell_index = 2 * np.asarray(g_codes, dtype=int) + np.asarray(y_true, dtype=int)
    for pred in preds.values():
        cell_index = 2 * cell_index + np.asarray(pred, dtype=int)
    n_cells = n_groups * 2 * 2 ** len(preds)
    decode = (n_groups, tuple(preds))
    return cell_index, n_cells, decode


def draw_counts(cell_index, n_cells, n_boot, seed):
    """Draw row-resample cell totals and return the original totals as well."""
    observed = np.bincount(cell_index, minlength=n_cells)
    n_rows = len(cell_index)
    if not n_rows or n_boot < 1:
        raise ValueError("Bootstrap requires at least one row and one draw")
    draws = np.random.default_rng(seed).multinomial(n_rows, observed / n_rows, size=n_boot)
    return draws, observed


def group_stats(counts, decode, key):
    n_groups, keys = decode
    n_methods = len(keys)
    weights = np.atleast_2d(counts).reshape(-1, n_groups, 2, 2 ** n_methods)
    predicted = (np.arange(2 ** n_methods) >> (n_methods - 1 - keys.index(key))) & 1
    selected = weights[..., predicted == 1].sum(axis=-1)
    return {
        "n": weights.sum(axis=(2, 3)),
        "positives": weights[:, :, 1, :].sum(axis=-1),
        "selected": selected.sum(axis=-1),
        "tp": selected[:, :, 1],
        "fp": selected[:, :, 0],
    }


def _divide(num, den, fill=np.nan):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), fill),
                     where=den > 0)


def _extrema(values):
    valid = np.isfinite(values)
    lo = np.min(values, axis=1, where=valid, initial=np.inf)
    hi = np.max(values, axis=1, where=valid, initial=-np.inf)
    present = valid.any(axis=1)
    return np.where(present, lo, np.nan), np.where(present, hi, np.nan)


def between_group_metrics(stats):
    n, pos, selected, tp, fp = (stats[key] for key in ("n", "positives", "selected", "tp", "fp"))
    lo, hi = _extrema(_divide(selected, n))
    tpr_lo, tpr_hi = _extrema(_divide(tp, pos))
    fpr_lo, fpr_hi = _extrema(_divide(fp, n - pos))
    return {
        "accuracy": _divide((tp + n - pos - (selected - tp)).sum(axis=1), n.sum(axis=1)),
        "dir": _divide(lo, hi),
        "dpd": hi - lo,
        "eod": np.fmax(tpr_hi - tpr_lo, fpr_hi - fpr_lo),
    }


REFERENCE_RULES = ("largest", "highest_rate")


def reference_metrics(stats, reference_code=None, rule="largest"):
    """Compare groups with a fixed reference, or one re-chosen in each draw by ``rule``.

    "largest" picks the group with the most rows; "highest_rate" picks the group
    with the highest selection rate (the 4/5ths-rule convention). Taking the
    maximum of noisy small-group rates biases every ratio downward, which is why
    "largest" is the default (see results/calibration.md).
    """
    n, pos, selected, tp, fp = (stats[key] for key in ("n", "positives", "selected", "tp", "fp"))
    rates = _divide(selected, n)
    if rule not in REFERENCE_RULES:
        raise ValueError(f"Unknown reference rule {rule!r}; choose one of {REFERENCE_RULES}")
    if reference_code is None and rule == "largest":
        reference_code = np.argmax(n, axis=1)
    elif reference_code is None:
        reference_code = np.argmax(np.where(n > 0, rates, -np.inf), axis=1)
    ref = np.broadcast_to(reference_code, (len(n),))[:, None]

    def reference(values):
        return np.take_along_axis(values, ref, axis=1)

    tpr = _divide(tp, pos, fill=0.0)
    fpr = _divide(fp, n - pos, fill=0.0)
    present = (n > 0) & (reference(n) > 0)
    return {
        "dir": _divide(rates, reference(rates)),
        "dpd": np.abs(rates - reference(rates)),
        "eod": np.where(present, np.maximum(np.abs(tpr - reference(tpr)),
                                           np.abs(fpr - reference(fpr))), np.nan),
    }


def percentile_interval(draws, axis=0, level=0.95):
    tail = 50 * (1 - level)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        lo, hi = np.nanpercentile(draws, [tail, 100 - tail], axis=axis)
    return lo, hi
