"""Metrik evaluasi dan inferensi (bootstrap). Murni numpy supaya cepat."""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .config import LABELS, RANDOM_STATE


def _encode(y) -> np.ndarray:
    idx = {l: i for i, l in enumerate(LABELS)}
    return np.fromiter((idx[v] for v in y), dtype=np.int64, count=len(y))


def _macro_f1_int(y: np.ndarray, p: np.ndarray, k: int = len(LABELS)) -> float:
    tp = np.bincount(y[y == p], minlength=k).astype(float)
    pred = np.bincount(p, minlength=k).astype(float)
    true = np.bincount(y, minlength=k).astype(float)
    denom = pred + true
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def macro_f1(y_true, y_pred) -> float:
    return _macro_f1_int(_encode(y_true), _encode(y_pred))


def bootstrap_ci(y_true, y_pred, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = RANDOM_STATE) -> tuple[float, float, float]:
    """Macro-F1 dan interval persentil bootstrap (resampling komentar)."""
    y, p = _encode(y_true), _encode(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.array([_macro_f1_int(y[i], p[i]) for i in idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return _macro_f1_int(y, p), float(lo), float(hi)


def paired_bootstrap_diff(y_true, pred_a, pred_b, n_boot: int = 2000,
                          seed: int = RANDOM_STATE) -> dict:
    """Selisih macro-F1 (A - B) pada resampel yang SAMA. p adalah pendekatan dua sisi."""
    y, a, b = _encode(y_true), _encode(pred_a), _encode(pred_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.array([_macro_f1_int(y[i], a[i]) - _macro_f1_int(y[i], b[i]) for i in idx])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": _macro_f1_int(y, a) - _macro_f1_int(y, b),
            "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "p_approx": float(min(p, 1.0))}


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    r = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return pd.DataFrame(r).T.loc[LABELS + ["macro avg"], ["precision", "recall", "f1-score", "support"]]


def confusion_df(y_true, y_pred) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABELS),
                        index=[f"aktual:{l}" for l in LABELS], columns=[f"prediksi:{l}" for l in LABELS])


def expected_calibration_error(y_true, proba: np.ndarray, n_bins: int = 10) -> float:
    """ECE: selisih rata-rata antara keyakinan model dan akurasi sebenarnya (0 = terkalibrasi sempurna).

    proba: array (n, 3) dengan urutan kolom = config.LABELS.
    """
    y = _encode(y_true)
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)
