"""Evaluation metrics: the competition KL divergence + helpers for the thesis.

``kl_divergence`` is the Kaggle HMS metric (lower is better). ``per_class_kl`` and
``bootstrap_kl_ci`` support the statistical reporting in the memoria (per-class
breakdown to test the "epileptiform is harder than seizures" hypothesis, and
confidence intervals on the mean KL).
"""
from __future__ import annotations

import numpy as np

from .constants import CLASSES_6, EPILEPTIFORM_IDX, FAMILY_NAMES, SEIZURE_IDX


def _normalise(p: np.ndarray, eps: float) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def kl_divergence(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """Mean per-sample ``sum(y_true * log(y_true / y_pred))`` (the HMS competition metric)."""
    yt = _normalise(np.asarray(y_true, dtype=np.float64), eps)
    yp = _normalise(np.asarray(y_pred, dtype=np.float64), eps)
    return float(np.mean(np.sum(yt * np.log(yt / yp), axis=1)))


def per_sample_kl(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Per-sample KL divergence, shape ``(n_samples,)`` — input to bootstrap CIs."""
    yt = _normalise(np.asarray(y_true, dtype=np.float64), eps)
    yp = _normalise(np.asarray(y_pred, dtype=np.float64), eps)
    return np.sum(yt * np.log(yt / yp), axis=1)


def per_class_kl(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Mean KL contribution grouped by the **hard** (argmax) true class, shape ``(n_classes,)``.

    Localises where error concentrates — e.g. epileptiform (LPD/GPD/LRDA/GRDA) vs Seizure.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    sample_kl = per_sample_kl(yt, y_pred, eps)
    hard = yt.argmax(axis=1)
    n_classes = yt.shape[1]
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        m = hard == c
        if m.any():
            out[c] = sample_kl[m].mean()
    return out


def bootstrap_kl_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for mean KL: returns ``(mean, lo, hi)`` at level ``1-alpha``."""
    sample_kl = per_sample_kl(y_true, y_pred)
    n = len(sample_kl)
    rng = np.random.default_rng(seed)
    boots = np.array([sample_kl[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(sample_kl.mean()), float(lo), float(hi)


def clustered_bootstrap_kl_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Patient-clustered bootstrap CI for mean KL: ``(mean, lo, hi)`` at level 95%.

    Like :func:`bootstrap_kl_ci`, but resamples *clusters* (e.g. patients) with
    replacement instead of individual windows: each replicate pools all windows of
    the drawn clusters, so the percentile interval accounts for within-patient
    correlation while keeping the window-weighted estimand. ``clusters`` must align
    row-wise with ``y_true``/``y_pred``.
    """
    sample_kl = per_sample_kl(y_true, y_pred)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    n_clusters = int(inv.max()) + 1
    slices = [np.flatnonzero(inv == c) for c in range(n_clusters)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([slices[c] for c in drawn])
        boots[b] = sample_kl[idx].mean()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(sample_kl.mean()), float(lo), float(hi)


def family_id(y_true: np.ndarray) -> np.ndarray:
    """Map each sample to {0: Seizure, 1: Epileptiform, 2: Other} via argmax class."""
    hard = np.asarray(y_true).argmax(axis=1)
    fam = np.full(len(hard), 2, dtype=int)
    fam[hard == SEIZURE_IDX] = 0
    fam[np.isin(hard, EPILEPTIFORM_IDX)] = 1
    return fam


def grouped_kl(y_true, y_pred, eps: float = 1e-15) -> dict[str, float]:
    """Mean per-sample KL for Seizure / Epileptiform / Other families."""
    sample = per_sample_kl(y_true, y_pred, eps)
    fam = family_id(y_true)
    out: dict[str, float] = {}
    for i, name in enumerate(FAMILY_NAMES):
        m = fam == i
        out[name] = float(sample[m].mean()) if m.any() else float("nan")
    return out


def oof_score_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Overall + per-class KL and mean p_LRDA on LRDA-argmax windows (lever scoring)."""
    pc = per_class_kl(y_true, y_pred)
    hard = np.asarray(y_true).argmax(axis=1)
    lrda = CLASSES_6.index("LRDA")
    m = hard == lrda
    p_lrda = float(np.asarray(y_pred)[m, lrda].mean()) if m.any() else float("nan")
    row = {"overall": round(kl_divergence(y_true, y_pred), 4)}
    row.update({c: round(float(pc[i]), 4) if np.isfinite(pc[i]) else "" for i, c in enumerate(CLASSES_6)})
    row["p_LRDA"] = round(p_lrda, 4) if np.isfinite(p_lrda) else ""
    return row


def leak_mass(y_true, y_pred, src: str, dst: str, eps: float = 1e-15) -> float:
    """Mean predicted probability on ``dst`` among samples whose hard label is ``src``."""
    src_i, dst_i = CLASSES_6.index(src), CLASSES_6.index(dst)
    hard = np.asarray(y_true).argmax(axis=1)
    yp = _normalise(np.asarray(y_pred, dtype=np.float64), eps)
    m = hard == src_i
    if not m.any():
        return float("nan")
    return float(yp[m, dst_i].mean())


def row_entropy(p: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Shannon entropy of each row of a probability matrix, shape ``(n,)``."""
    pn = _normalise(np.asarray(p, dtype=np.float64), eps)
    return -np.sum(pn * np.log(pn), axis=1)


def mean_by_hard(y_true: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Mean of ``arr`` rows grouped by argmax of ``y_true``. Shape ``(n_classes, arr.shape[1])``."""
    yt = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    hard = yt.argmax(axis=1)
    n_classes = yt.shape[1]
    out = np.full((n_classes, a.shape[1]), np.nan)
    for c in range(n_classes):
        m = hard == c
        if m.any():
            out[c] = a[m].mean(axis=0)
    return out


def argmax_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Counts ``(true_argmax, pred_argmax)``, shape ``(n_classes, n_classes)``."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = yt.shape[1]
    true_h, pred_h = yt.argmax(axis=1), yp.argmax(axis=1)
    out = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(true_h, pred_h, strict=True):
        out[t, p] += 1
    return out

