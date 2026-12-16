"""Cached-prediction statistics for the paper; no training or encoder inference.

KL intervals retain the window-weighted estimand while resampling entire patients.
The prior correction cross-fits a calibrator on existing OOF predictions; it is NOT
a fully nested evaluation of encoder training (outer patients enter other encoders).

Two generations of helpers live here: the original per-patient test/prior/slice
tools (``cluster_interval``, ``patient_bootstrap``, ``paired_patient_test``,
``scale_probs``, ``nested_prior``, ...) and the paper-grade statistics requested by
reviewers (``clustered_bootstrap_kl_table``, ``paired_clustered_bootstrap_kl_diff``,
``wilcoxon_paired_by_patient``, ``fit_prior_scales``, ``kl_by_bin``), built on
:func:`eeg_mae.metrics.clustered_bootstrap_kl_ci`.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .constants import CLASSES_6, FAMILY_NAMES
from .metrics import (
    clustered_bootstrap_kl_ci,
    family_id,
    kl_divergence,
    per_sample_kl,
    row_entropy,
)

LRDA = CLASSES_6.index("LRDA")
OTHER = CLASSES_6.index("Other")

#: Metric row order shared by the bootstrap table and the paired-diff routines.
METRIC_NAMES = ["overall", *CLASSES_6, *(f"family_{n}" for n in FAMILY_NAMES)]


def cluster_interval(values, patients, *, n_boot=10000, seed=20260919):
    """Percentile 95% CI for a window mean, sampling contributing patients equally.

    Each selected patient contributes all their rows, including multiplicity. For
    class-conditional estimates the sampling population is patients with that class.
    This is not the mean of patient means. Memory is bounded by batching replicates.
    """
    values = np.asarray(values, dtype=float)
    patients = np.asarray(patients)
    if values.ndim != 1 or values.shape != patients.shape or not np.isfinite(values).all():
        raise ValueError("Expected aligned finite one-dimensional values and patients")
    if not len(values):
        return (float("nan"),) * 3
    _, inv = np.unique(patients, return_inverse=True)
    n = inv.max() + 1
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for start in range(0, n_boot, 256):
        idx = rng.integers(n, size=(min(256, n_boot - start), n))
        boots[start:start + len(idx)] = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def patient_bootstrap(kl, patients, hard, *, n_boot=10000, seed=20260919):
    kl, patients, hard = map(np.asarray, (kl, patients, hard))
    if kl.shape != patients.shape or hard.shape != kl.shape:
        raise ValueError("KL, patient IDs and hard labels must align")
    masks = {"overall": np.ones(len(kl), bool)}
    masks.update({c: hard == i for i, c in enumerate(CLASSES_6)})
    return {c: cluster_interval(kl[m], patients[m], n_boot=n_boot, seed=seed)
            for c, m in masks.items()}


def paired_patient_test(a, b, patients, mask, *, n_boot=10000, seed=20260919):
    """Two-sided signed-rank test on paired patient-mean KL; positive b-a favors a.

    The signed-rank null assumes a symmetric difference distribution. CIs describe
    the mean patient difference, a distinct estimand from window-weighted KL.
    """
    a, b, patients, mask = map(np.asarray, (a, b, patients, mask))
    frame = pd.DataFrame({"patient": patients[mask], "a": a[mask], "b": b[mask]})
    means = frame.groupby("patient", sort=True)[["a", "b"]].mean()
    d = (means.b - means.a).to_numpy()
    if not len(d):
        raise ValueError("No patients contribute to paired test")
    stat, p = (0.0, 1.0) if np.all(d == 0) else wilcoxon(
        d, alternative="two-sided", zero_method="wilcox", method="auto")
    mean, lo, hi = cluster_interval(d, np.arange(len(d)), n_boot=n_boot, seed=seed)
    return {"n_patients": len(d), "mean_a": float(means.a.mean()),
            "mean_b": float(means.b.mean()), "mean_diff": mean,
            "median_diff": float(np.median(d)), "diff_lo": lo, "diff_hi": hi,
            "frac_a_better": float((d > 0).mean()), "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(p)}


def scale_probs(p, scales):
    q = np.asarray(p, dtype=float).copy()
    if q.ndim != 2 or not np.isfinite(q).all() or (q < 0).any() or (q.sum(1) <= 0).any():
        raise ValueError("Invalid probability matrix")
    for idx, scale in scales.items():
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scales must be finite and positive")
        q[:, idx] *= scale
    return q / q.sum(1, keepdims=True)


def nested_prior(oof, labels, folds, grid):
    """Fit Other/LRDA multipliers on four OOF folds and apply to the fifth.

    Grid is fixed before held-out scoring. Only complementary-fold labels enter
    selection. Returns corrected probabilities and scales in sorted fold order.
    Existing OOF fits overlap: call this cross-fitted OOF calibration, not nested CV.
    """
    oof, labels, folds = map(np.asarray, (oof, labels, folds))
    if oof.shape != labels.shape or folds.shape != (len(labels),) or len(np.unique(folds)) < 2:
        raise ValueError("Expected aligned predictions, labels and at least two folds")
    keys = list(grid)
    candidates = [dict(zip(keys, vals, strict=True)) for vals in product(*(grid[k] for k in keys))]
    losses = np.column_stack([per_sample_kl(labels, scale_probs(oof, s)) for s in candidates])
    corrected, selected = np.empty_like(oof, dtype=float), []
    for fold in np.unique(folds):
        test = folds == fold
        best = candidates[int(np.argmin(losses[~test].mean(0)))]
        corrected[test] = scale_probs(oof[test], best)
        selected.append(best)
    return corrected, selected


def _bins(x, edges):
    """Left-closed bins; final right endpoint included, no silent dropped endpoints."""
    x, edges = np.asarray(x), np.asarray(edges)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Bin edges must increase")
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        yield lo, hi, (x >= lo) & ((x <= hi) if i == len(edges) - 2 else (x < hi))


def reliability_bins(expert, pred, edges):
    """Target-conditioned response curve (bins in expert mass, not reliability ECE)."""
    expert, pred = np.asarray(expert), np.asarray(pred)
    return pd.DataFrame([
        {"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
         "expert_mean": float(expert[m].mean()) if m.any() else np.nan,
         "pred_mean": float(pred[m].mean()) if m.any() else np.nan}
        for lo, hi, m in _bins(expert, edges)
    ])


def entropy_by_class(labels, oof):
    hard, target, pred = labels.argmax(1), row_entropy(labels), row_entropy(oof)
    masks = {c: hard == i for i, c in enumerate(CLASSES_6)}
    masks["all"] = np.ones(len(labels), bool)
    return pd.DataFrame([
        {"class": c, "n": int(m.sum()), "target_entropy": target[m].mean(),
         "pred_entropy": pred[m].mean()} for c, m in masks.items()
    ])


def slice_kl(kl, x, edges):
    kl = np.asarray(kl)
    return pd.DataFrame([
        {"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
         "kl": float(kl[m].mean()) if m.any() else np.nan}
        for lo, hi, m in _bins(x, edges)
    ])


def pick_examples(labels, mae, cnn, agreement, min_agreement=0.66, *, strict_laterality=False):
    """Deterministic illustrative selection by KL contrast, not clinical adjudication.

    MAE-win LRDA: positive CNN-minus-MAE KL. With strict_laterality=True also
    require MAE argmax LRDA and CNN argmax GRDA (used for the paper figure).
    CNN-win seizure: CNN argmax Seizure, positive MAE-minus-CNN KL.
    Other dump: LRDA target, MAE argmax Other, positive predicted Other excess.
    Rank within each pool by its contrast; caller must verify cached spectrograms.
    """
    hard, mh, ch = labels.argmax(1), mae.argmax(1), cnn.argmax(1)
    diff = per_sample_kl(labels, cnn) - per_sample_kl(labels, mae)
    eligible = np.asarray(agreement) >= min_agreement
    pools = {
        "mae_win_lrda": (eligible & (hard == 3) & (diff > 0)
                         & ((mh == 3) & (ch == 4) if strict_laterality else (mh != 5)), diff),
        "cnn_win_seizure": (eligible & (hard == 0) & (ch == 0) & (diff < 0), -diff),
        "lrda_other_dump": (eligible & (hard == 3) & (mh == 5) & (mae[:, 5] > labels[:, 5]),
                            mae[:, 5] - labels[:, 5]),
    }
    out = {}
    for name, (mask, score) in pools.items():
        idx = np.flatnonzero(mask)
        if not len(idx):
            raise ValueError(f"No eligible example for {name}; do not fabricate one")
        out[name] = int(idx[np.argmax(score[idx])])
    return out


# --------------------------------------------------------------------------- #
# Paper-grade reviewer statistics (clustered bootstrap / Wilcoxon / priors / bins)
# --------------------------------------------------------------------------- #
def _observed_metric_values(sample_kl: np.ndarray, hard: np.ndarray, fam: np.ndarray) -> np.ndarray:
    """Overall, per-class (hard label) and per-family mean per-sample KL — ``(10,)``."""
    vals = [float(sample_kl.mean())]
    vals += [float(sample_kl[hard == c].mean()) for c in range(len(CLASSES_6))]
    vals += [float(sample_kl[fam == f].mean()) for f in range(len(FAMILY_NAMES))]
    return np.array(vals)


def _cluster_draw_stats(
    sample_kl: np.ndarray,
    hard: np.ndarray,
    fam: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Per-draw overall/per-class/family mean KL, shape ``(n_boot, 10)``.

    Each draw resamples clusters (patients) with replacement and pools all their
    windows. Per-class sums use ``np.bincount`` over hard-class ids, family sums
    over ``family_id`` codes; empty strata yield NaN for that draw.
    """
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sizes = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    grouped = np.argsort(inv, kind="stable")
    n_cl = len(sizes)
    n_cls, n_fam = len(CLASSES_6), len(FAMILY_NAMES)
    rng = np.random.default_rng(seed)
    stats = np.empty((n_boot, 1 + n_cls + n_fam))
    for b in range(n_boot):
        drawn = rng.integers(0, n_cl, n_cl)
        idx = np.concatenate([grouped[starts[c]:starts[c + 1]] for c in drawn])
        kl = sample_kl[idx]
        stats[b, 0] = kl.mean()
        h = hard[idx]
        cnt = np.bincount(h, minlength=n_cls)
        safe = np.where(cnt == 0, 1, cnt)
        vals = np.bincount(h, weights=kl, minlength=n_cls) / safe
        vals[cnt == 0] = np.nan
        stats[b, 1:1 + n_cls] = vals
        f = fam[idx]
        fcnt = np.bincount(f, minlength=n_fam)
        fsafe = np.where(fcnt == 0, 1, fcnt)
        fvals = np.bincount(f, weights=kl, minlength=n_fam) / fsafe
        fvals[fcnt == 0] = np.nan
        stats[b, 1 + n_cls:] = fvals
    return stats


def clustered_bootstrap_kl_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    model: str = "model",
    n_boot: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """Tidy patient-clustered bootstrap rows for overall, per-class and family KL.

    One row per metric in :data:`METRIC_NAMES` with the observed ``kl`` and a
    percentile 95% CI, each computed by :func:`eeg_mae.metrics.clustered_bootstrap_kl_ci`
    on the corresponding metric slice (class/family slices resample the patients
    contributing that slice). Keys: model, metric, n_windows, kl, ci_lo, ci_hi.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    cl = np.asarray(clusters)
    hard = yt.argmax(axis=1)
    fam = family_id(yt)
    rows: list[dict] = []
    for metric in METRIC_NAMES:
        if metric == "overall":
            mask = np.ones(len(yt), dtype=bool)
        elif metric.startswith("family_"):
            mask = fam == FAMILY_NAMES.index(metric.removeprefix("family_"))
        else:
            mask = hard == CLASSES_6.index(metric)
        m, lo, hi = clustered_bootstrap_kl_ci(yt[mask], yp[mask], cl[mask], n_boot=n_boot, seed=seed)
        rows.append({"model": model, "metric": metric, "n_windows": int(mask.sum()),
                     "kl": m, "ci_lo": lo, "ci_hi": hi})
    return rows


def paired_clustered_bootstrap_kl_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """Paired patient-clustered bootstrap on ``mean KL(pred_b) - mean KL(pred_a)``.

    Both models share the same resampled patients each draw (paired diffs). Draw-wise
    stats are vectorised with ``np.bincount`` over hard-class ids (per-class KL) and
    ``family_id`` for the three family rows. Returns one dict per metric in
    :data:`METRIC_NAMES`: metric, diff (observed b−a on all windows; positive favours
    ``pred_a``), ci_lo, ci_hi (percentiles of the per-draw diffs).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    hard = yt.argmax(axis=1)
    fam = family_id(yt)
    kl_a = per_sample_kl(yt, pred_a)
    kl_b = per_sample_kl(yt, pred_b)
    draws_a = _cluster_draw_stats(kl_a, hard, fam, clusters, n_boot, seed)
    draws_b = _cluster_draw_stats(kl_b, hard, fam, clusters, n_boot, seed)  # same seed -> same draws
    diffs = draws_b - draws_a
    obs = _observed_metric_values(kl_b, hard, fam) - _observed_metric_values(kl_a, hard, fam)
    rows = []
    for j, metric in enumerate(METRIC_NAMES):
        lo, hi = np.quantile(diffs[:, j], [0.025, 0.975])
        rows.append({"metric": metric, "diff": float(obs[j]),
                     "ci_lo": float(lo), "ci_hi": float(hi)})
    return rows


def wilcoxon_paired_by_patient(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    patients: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Wilcoxon signed-rank test on per-patient mean per-sample KL (``a − b``).

    Each patient contributes the mean per-sample KL of their masked windows for each
    model; the pairing is by patient, so heavily-sampled patients count once. Returns
    n_patients, median_diff (a−b; negative means ``pred_a`` is better), q1/q3 of the
    patient differences, the Wilcoxon statistic and two-sided p-value, and the
    fraction of patients where ``pred_a`` has lower KL.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    kl_a = per_sample_kl(yt, pred_a)
    kl_b = per_sample_kl(yt, pred_b)
    patients = np.asarray(patients)
    if mask is None:
        mask = np.ones(len(yt), dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    frame = pd.DataFrame({"patient": patients[mask], "a": kl_a[mask], "b": kl_b[mask]})
    means = frame.groupby("patient", sort=True)[["a", "b"]].mean()
    d = (means["a"] - means["b"]).to_numpy()
    if not len(d):
        raise ValueError("No patients contribute to the paired test")
    if np.all(d == 0):
        w_stat, p_value = 0.0, 1.0
    else:
        w_stat, p_value = wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto")
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return {"n_patients": int(len(d)), "median_diff": float(med), "q1": float(q1), "q3": float(q3),
            "w_stat": float(w_stat), "p_value": float(p_value),
            "frac_a_better": float((d < 0).mean())}


def scale_lrda_other(y_pred: np.ndarray, s_lrda: float, s_other: float, eps: float = 1e-15) -> np.ndarray:
    """Multiply the LRDA and Other prediction columns, clip to ``eps``, renormalise rows."""
    q = np.asarray(y_pred, dtype=np.float64).copy()
    q[:, LRDA] *= s_lrda
    q[:, OTHER] *= s_other
    q = np.clip(q, eps, 1.0)
    return q / q.sum(axis=1, keepdims=True)


def fit_prior_scales(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lrda_scales,
    other_scales,
) -> tuple[float, float]:
    """Grid-search the (LRDA scale, Other scale) pair minimising overall KL.

    Each candidate multiplies the LRDA and Other prediction columns, clips to
    ``1e-15`` and renormalises rows before scoring. Returns ``(s_lrda, s_other)``.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    best = (float(lrda_scales[0]), float(other_scales[0]))
    best_kl = np.inf
    for s_lrda in lrda_scales:
        for s_other in other_scales:
            k = kl_divergence(yt, scale_lrda_other(y_pred, float(s_lrda), float(s_other)))
            if k < best_kl:
                best_kl = k
                best = (float(s_lrda), float(s_other))
    return best


def kl_by_bin(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    bin_ids: np.ndarray,
    patients: np.ndarray | None = None,
) -> list[dict]:
    """Mean per-sample KL of two models per bin, with window and patient counts.

    ``bin_ids`` are integer labels aligned with the rows (e.g. from ``np.digitize``
    or decile ranks); rows come back in sorted-bin order. Keys: bin, n_windows,
    n_patients (None when ``patients`` is not given), kl_a, kl_b.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    kl_a = per_sample_kl(yt, pred_a)
    kl_b = per_sample_kl(yt, pred_b)
    bin_ids = np.asarray(bin_ids)
    pat = None if patients is None else np.asarray(patients)
    rows = []
    for b in np.unique(bin_ids):
        m = bin_ids == b
        row = {"bin": int(b), "n_windows": int(m.sum()),
               "n_patients": int(pd.unique(pat[m]).size) if pat is not None else None,
               "kl_a": float(kl_a[m].mean()), "kl_b": float(kl_b[m].mean())}
        rows.append(row)
    return rows
