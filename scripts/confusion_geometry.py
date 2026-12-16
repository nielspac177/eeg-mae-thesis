"""Expert-vs-model confusion geometry on cached OOF (no training).

Asks whether networks trained on expert vote distributions reproduce the
*structure* of expert disagreement, not just its amount. Three measures on the
>=8-vote evaluation slice (39,946 windows, 1,063 patients):

* routing: for windows whose expert argmax is class i, where does the non-argmax
  mass go?  R[i, j] = mean_w q_j / (1 - q_i), j != i  (rows sum to 1).
  Similarity to experts = Pearson r over the 30 off-diagonal cells.
* RSA: 6x6 across-window correlation of class probabilities; Spearman between
  expert and model upper triangles (15 pairs).
* entropy tracking: Spearman between per-window expert and predicted entropy,
  plus the mean entropy excess (pred - expert).
* Fisher-Rao split: embed q -> sqrt(q) on the unit sphere and log-map at the
  uniform distribution. The radius (Fisher-Rao distance from uniform) is how
  certain a distribution is ("when"); the tangent direction is which classes
  it leans toward ("where"). Reported: mean angle between expert and model
  directions (overall and on LRDA-argmax windows), mean radius gap
  (model - expert), and Spearman between expert and model radii.

Uncertainty: patient-clustered bootstrap. Noise ceiling: re-draw each window's
panel as Multinomial(total_votes, expert vector) and score the redrawn panel
against the original exactly like a model.

    ~/venvs/hms/bin/python scripts/confusion_geometry.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from eeg_mae import paths
from eeg_mae.constants import CLASSES_6
from eeg_mae.data import load_train_meta, soft_label_matrix, vote_subset

MODELS = {
    "MAE": "twostage_mae_mean_v3-8",
    "CNN": "twostage_cnn_efficientnet_b0_v3-8",
    "Ensemble7": "ensemble_7_weighted",
}
N_BOOT = 1000
EPS = 1e-12
K = len(CLASSES_6)
OFF = ~np.eye(K, dtype=bool)
TRIU = np.triu_indices(K, 1)


def entropy(q):
    return -(q * np.log(np.clip(q, EPS, 1))).sum(1)


def routing(q, hard):
    """Row i: mean normalized off-argmax mass for windows with expert argmax i."""
    qi = q[np.arange(len(q)), hard]
    share = q / np.clip(1 - qi, EPS, None)[:, None]
    share[np.arange(len(q)), hard] = 0.0
    R = np.zeros((K, K))
    for i in range(K):
        m = hard == i
        if m.any():
            R[i] = share[m].mean(0)
    return R


CENTER = np.full(K, 1 / np.sqrt(K))  # sqrt of the uniform distribution
LRDA = CLASSES_6.index("LRDA")


def fisher_rao_polar(q):
    """(unit tangent direction at uniform, Fisher-Rao radius from uniform) per row."""
    s = np.sqrt(np.clip(q, 0, 1))
    cos = np.clip(s @ CENTER, -1, 1)
    v = s - cos[:, None] * CENTER
    v /= np.linalg.norm(v, axis=1, keepdims=True) + EPS
    return v, 2 * np.arccos(cos)


def scores(y, p, hard):
    Ry, Rp = routing(y, hard), routing(p, hard)
    Cy, Cp = np.corrcoef(y.T), np.corrcoef(p.T)
    hy, hp = entropy(y), entropy(p)
    (vy, ry), (vp, rp) = fisher_rao_polar(y), fisher_rao_polar(p)
    angle = np.degrees(np.arccos(np.clip((vy * vp).sum(1), -1, 1)))
    return {
        "routing_r": pearsonr(Ry[OFF], Rp[OFF])[0],
        "rsa_rho": spearmanr(Cy[TRIU], Cp[TRIU])[0],
        "entropy_rho": spearmanr(hy, hp)[0],
        "entropy_excess": float((hp - hy).mean()),
        "fr_angle_deg": float(angle.mean()),
        "fr_angle_deg_lrda": float(angle[hard == LRDA].mean()),
        "fr_radius_gap": float((rp - ry).mean()),
        "fr_radius_rho": spearmanr(ry, rp)[0],
    }


def main() -> None:
    meta = vote_subset(load_train_meta(), 8)
    y = soft_label_matrix(meta).astype(np.float64)
    hard = y.argmax(1)
    patients = meta["patient_id"].to_numpy()
    votes = meta["total_votes"].to_numpy().astype(int)
    assert y.shape == (39946, 6) and pd.Series(patients).nunique() == 1063

    oof = {k: np.load(paths.RESULTS_DIR / "oof" / f"{v}.npz")["oof"].astype(np.float64) for k, v in MODELS.items()}
    for p in oof.values():
        p /= p.sum(1, keepdims=True)

    rng = np.random.default_rng(0)
    # noise ceiling: an independent panel of the same size drawn from the expert vector
    pvals = y / (y.sum(1, keepdims=True) * (1 + 1e-9))  # float rounding can push sums past 1
    oof["Resampled panel"] = rng.multinomial(votes, pvals) / votes[:, None]

    point = {k: scores(y, p, hard) for k, p in oof.items()}

    uniq, inv = np.unique(patients, return_inverse=True)
    rows_of = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    boots = {k: [] for k in oof}
    for _ in range(N_BOOT):
        idx = np.concatenate([rows_of[g] for g in rng.integers(0, len(uniq), len(uniq))])
        for k, p in oof.items():
            boots[k].append(scores(y[idx], p[idx], hard[idx]))

    out = []
    for k in oof:
        b = pd.DataFrame(boots[k])
        for m, v in point[k].items():
            out.append({"model": k, "metric": m, "value": v, "lo": b[m].quantile(0.025), "hi": b[m].quantile(0.975)})
    diff = pd.DataFrame(boots["MAE"]) - pd.DataFrame(boots["CNN"])
    for m in diff:
        out.append({"model": "MAE-CNN", "metric": m, "value": point["MAE"][m] - point["CNN"][m],
                    "lo": diff[m].quantile(0.025), "hi": diff[m].quantile(0.975)})
    res = pd.DataFrame(out)

    out_dir = paths.RESULTS_DIR / "confusion_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "summary.csv", index=False)
    mats = {"expert": routing(y, hard).tolist(), **{k: routing(p, hard).tolist() for k, p in oof.items()}}
    (out_dir / "routing_matrices.json").write_text(json.dumps({"classes": CLASSES_6, **mats}, indent=1))

    # entropy by expert-agreement bin, for the figure
    agr = y.max(1)
    edges = [0, 0.5, 0.66, 0.85, 1.0001]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (agr >= lo) & (agr < hi)
        r = {"agr_lo": lo, "agr_hi": min(hi, 1.0), "n": int(m.sum()), "expert": entropy(y[m]).mean()}
        r.update({k: entropy(p[m]).mean() for k, p in oof.items()})
        rows.append(r)
    pd.DataFrame(rows).to_csv(out_dir / "entropy_by_agreement.csv", index=False)
    print(res.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
