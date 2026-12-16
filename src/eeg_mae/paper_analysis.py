"""Reproducible Paper 1 analysis from frozen HMS OOF caches.

Run with ``python -m eeg_mae.paper_analysis --step stats`` first. Subsequent steps
are calibration, prior, latent, examples, slices, or all. No model is instantiated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import paths
from .constants import CLASSES_6
from .data import load_train_meta, soft_label_matrix, vote_subset
from .metrics import per_sample_kl, row_entropy
from .paper_stats import (
    _bins, cluster_interval, entropy_by_class, nested_prior, paired_patient_test,
    patient_bootstrap, pick_examples, scale_probs,
)

MODELS = {"MAE": "twostage_mae_mean_v3-8", "CNN": "twostage_cnn_efficientnet_b0_v3-8"}
OUT = paths.RESULTS_DIR / "paper1"
FIGURES = paths.PROJECT_ROOT / "papers" / "figures"
SEED = 20260919


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load_cohort():
    """Verify positional caches against all stored fold KLs; save row IDs separately.

    Legacy NPZs contain no IDs: this checks source-code row ordering and fold score
    fingerprints, rather than pretending an identifier join was possible.
    """
    meta = vote_subset(load_train_meta(), 8)
    y = soft_label_matrix(meta)
    patients = meta.patient_id.to_numpy()
    fold = np.full(len(y), -1, int)
    for f, (tr, va) in enumerate(GroupKFold(5).split(y, groups=patients)):
        assert set(patients[tr]).isdisjoint(patients[va])
        fold[va] = f
    assert len(meta) == 39946 and meta.patient_id.nunique() == 1063
    assert np.array_equal(np.bincount(y.argmax(1)), [596, 7440, 10077, 6230, 5383, 10220])
    predictions, sources = {}, {}
    for model, name in MODELS.items():
        path = paths.RESULTS_DIR / "oof" / f"{name}.npz"
        with np.load(path, allow_pickle=False) as cache:
            p = cache["oof"]
            assert p.shape == y.shape and np.isfinite(p).all() and (p >= 0).all()
            assert np.allclose(p.sum(1), 1, atol=1e-6)
            losses = per_sample_kl(y, p)
            scores = [float(losses[fold == f].mean()) for f in range(5)]
            assert np.allclose(scores, cache["fold_kls"], atol=1e-7, rtol=0)
            assert np.isclose(losses.mean(), cache["kl_overall"], atol=1e-7, rtol=0)
        predictions[model] = p
        sources[model] = {"path": str(path.resolve()), "sha256": sha256(path), "fold_kl": scores}
    source_csv = paths.LOCAL_BASE / "train.csv"
    if not source_csv.exists():
        source_csv = paths.TRAIN_CSV
    write_json("provenance", {
        "label_source": str(source_csv), "label_sha256": sha256(source_csv),
        "caches": sources, "n_windows": len(y), "n_patients": len(np.unique(patients)),
        "n_eegs": int(meta.eeg_id.nunique()), "seed": SEED,
        "alignment": "Legacy positional caches: vote_subset(train.csv,8) order; all fold KLs verified at 1e-7",
        "scope": "Supervised patient-held-out OOF; shared in-domain SSL pretraining is transductive",
    })
    manifest = meta[["label_id", "patient_id", "eeg_id", "spectrogram_id",
                     "spectrogram_label_offset_seconds", "total_votes", "max_vote_fraction"]].copy()
    manifest.insert(0, "oof_row", np.arange(len(y)))
    manifest["fold"] = fold
    manifest["hard_class"] = np.array(CLASSES_6)[y.argmax(1)]
    manifest["tied_argmax"] = (y == y.max(1, keepdims=True)).sum(1) > 1
    manifest.to_csv(OUT / "row_manifest.csv", index=False)
    return meta, y, predictions, fold


def run_stats(cohort, n_boot=10000):
    meta, y, preds, fold = cohort
    hard, patients = y.argmax(1), meta.patient_id.to_numpy()
    losses = {name: per_sample_kl(y, p) for name, p in preds.items()}
    rows = []
    # Same seed means paired resamples within each slice for both models and difference.
    for name, loss in {**losses, "CNN-minus-MAE": losses["CNN"] - losses["MAE"]}.items():
        for cls, (mean, lo, hi) in patient_bootstrap(loss, patients, hard, n_boot=n_boot, seed=SEED).items():
            mask = np.ones(len(y), bool) if cls == "overall" else hard == CLASSES_6.index(cls)
            rows.append({"model": name, "class": cls, "n_windows": int(mask.sum()),
                         "n_patients": len(np.unique(patients[mask])), "kl": mean,
                         "lo": lo, "hi": hi, "n_boot": n_boot})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "clustered_kl.csv", index=False)
    mask = hard == 3
    counts = pd.Series(patients[mask]).value_counts()
    top = int(counts.index[0])
    keep = patients != top
    pair = paired_patient_test(losses["MAE"], losses["CNN"], patients, mask, n_boot=n_boot)
    pair_drop = paired_patient_test(losses["MAE"], losses["CNN"], patients, mask & keep, n_boot=n_boot)
    write_json("lrda_paired", {"full": pair, "drop_top": pair_drop,
                               "top_patient": top, "top_lrda_windows": int(counts.iloc[0]),
                               "top_lrda_share": float(counts.iloc[0] / mask.sum()),
                               "difference_direction": "CNN minus MAE; positive favors MAE"})
    patient_means = pd.DataFrame({"patient_id": patients[mask], "MAE": losses["MAE"][mask],
                                 "CNN": losses["CNN"][mask]}).groupby("patient_id").agg(["mean", "size"])
    patient_means.to_csv(OUT / "lrda_patient_means.csv")
    strict = (y == y.max(1, keepdims=True)).sum(1) == 1
    sensitivity = []
    for subset, eligible in (("drop_top_lrda_patient", keep), ("exclude_argmax_ties", strict)):
        for name, loss in {**losses, "CNN-minus-MAE": losses["CNN"] - losses["MAE"]}.items():
            for cls, (mean, lo, hi) in patient_bootstrap(loss[eligible], patients[eligible], hard[eligible], n_boot=n_boot).items():
                m = eligible & (np.ones(len(y), bool) if cls == "overall" else hard == CLASSES_6.index(cls))
                sensitivity.append({"subset": subset, "model": name, "class": cls,
                                    "n_windows": int(m.sum()), "n_patients": len(np.unique(patients[m])),
                                    "kl": mean, "lo": lo, "hi": hi})
    pd.DataFrame(sensitivity).to_csv(OUT / "sensitivity.csv", index=False)
    family = np.isin(hard, [1, 2, 3, 4])
    write_json("cohort_summary", {
        "n_ties": int((~strict).sum()), "hard_counts": dict(zip(CLASSES_6, np.bincount(hard).tolist())),
        "patients_by_class": {c: len(np.unique(patients[hard == i])) for i, c in enumerate(CLASSES_6)},
        "rpp_family_kl": {name: float(loss[family].mean()) for name, loss in losses.items()},
        "n_boot": n_boot,
    })
    print(table.to_string(index=False))
    print(json.dumps(pair, indent=2))
    return table


def run_calibration(cohort, n_boot=10000):
    meta, y, preds, _ = cohort
    patients, hard = meta.patient_id.to_numpy(), y.argmax(1)
    rows, entropy_rows, mass_rows, agreement_rows = [], [], [], []
    for name, p in preds.items():
        entropy_rows.append(entropy_by_class(y, p).assign(model=name))
        for population, include in (("all", np.ones(len(y), bool)), ("LRDA", hard == 3)):
            # A target-conditioned diagnostic and a conventional prediction-binned
            # reliability curve are both saved, so their meanings cannot be confused.
            for binning, x, response in (("expert", y[:, 3], p[:, 3]), ("prediction", p[:, 3], y[:, 3]),
                                          ("entropy", row_entropy(y), row_entropy(p))):
                edges = np.linspace(0, np.log(6) if binning == "entropy" else 1, 11)
                for lo, hi, mask in _bins(x, edges):
                    m = mask & include
                    if not m.any():
                        continue
                    mean, lower, upper = cluster_interval(response[m], patients[m], n_boot=n_boot)
                    rows.append({"model": name, "population": population, "binning": binning,
                                 "bin_lo": lo, "bin_hi": hi, "n_windows": int(m.sum()),
                                 "n_patients": len(np.unique(patients[m])), "x": float(x[m].mean()),
                                 "response": mean, "lo": lower, "hi": upper})
        for cls_i, cls in enumerate(CLASSES_6):
            m = hard == cls_i
            for j, target in enumerate(CLASSES_6):
                mass_rows.append({"model": name, "hard_class": cls, "probability_class": target,
                                  "expert": float(y[m, j].mean()), "predicted": float(p[m, j].mean())})
        for group, m in (("mixed", (hard == 3) & (meta.max_vote_fraction.to_numpy() < .66)),
                         ("high", (hard == 3) & (meta.max_vote_fraction.to_numpy() >= .66))):
            loss = per_sample_kl(y, p)
            estimate, lo, hi = cluster_interval(loss[m], patients[m], n_boot=n_boot)
            agreement_rows.append({"model": name, "agreement": group, "n_windows": int(m.sum()),
                                   "n_patients": len(np.unique(patients[m])), "kl": estimate, "lo": lo, "hi": hi,
                                   "target_lrda": float(y[m, 3].mean()), "pred_lrda": float(p[m, 3].mean()),
                                   "target_other": float(y[m, 5].mean()), "pred_other": float(p[m, 5].mean()),
                                   "target_entropy": float(row_entropy(y)[m].mean()),
                                   "pred_entropy": float(row_entropy(p)[m].mean())})
    pd.DataFrame(rows).to_csv(OUT / "calibration_bins.csv", index=False)
    pd.concat(entropy_rows).to_csv(OUT / "entropy_by_class.csv", index=False)
    pd.DataFrame(mass_rows).to_csv(OUT / "probability_mass.csv", index=False)
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(OUT / "lrda_agreement.csv", index=False)
    from .paper_figures import calibration_figure
    calibration_figure()
    print(agreement.to_string(index=False))
    return agreement


def run_prior(cohort, n_boot=10000):
    meta, y, preds, folds = cohort
    # Fixed coarse multiplicative grid includes identity; no held-out fold tuning.
    grid = {5: np.array([.25, .35, .5, .75, 1., 1.5, 2.]),
            3: np.array([.5, .75, 1., 1.5, 2., 3., 4.])}
    p = preds["MAE"]
    adjusted, scales = nested_prior(p, y, folds, grid)
    original, corrected = per_sample_kl(y, p), per_sample_kl(y, adjusted)
    fold_rows = []
    for f, scale in zip(np.unique(folds), scales, strict=True):
        held = folds == f
        fitted_loss = per_sample_kl(y[~held], scale_probs(p[~held], scale))
        fold_rows.append({"held_out_fold": int(f), "n_test": int(held.sum()),
                          "other_scale": scale[5], "lrda_scale": scale[3],
                          "fit_kl": float(fitted_loss.mean()), "test_original_kl": float(original[held].mean()),
                          "test_corrected_kl": float(corrected[held].mean())})
    pd.DataFrame(fold_rows).to_csv(OUT / "prior_folds.csv", index=False)
    rows = []
    for name, loss in (("original", original), ("cross_fitted", corrected), ("corrected-minus-original", corrected-original)):
        for cls, (mean, lo, hi) in patient_bootstrap(loss, meta.patient_id, y.argmax(1), n_boot=n_boot).items():
            rows.append({"method": name, "class": cls, "kl": mean, "lo": lo, "hi": hi})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "prior_kl.csv", index=False)
    # Keep corrected arrays next to the small local analysis outputs; never overwrite a champion NPZ.
    np.savez_compressed(OUT / "prior_cross_fitted.npz", oof=adjusted, folds=folds, label_id=meta.label_id.to_numpy())
    lrda = y.argmax(1) == 3
    write_json("prior_protocol", {
        "grid": {str(k): v.tolist() for k, v in grid.items()},
        "method": "Fit two probability multipliers by window-mean KL on four OOF folds; apply to fifth",
        "caveat": "Calibrator-only cross-fitting. Other-fold encoders trained on outer-fold patients; not fully nested generalization",
        "interval_scope": "Fixed corrected OOF predictions; calibrator selection not rerun in bootstrap",
        "lrda_mean_before": p[lrda].mean(0).tolist(), "lrda_mean_after": adjusted[lrda].mean(0).tolist(),
        "lrda_recall_before": float((p[lrda].argmax(1) == 3).mean()),
        "lrda_recall_after": float((adjusted[lrda].argmax(1) == 3).mean()),
    })
    from .paper_figures import prior_figure
    prior_figure()
    print(pd.DataFrame(fold_rows).to_string(index=False))
    print(table.to_string(index=False))
    return table


def run_latent(cohort, n_boot=10000):
    from .data import label_subset
    from .paper_figures import latent_figure

    path = paths.RESULTS_DIR / "exp7_latent_embedding.npz"
    with np.load(path, allow_pickle=False) as z:
        xy, hard, conf = z["umap"], z["hard"], z["conf"]
    probe = label_subset(load_train_meta(), high_agreement_only=True)
    labels = soft_label_matrix(probe)
    assert xy.shape == (len(probe), 2) and np.isfinite(xy).all()
    assert np.array_equal(hard, labels.argmax(1)) and np.allclose(conf, labels.max(1))
    write_json("latent_provenance", {
        "source": str(path), "sha256": sha256(path), "n": len(probe),
        "n_patients": int(probe.patient_id.nunique()), "pooling": "cls",
        "encoder": "Shared pretrained d256_h8 ep90, before supervised two-stage fine-tuning",
        "cohort": "max vote fraction >=0.66, first qualifying row per spectrogram; not >=8-vote OOF",
        "hard_counts": dict(zip(CLASSES_6, np.bincount(hard, minlength=6).tolist())),
        "alpha": "Exact maximum expert vote fraction", "projection": "Existing UMAP coordinates; not refitted",
    })
    latent_figure(xy, hard, conf)
    return pd.read_json(OUT / "latent_provenance.json", typ="series")


def run_examples(cohort, n_boot=10000):
    from .cache import MemmapSpecCache, _key
    from .constants import REGION_NAMES
    from .paper_figures import examples_figure

    meta, y, preds, folds = cohort
    selected = pick_examples(y, preds["MAE"], preds["CNN"], meta.max_vote_fraction,
                             strict_laterality=True)
    cache = MemmapSpecCache()
    records, specs = [], []
    for category, i in selected.items():
        row = meta.iloc[i]
        sid, offset = int(row.spectrogram_id), float(row.spectrogram_label_offset_seconds)
        key = _key(sid, offset)
        if key not in cache.key_to_shard:
            raise FileNotFoundError(f"Example {category}: {key} not in local spectrogram cache")
        spec = cache(sid, offset_seconds=offset)
        if not np.isfinite(spec).all() or np.all(spec == 0):
            raise ValueError(f"Invalid cached spectrogram: {key}")
        delta = spec[:, :18].mean(axis=(1, 2))
        records.append({"category": category, "oof_row": i, "label_id": int(row.label_id),
                        "patient_id": int(row.patient_id), "spectrogram_id": sid, "offset_seconds": offset,
                        "fold": int(folds[i]), "total_votes": int(row.total_votes),
                        "expert": y[i].tolist(), "MAE": preds["MAE"][i].tolist(), "CNN": preds["CNN"][i].tolist(),
                        "mae_kl": float(per_sample_kl(y[i:i+1], preds["MAE"][i:i+1])[0]),
                        "cnn_kl": float(per_sample_kl(y[i:i+1], preds["CNN"][i:i+1])[0]),
                        "delta_region_means": dict(zip(REGION_NAMES, delta.tolist())),
                        "delta_left_minus_right": float(delta[[0, 2]].mean() - delta[[1, 3]].mean()),
                        "tensor_sha256": hashlib.sha256(spec.tobytes()).hexdigest()})
        specs.append(spec)
    assert cache.misses == 0
    write_json("examples", {"selection": "Agreement >=0.66; maximum KL advantage for MAE-LRDA/CNN-seizure; maximum Other excess for dump. Extreme illustrative examples, not representative or independently adjudicated.",
                            "region_order": list(REGION_NAMES), "examples": records})
    examples_figure(specs, records)
    print(json.dumps(records, indent=2))
    return records


def run_slices(cohort, n_boot=10000):
    from .paper_figures import slices_figure

    meta, y, preds, folds = cohort
    hard, patients = y.argmax(1), meta.patient_id.to_numpy()
    rows = []
    for variable, x, edges in (
        ("votes", meta.total_votes.to_numpy(), [8, 10, 15, 20, max(21, int(meta.total_votes.max()) + 1)]),
        ("agreement", meta.max_vote_fraction.to_numpy(), [0, .5, .66, .8, 1.]),
    ):
        for cls in ["overall", *CLASSES_6]:
            include = np.ones(len(y), bool) if cls == "overall" else hard == CLASSES_6.index(cls)
            for lo, hi, m0 in _bins(x, edges):
                m = m0 & include
                if not m.any():
                    continue
                for name, p in preds.items():
                    loss = per_sample_kl(y, p)
                    mean, lower, upper = cluster_interval(loss[m], patients[m], n_boot=n_boot)
                    rows.append({"variable": variable, "class": cls, "model": name,
                                 "bin_lo": lo, "bin_hi": hi, "n_windows": int(m.sum()),
                                 "n_patients": len(np.unique(patients[m])), "kl": mean,
                                 "lo": lower, "hi": upper, "mean_votes": float(meta.total_votes.to_numpy()[m].mean()),
                                 "mean_agreement": float(meta.max_vote_fraction.to_numpy()[m].mean())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "vote_agreement_slices.csv", index=False)
    slices_figure()
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["stats", "calibration", "prior", "latent", "examples", "slices", "all"], default="all")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()
    cohort = load_cohort()
    if args.step in ("stats", "all"):
        run_stats(cohort, args.n_boot)
    for step in ("calibration", "prior", "latent", "examples", "slices"):
        if args.step in (step, "all"):
            globals()[f"run_{step}"](cohort, args.n_boot)


if __name__ == "__main__":
    main()
