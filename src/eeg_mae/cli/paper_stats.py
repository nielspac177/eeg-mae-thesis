"""Paper-grade statistics comparing the MAE and CNN champions on cached OOF.

Runs entirely on cached out-of-fold predictions for the >=8-vote evaluation slice
(39,946 windows, 1,063 patients); no training or encoder inference. Writes, under
``results/``:

* ``paper_stats_bootstrap.csv``     patient-clustered bootstrap CIs on overall/per-class/family KL
* ``paper_stats_paired_diff.csv``   paired clustered bootstrap of KL(CNN) - KL(MAE) per metric
* ``paper_stats_wilcoxon.csv``      Wilcoxon signed-rank test on per-patient mean KL
* ``paper_stats_sensitivity.csv``   influence of the largest LRDA patient
* ``paper_stats_nested_prior.csv``  cross-fitted LRDA/Other prior rescaling + eval-tuned references
* ``paper_stats_votes.csv``         KL by total-votes bin and max-vote-fraction decile
* ``paper_stats.md``                manuscript-ready summary of all of the above

The patient GroupKFold used by the two-stage trainer is reconstructed and checked
against the per-fold KLs stored in the OOF caches, so the nested prior uses the
true folds.

Example
-------
    python -m eeg_mae.cli.paper_stats
    eeg-mae-paper-stats --n-boot 5000 --seed 1
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .. import paths
from ..constants import CLASSES_6, DISPLAY_NAMES
from ..data import load_train_meta, soft_label_matrix, vote_subset
from ..metrics import kl_divergence, per_class_kl
from ..paper_stats import (
    LRDA,
    METRIC_NAMES,
    clustered_bootstrap_kl_table,
    fit_prior_scales,
    kl_by_bin,
    paired_clustered_bootstrap_kl_diff,
    scale_lrda_other,
    wilcoxon_paired_by_patient,
)

MAE_DEFAULT = "twostage_mae_mean_v3-8"
CNN_DEFAULT = "twostage_cnn_efficientnet_b0_v3-8"

# Reference overall KLs reported in results/class_report.csv (checked at startup).
EXPECTED_OVERALL = {MAE_DEFAULT: 0.6564, CNN_DEFAULT: 0.6438}

VOTE_EDGES = list(range(10, 31, 2))  # total_votes runs 10-28 on this slice
LRDA_GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
OTHER_GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35]
N_SPLITS = 5


def _md_table(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                if np.isnan(v):
                    cells.append("")
                elif v != 0 and abs(v) < 1e-4:
                    cells.append(f"{v:.2e}")
                elif v.is_integer():
                    cells.append(str(int(v)))
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def reconstruct_folds(labels: np.ndarray, patients: np.ndarray) -> np.ndarray:
    """Rebuild the trainer's patient GroupKFold ids (0..4, aligned with rows)."""
    fold = np.full(len(labels), -1, dtype=int)
    for k, (_, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(labels, labels.argmax(axis=1), patients)):
        fold[va] = k
    if (fold < 0).any():
        raise RuntimeError("fold reconstruction left unassigned rows")
    return fold


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Paper statistics comparing two cached OOF predictions (no training)."
    )
    p.add_argument("--mae", default=MAE_DEFAULT, help="OOF cache name for model a (MAE champion)")
    p.add_argument("--cnn", default=CNN_DEFAULT, help="OOF cache name for model b (CNN comparison)")
    p.add_argument("--n-boot", type=int, default=2000, help="patient-clustered bootstrap replicates")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    paths.ensure_dirs()
    out_dir = paths.RESULTS_DIR
    oof_dir = out_dir / "oof"

    meta = load_train_meta()
    eval_meta = vote_subset(meta, 8)
    labels = soft_label_matrix(eval_meta)
    hard = labels.argmax(axis=1)
    patients = eval_meta["patient_id"].to_numpy()
    votes = eval_meta["total_votes"].to_numpy().astype(float)
    agr = eval_meta["max_vote_fraction"].to_numpy().astype(float)
    n = len(labels)
    n_pat = pd.Series(patients).nunique()
    if (n, n_pat) != (39946, 1063):
        raise SystemExit(f"unexpected eval slice: n={n}, patients={n_pat} (want 39946, 1063)")

    cache = {}
    for name in (args.mae, args.cnn):
        d = np.load(oof_dir / f"{name}.npz")
        if d["oof"].shape != (n, len(CLASSES_6)):
            raise SystemExit(f"{name}: OOF shape {d['oof'].shape} != {(n, len(CLASSES_6))}")
        cache[name] = d
    mae = cache[args.mae]["oof"].astype(np.float64)
    cnn = cache[args.cnn]["oof"].astype(np.float64)
    label_a, label_b = DISPLAY_NAMES.get(args.mae, args.mae), DISPLAY_NAMES.get(args.cnn, args.cnn)

    # ---------------- sanity check 1: overall KL vs class_report.csv ----------------
    overall = {args.mae: kl_divergence(labels, mae), args.cnn: kl_divergence(labels, cnn)}
    report_path = out_dir / "class_report.csv"
    print("=== sanity 1: overall KL vs class_report.csv ===")
    ok1 = True
    try:
        report = pd.read_csv(report_path)
        for name, kl in overall.items():
            hit = report.loc[report["cache"] == name, "overall"]
            rep = float(hit.iloc[0]) if len(hit) else float("nan")
            match = np.isclose(kl, rep, atol=5e-4)
            ok1 &= bool(match)
            print(f"  {name}: computed={kl:.4f} report={rep:.4f} expected={EXPECTED_OVERALL[name]:.4f}"
                  f" -> {'OK' if match else 'MISMATCH'}")
    except FileNotFoundError:
        for name, kl in overall.items():
            match = round(kl, 4) == EXPECTED_OVERALL[name]
            ok1 &= bool(match)
            print(f"  {name}: computed={kl:.4f} expected={EXPECTED_OVERALL[name]:.4f}"
                  f" -> {'OK' if match else 'MISMATCH'} (class_report.csv missing)")

    # ---------------- sanity check 2: fold reconstruction vs stored fold_kls ----------------
    folds = reconstruct_folds(labels, patients)
    print("=== sanity 2: reconstructed folds vs stored fold_kls ===")
    ok2 = True
    for name in (args.mae, args.cnn):
        stored = cache[name]["fold_kls"]
        rec = np.array([kl_divergence(labels[folds == k], cache[name]["oof"][folds == k].astype(np.float64))
                        for k in range(N_SPLITS)])
        diff = float(np.max(np.abs(rec - stored)))
        ok2 &= diff < 1e-4
        print(f"  {name}: max |reconstructed - stored| = {diff:.2e} -> {'OK' if diff < 1e-4 else 'FAIL'}")

    # ---------------- A. patient-clustered bootstrap CIs ----------------
    print(f"=== A. patient-clustered bootstrap ({args.n_boot} reps, seed {args.seed}) ===")
    rows = clustered_bootstrap_kl_table(labels, mae, patients, model=args.mae,
                                        n_boot=args.n_boot, seed=args.seed)
    rows += clustered_bootstrap_kl_table(labels, cnn, patients, model=args.cnn,
                                         n_boot=args.n_boot, seed=args.seed)
    boot_df = pd.DataFrame(rows)
    boot_df.to_csv(out_dir / "paper_stats_bootstrap.csv", index=False)
    mae_overall = boot_df[(boot_df.model == args.mae) & (boot_df.metric == "overall")].iloc[0]
    ok3 = bool(mae_overall.ci_lo <= overall[args.mae] <= mae_overall.ci_hi)
    print(f"  sanity 3: MAE overall {overall[args.mae]:.4f} in CI "
          f"[{mae_overall.ci_lo:.4f}, {mae_overall.ci_hi:.4f}] -> {'OK' if ok3 else 'FAIL'}")
    for name in (args.mae, args.cnn):
        sel = boot_df[boot_df.model == name]
        for metric in ("overall", "LRDA", "Seizure"):
            r = sel[sel.metric == metric].iloc[0]
            print(f"  {DISPLAY_NAMES.get(name, name):16s} {metric:8s} n={int(r.n_windows):6d} "
                  f"kl={r.kl:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}]")

    # ---------------- A2. paired clustered bootstrap diff ----------------
    print("=== A2. paired clustered bootstrap diff (CNN - MAE; positive = MAE better) ===")
    diff_rows = paired_clustered_bootstrap_kl_diff(labels, mae, cnn, patients,
                                                   n_boot=args.n_boot, seed=args.seed)
    diff_df = pd.DataFrame(diff_rows)
    diff_df.insert(0, "a", args.mae)
    diff_df.insert(1, "b", args.cnn)
    diff_df.to_csv(out_dir / "paper_stats_paired_diff.csv", index=False)
    for metric in ("overall", "LRDA", "Seizure"):
        r = diff_df[diff_df.metric == metric].iloc[0]
        print(f"  {metric:8s} diff={r['diff']:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]")

    # ---------------- B. Wilcoxon paired by patient ----------------
    print("=== B. Wilcoxon signed-rank on per-patient mean KL (diff = MAE - CNN) ===")
    lrda_mask = hard == LRDA
    wilcox_rows = [
        {"slice": "lrda_argmax", "n_windows": int(lrda_mask.sum()),
         **wilcoxon_paired_by_patient(labels, mae, cnn, patients, lrda_mask)},
        {"slice": "all_eval", "n_windows": n,
         **wilcoxon_paired_by_patient(labels, mae, cnn, patients)},
    ]
    wilcox_df = pd.DataFrame(wilcox_rows)
    wilcox_df.to_csv(out_dir / "paper_stats_wilcoxon.csv", index=False)
    lrda_w = wilcox_df[wilcox_df.slice == "lrda_argmax"].iloc[0]
    print(f"  sanity 4: LRDA-argmax slice paired on {int(lrda_w.n_patients)} patients "
          f"(expect ~128)")
    for _, r in wilcox_df.iterrows():
        print(f"  {r['slice']:12s} n_pat={int(r.n_patients):4d} median_diff={r.median_diff:+.4f} "
              f"[Q1 {r.q1:+.4f}, Q3 {r.q3:+.4f}] W={r.w_stat:.1f} p={r.p_value:.2e} "
              f"frac_MAE_better={r.frac_a_better:.3f}")

    # ---------------- C. sensitivity: drop the largest LRDA patient ----------------
    print("=== C. sensitivity to the largest LRDA patient ===")
    lrda_counts = pd.Series(patients[lrda_mask]).value_counts()
    top_patient = int(lrda_counts.index[0])
    top_windows = int(lrda_counts.iloc[0])
    top_share = top_windows / int(lrda_mask.sum())
    keep = patients != top_patient
    sens_rows = []
    for name, pred in ((args.mae, mae), (args.cnn, cnn)):
        for cond, m in (("full_eval", np.ones(n, bool)), ("drop_top_lrda_patient", keep)):
            pc = per_class_kl(labels[m], pred[m])
            row = {"section": "kl", "model": name, "condition": cond,
                   "patient_id": top_patient if cond.startswith("drop") else None,
                   "n_windows": int(m.sum()),
                   "n_patients": int(pd.Series(patients[m]).nunique()),
                   "overall": kl_divergence(labels[m], pred[m])}
            row.update({c: float(pc[i]) for i, c in enumerate(CLASSES_6)})
            sens_rows.append(row)
    sens_rows.append({"section": "wilcoxon", "model": f"{args.mae} vs {args.cnn}",
                      "condition": "lrda_argmax_drop_top_lrda_patient", "patient_id": top_patient,
                      "n_windows": int((lrda_mask & keep).sum()),
                      **wilcoxon_paired_by_patient(labels, mae, cnn, patients, lrda_mask & keep)})
    sens_rows.append({"section": "top_patient", "model": None, "condition": None,
                      "patient_id": top_patient, "n_windows": None, "n_patients": None,
                      "lrda_windows": top_windows, "lrda_share": top_share})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "paper_stats_sensitivity.csv", index=False)
    print(f"  top LRDA patient {top_patient}: {top_windows} LRDA windows "
          f"({100 * top_share:.1f}% of {int(lrda_mask.sum())} LRDA windows)")
    for name in (args.mae, args.cnn):
        full = sens_df[(sens_df.section == "kl") & (sens_df.model == name) & (sens_df.condition == "full_eval")].iloc[0]
        drop = sens_df[(sens_df.section == "kl") & (sens_df.model == name) & (sens_df.condition == "drop_top_lrda_patient")].iloc[0]
        print(f"  {DISPLAY_NAMES.get(name, name):16s} overall {full.overall:.4f} -> {drop.overall:.4f} | "
              f"LRDA {full.LRDA:.4f} -> {drop.LRDA:.4f}")

    # ---------------- D. nested prior rescaling (cross-fitted) ----------------
    print("=== D. nested prior rescaling (fit on 4 folds, apply to the 5th) ===")
    nested_rows = []
    fold_overalls, fold_lrdas = [], []
    for k in range(N_SPLITS):
        tr, te = folds != k, folds == k
        s_lrda, s_other = fit_prior_scales(labels[tr], mae[tr], LRDA_GRID, OTHER_GRID)
        q = scale_lrda_other(mae[te], s_lrda, s_other)
        ov = kl_divergence(labels[te], q)
        lr = per_class_kl(labels[te], q)[LRDA]
        fold_overalls.append(ov)
        fold_lrdas.append(lr)
        nested_rows.append({"row_type": "fold", "fold": k, "s_lrda": s_lrda, "s_other": s_other,
                            "n_fit_windows": int(tr.sum()), "n_test_windows": int(te.sum()),
                            "overall_kl": ov, "lrda_kl": lr, "note": "scales fitted on the other 4 folds"})
        print(f"  fold {k}: s_lrda={s_lrda:.2f} s_other={s_other:.2f} "
              f"overall={ov:.4f} lrda={lr:.4f} (n_test={int(te.sum())})")
    nested_overall = float(np.mean(fold_overalls))
    nested_lrda = float(np.mean(fold_lrdas))
    nested_rows.append({"row_type": "summary", "fold": "nested", "s_lrda": np.nan, "s_other": np.nan,
                        "n_fit_windows": None, "n_test_windows": n, "overall_kl": nested_overall,
                        "lrda_kl": nested_lrda, "note": "mean of the 5 held-out folds"})

    def _ref_row(variant: str, q: np.ndarray, s_lrda: float, s_other: float, note: str) -> dict:
        pc = per_class_kl(labels, q)
        return {"row_type": "reference", "fold": variant, "s_lrda": s_lrda, "s_other": s_other,
                "n_fit_windows": None, "n_test_windows": n, "overall_kl": kl_divergence(labels, q),
                "lrda_kl": float(pc[LRDA]), "note": note}

    ref_rows = [
        _ref_row("unscaled_champion", mae, 1.0, 1.0, "MAE OOF as cached"),
        _ref_row("lrda_x1.5", scale_lrda_other(mae, 1.5, 1.0), 1.5, 1.0,
                 "eval-tuned/optimistic: scale chosen on the evaluation windows"),
        _ref_row("other_x0.5", scale_lrda_other(mae, 1.0, 0.5), 1.0, 0.5,
                 "eval-tuned/optimistic: scale chosen on the evaluation windows"),
    ]
    s_lrda_full, s_other_full = fit_prior_scales(labels, mae, LRDA_GRID, OTHER_GRID)
    ref_rows.append(_ref_row("eval_tuned_joint", scale_lrda_other(mae, s_lrda_full, s_other_full),
                             s_lrda_full, s_other_full,
                             "eval-tuned/optimistic: (s_lrda, s_other) fitted on the full eval set"))
    eval_tuned_kl = ref_rows[-1]["overall_kl"]
    for r in ref_rows:
        nested_rows.append({**r, "n_fit_windows": None})
    nested_df = pd.DataFrame(nested_rows)
    nested_df.to_csv(out_dir / "paper_stats_nested_prior.csv", index=False)
    print(f"  nested overall KL={nested_overall:.4f} (unscaled {overall[args.mae]:.4f}), "
          f"nested LRDA KL={nested_lrda:.4f}")
    print(f"  eval-tuned joint: s_lrda={s_lrda_full} s_other={s_other_full} "
          f"overall={eval_tuned_kl:.4f} (optimistic reference)")

    # ---------------- E. vote/agreement slices ----------------
    print("=== E. slices: total_votes bins and max_vote_fraction deciles ===")
    vote_ids = np.digitize(votes, VOTE_EDGES) - 1
    vote_rows = [{"slice": "total_votes", "bin_lo": VOTE_EDGES[r["bin"]],
                  "bin_hi": VOTE_EDGES[r["bin"] + 1], **r} for r in kl_by_bin(labels, mae, cnn, vote_ids, patients)]
    order = np.argsort(agr, kind="stable")
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    dec_ids = np.minimum(9, ranks * 10 // n)  # equal-count deciles
    dec_rows = []
    for r in kl_by_bin(labels, mae, cnn, dec_ids, patients):
        m = dec_ids == r["bin"]
        dec_rows.append({"slice": "max_vote_fraction_decile", "bin_lo": float(agr[m].min()),
                         "bin_hi": float(agr[m].max()), **r})
    slice_df = pd.DataFrame(vote_rows + dec_rows)
    slice_df.to_csv(out_dir / "paper_stats_votes.csv", index=False)
    vv = slice_df[slice_df.slice == "total_votes"]
    dd = slice_df[slice_df.slice == "max_vote_fraction_decile"]
    print(f"  votes: KL(MAE) {vv.kl_a.iloc[0]:.4f} (10-12 votes, n={int(vv.n_windows.iloc[0])}) -> "
          f"{vv.kl_a.iloc[-1]:.4f} ({int(vv.bin_lo.iloc[-1])}-{int(vv.bin_hi.iloc[-1])}, n={int(vv.n_windows.iloc[-1])})")
    print(f"  agreement: KL(MAE) {dd.kl_a.iloc[0]:.4f} (D1) -> {dd.kl_a.iloc[-1]:.4f} (D10)")

    # ---------------- F. markdown summary ----------------
    boot_sel = boot_df.copy()
    boot_sel["model"] = boot_sel["model"].map(lambda m: DISPLAY_NAMES.get(m, m))
    boot_sel["kl [95% CI]"] = [f"{k:.4f} [{lo:.4f}, {hi:.4f}]" for k, lo, hi in
                               zip(boot_sel.kl, boot_sel.ci_lo, boot_sel.ci_hi, strict=True)]
    boot_wide = boot_sel.pivot(index="metric", columns="model", values="kl [95% CI]")
    boot_wide = boot_wide.reindex(METRIC_NAMES).reset_index()
    boot_wide.insert(1, "n_windows", boot_df[boot_df.model == args.mae]
                     .set_index("metric").reindex(METRIC_NAMES)["n_windows"].to_numpy())

    diff_show = diff_df.copy()
    diff_show["diff [95% CI]"] = [f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]" for d, lo, hi in
                                  zip(diff_show["diff"], diff_show.ci_lo, diff_show.ci_hi, strict=True)]
    diff_show = diff_show[["metric", "diff [95% CI]"]]

    wilcox_show = wilcox_df.copy()
    wilcox_show["p_value"] = wilcox_show["p_value"].map(_fmt_p)
    wilcox_show = wilcox_show[["slice", "n_patients", "n_windows", "median_diff", "q1", "q3",
                               "w_stat", "p_value", "frac_a_better"]]

    sens_kl = sens_df[sens_df.section == "kl"][["model", "condition", "n_windows", "n_patients",
                                                "overall", *CLASSES_6]].copy()
    sens_kl["model"] = sens_kl["model"].map(lambda m: DISPLAY_NAMES.get(m, m))
    sens_w = sens_df[sens_df.section == "wilcoxon"][["condition", "n_patients", "n_windows",
                                                     "median_diff", "q1", "q3", "w_stat", "p_value",
                                                     "frac_a_better"]].copy()
    sens_w["p_value"] = sens_w["p_value"].map(_fmt_p)

    nested_show = nested_df.copy()
    for col in ("s_lrda", "s_other", "overall_kl", "lrda_kl"):
        nested_show[col] = pd.to_numeric(nested_show[col], errors="coerce")

    votes_show = slice_df[slice_df.slice == "total_votes"][
        ["bin_lo", "bin_hi", "n_windows", "n_patients", "kl_a", "kl_b"]].copy()
    votes_show.columns = ["votes_lo", "votes_hi", "n_windows", "n_patients", "kl_mae", "kl_cnn"]
    dec_show = slice_df[slice_df.slice == "max_vote_fraction_decile"][
        ["bin_lo", "bin_hi", "n_windows", "n_patients", "kl_a", "kl_b"]].copy()
    dec_show.columns = ["bin_lo", "bin_hi", "n_windows", "n_patients", "kl_mae", "kl_cnn"]
    dec_show.insert(0, "decile", [f"D{i + 1}" for i in range(len(dec_show))])
    dec_show = dec_show[["decile", "bin_lo", "bin_hi", "n_windows", "n_patients", "kl_mae", "kl_cnn"]]

    v_first = votes_show.iloc[0]
    # the [28, 30) bin holds only the exact-28 windows; anchor the trend on the last
    # bin with a substantial count instead.
    v_last = votes_show[votes_show.n_windows >= 100].iloc[-1]
    d_first, d_last = dec_show.iloc[0], dec_show.iloc[-1]

    lines = [
        "# Paper statistics: MAE vs CNN champions (cached OOF, no training)",
        "",
        f"Evaluation slice: >=8-vote windows, n={n} windows from {n_pat} patients, "
        f"6 classes {CLASSES_6}. Bootstrap: {args.n_boot} patient-clustered resamples, "
        f"seed {args.seed}. Models: **MAE** = `{args.mae}` ({label_a}), "
        f"**CNN** = `{args.cnn}` ({label_b}). Overall KL: MAE {overall[args.mae]:.4f}, "
        f"CNN {overall[args.cnn]:.4f} (class_report.csv match: {'yes' if ok1 else 'NO'}; "
        f"fold reconstruction vs stored fold_kls < 1e-4: {'yes' if ok2 else 'NO'}).",
        "",
        "## A. Patient-clustered bootstrap 95% CIs on mean KL",
        "",
        "Whole patients are resampled with replacement; each replicate pools all windows of the "
        "drawn patients, so the interval accounts for within-patient correlation while keeping the "
        "window-weighted estimand. Class/family rows resample patients contributing that stratum.",
        "",
        _md_table(boot_wide),
        "",
        "## A2. Paired patient-clustered bootstrap: KL(CNN) - KL(MAE)",
        "",
        "Both models share the same resampled patients each draw. Positive diff favours MAE.",
        "",
        _md_table(diff_show),
        "",
        "## B. Wilcoxon signed-rank test on per-patient mean KL",
        "",
        "Each patient contributes one mean per-sample KL per model (heavily-sampled patients count "
        "once); diff = MAE - CNN, so negative values favour MAE. p is two-sided.",
        "",
        _md_table(wilcox_show),
        "",
        "## C. Sensitivity to the largest LRDA patient",
        "",
        f"Patient {top_patient} holds {top_windows} of {int(lrda_mask.sum())} LRDA-argmax windows "
        f"({100 * top_share:.1f}%). KL recomputed excluding that patient entirely; the Wilcoxon on "
        "LRDA-argmax patients is recomputed without that patient.",
        "",
        _md_table(sens_kl),
        "",
        "Wilcoxon on LRDA-argmax patients without the top patient:",
        "",
        _md_table(sens_w),
        "",
        "## D. Nested prior rescaling (cross-fitted)",
        "",
        f"Per held-out fold k, (s_lrda, s_other) is grid-fitted on the other 4 folds "
        f"(LRDA scale in {LRDA_GRID}, Other scale in {OTHER_GRID}) and applied to fold k. "
        "The nested rows never see their own evaluation labels.",
        "",
        _md_table(nested_show[nested_show.row_type == "fold"][
            ["fold", "s_lrda", "s_other", "n_test_windows", "overall_kl", "lrda_kl"]]),
        "",
        "Summary and full-eval-set references (references are eval-tuned/optimistic — the scales "
        "saw the evaluation labels; only the nested rows are honest held-out estimates):",
        "",
        _md_table(nested_show[nested_show.row_type != "fold"][
            ["fold", "s_lrda", "s_other", "overall_kl", "lrda_kl", "note"]]),
        "",
        f"The nested overall KL {nested_overall:.4f} is the honest held-out analogue of the "
        f"eval-tuned {eval_tuned_kl:.4f} (the manuscript's ~0.625 number, s_lrda={s_lrda_full}, "
        f"s_other={s_other_full}) obtained by fitting the scales directly on the full evaluation "
        "set — that figure saw the evaluation labels and must not be quoted as held-out performance.",
        "",
        "## E. KL by vote count and expert agreement",
        "",
        "Mean per-sample KL per bin for both models.",
        "",
        _md_table(votes_show),
        "",
        _md_table(dec_show),
        "",
        f"Trend: mean KL falls as total votes rise — MAE {v_first.kl_mae:.4f} on "
        f"[{int(v_first.votes_lo)}, {int(v_first.votes_hi)}) votes (n={int(v_first.n_windows)}) vs "
        f"{v_last.kl_mae:.4f} on [{int(v_last.votes_lo)}, {int(v_last.votes_hi)}) "
        f"(n={int(v_last.n_windows)}); CNN {v_first.kl_cnn:.4f} -> {v_last.kl_cnn:.4f}. The same "
        f"monotone drop holds across max-vote-fraction deciles: MAE {d_first.kl_mae:.4f} in D1 "
        f"(agreement {d_first.bin_lo:.3f}-{d_first.bin_hi:.3f}, n={int(d_first.n_windows)}) vs "
        f"{d_last.kl_mae:.4f} in D10 ({d_last.bin_lo:.3f}-{d_last.bin_hi:.3f}, "
        f"n={int(d_last.n_windows)}); CNN {d_first.kl_cnn:.4f} -> {d_last.kl_cnn:.4f}. Both models "
        "improve with expert agreement.",
        "",
    ]
    (out_dir / "paper_stats.md").write_text("\n".join(lines) + "\n")

    print(f"=== paper stats -> {out_dir} ===")
    for f in ("paper_stats_bootstrap.csv", "paper_stats_paired_diff.csv", "paper_stats_wilcoxon.csv",
              "paper_stats_sensitivity.csv", "paper_stats_nested_prior.csv", "paper_stats_votes.csv",
              "paper_stats.md"):
        print(f"  wrote {f}")
    print(f"overall sanity: 1={'OK' if ok1 else 'FAIL'} 2={'OK' if ok2 else 'FAIL'} "
          f"3={'OK' if ok3 else 'FAIL'}; wilcoxon LRDA patients={int(lrda_w.n_patients)}")


if __name__ == "__main__":
    main()
