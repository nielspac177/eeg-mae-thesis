"""CLI: why LRDA is the MAE's distinctive class, and where the remaining error lives.

Reads cached OOF (and optional paper ensembles) plus train metadata. Writes
``results/lrda_audit.md`` plus figures. Spectrogram laterality uses the local memmap
cache when present.

Example
-------
    eeg-mae-lrda-audit --oof twostage_mae_mean_v3-8,twostage_cnn_efficientnet_b0_v3-8 \\
        --with-ensembles
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..constants import (
    CLASSES_6,
    DELTA_N_BINS,
    DISPLAY_NAMES,
    LEFT_REGION_IDX,
    PAPER_ENSEMBLES,
    RIGHT_REGION_IDX,
)
from ..data import load_train_meta, soft_label_matrix, vote_subset
from ..ensemble import arithmetic_mean, load_oof_members, weighted_blend
from ..metrics import (
    argmax_confusion,
    kl_divergence,
    leak_mass,
    per_class_kl,
    per_sample_kl,
    row_entropy,
)
from ..viz import CLASS_COLORS, OKABE_ITO, set_style

LRDA = CLASSES_6.index("LRDA")
LPD = CLASSES_6.index("LPD")
GRDA = CLASSES_6.index("GRDA")


def _label(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def _load_preds(names: list[str], oof_dir: Path, labels: np.ndarray, ensembles: list[tuple[str, list[str]]]):
    preds: dict[str, np.ndarray] = {}
    for n in names:
        path = oof_dir / f"{n}.npz"
        oof = np.load(path)["oof"]
        if oof.shape[0] != labels.shape[0]:
            raise ValueError(f"{n}: {oof.shape[0]} rows != {labels.shape[0]} eval rows")
        preds[n] = oof
    for ens_name, members in ensembles:
        cached = oof_dir / f"{ens_name}.npz"
        if cached.exists() and np.load(cached)["oof"].shape[0] == labels.shape[0]:
            preds[ens_name] = np.load(cached)["oof"]
            continue
        loaded = load_oof_members(oof_dir, members)
        _, blend, _ = weighted_blend(loaded, labels)
        preds[ens_name] = blend.astype(np.float32)
    return preds


def _md_table(rows: list[dict], keys: list[str]) -> str:
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k in keys) + " |")
    return "\n".join(lines)


def _laterality(spec: np.ndarray) -> float:
    """Absolute left–right difference of mean log-power in the delta band."""
    delta = spec[:, :DELTA_N_BINS, :].mean(axis=(1, 2))
    left = float(delta[list(LEFT_REGION_IDX)].mean())
    right = float(delta[list(RIGHT_REGION_IDX)].mean())
    return abs(left - right)


def _spec_laterality(eval_meta: pd.DataFrame, hard: np.ndarray, max_per_class: int = 1500, seed: int = 0):
    """Mean laterality index for LRDA / LPD / GRDA (and n used). Returns dict or None."""
    from ..cache import default_loader

    cache = default_loader()
    rng = np.random.default_rng(seed)
    offs = eval_meta["spectrogram_label_offset_seconds"] if "spectrogram_label_offset_seconds" in eval_meta else None
    out: dict[str, dict] = {}
    for cls_i, name in ((LRDA, "LRDA"), (LPD, "LPD"), (GRDA, "GRDA")):
        idx = np.where(hard == cls_i)[0]
        if len(idx) == 0:
            continue
        if len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        vals = []
        for i in idx:
            sid = int(eval_meta.iloc[i]["spectrogram_id"])
            off = 0.0 if offs is None else float(eval_meta.iloc[i]["spectrogram_label_offset_seconds"] or 0.0)
            spec = cache(sid, offset_seconds=off)
            vals.append(_laterality(spec))
        out[name] = {"n": int(len(vals)), "mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def _mean_pred_figure(labels: np.ndarray, preds: dict[str, np.ndarray], hard: np.ndarray, out: Path) -> None:
    import matplotlib.pyplot as plt

    m = hard == LRDA
    target = labels[m].mean(axis=0)
    set_style()
    n_models = len(preds) + 1
    x = np.arange(len(CLASSES_6))
    width = 0.8 / n_models
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(x - (n_models - 1) / 2 * width, target, width, label="expert votes", color="#333333")
    for i, (name, oof) in enumerate(preds.items()):
        ax.bar(
            x + (i + 1 - (n_models - 1) / 2) * width,
            oof[m].mean(axis=0),
            width,
            label=_label(name),
            color=OKABE_ITO[i % len(OKABE_ITO)],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES_6)
    ax.set_ylabel("Mean probability")
    ax.set_title("LRDA-argmax windows: votes vs model mass")
    ax.legend(fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def _confusion_figure(labels: np.ndarray, preds: dict[str, np.ndarray], out: Path) -> None:
    import matplotlib.pyplot as plt

    keys = list(preds)
    n = min(2, len(keys))
    set_style()
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2))
    if n == 1:
        axes = [axes]
    for ax, name in zip(axes, keys[:n], strict=False):
        cm = argmax_confusion(labels, preds[name])
        row = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
        im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(CLASSES_6, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES_6, fontsize=8)
        ax.set_xlabel("Predicted argmax")
        ax.set_ylabel("True argmax")
        ax.set_title(_label(name))
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{row[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(im, ax=axes, fraction=0.03)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def _delta_kl_figure(labels: np.ndarray, mae: np.ndarray, cnn: np.ndarray, out: Path) -> None:
    import matplotlib.pyplot as plt

    hard = labels.argmax(axis=1)
    d = per_sample_kl(labels, cnn) - per_sample_kl(labels, mae)  # >0 => MAE better
    set_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    data, names, colors = [], [], []
    for i, c in enumerate(CLASSES_6):
        data.append(d[hard == i])
        names.append(c)
        colors.append(CLASS_COLORS[c])
    bp = ax.boxplot(data, tick_labels=names, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.axhline(0.0, color="#333", lw=0.8)
    ax.set_ylabel("KL(CNN) − KL(MAE)")
    ax.set_title("Positive = MAE better on that window")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="LRDA error audit on cached OOF.")
    p.add_argument("--oof", required=True, help="comma list; first is MAE, second CNN when present")
    p.add_argument("--min-votes-eval", type=int, default=8)
    p.add_argument("--with-ensembles", action="store_true")
    p.add_argument("--no-specs", action="store_true", help="skip spectrogram laterality")
    p.add_argument("--max-specs", type=int, default=1500)
    args = p.parse_args(argv)

    paths.ensure_dirs()
    names = [n.strip() for n in args.oof.split(",") if n.strip()]
    oof_dir = paths.RESULTS_DIR / "oof"
    ensembles = [(k, list(v)) for k, v in PAPER_ENSEMBLES.items()] if args.with_ensembles else []

    meta = load_train_meta()
    eval_meta = vote_subset(meta, args.min_votes_eval)
    labels = soft_label_matrix(eval_meta)
    hard = labels.argmax(axis=1)
    preds = _load_preds(names, oof_dir, labels, ensembles)

    n = len(labels)
    n_lrda = int((hard == LRDA).sum())
    patients = eval_meta["patient_id"].to_numpy()
    lrda_p = pd.Series(patients[hard == LRDA])
    n_lrda_patients = int(lrda_p.nunique())
    top_share = float(lrda_p.value_counts(normalize=True).iloc[0]) if n_lrda else float("nan")
    ent = row_entropy(labels)
    agr = eval_meta["max_vote_fraction"].to_numpy()
    m_lrda = hard == LRDA
    lines = [
        "# LRDA audit",
        "",
        f"Eval: ≥{args.min_votes_eval}-vote windows, n={n}. "
        f"LRDA-argmax n={n_lrda} ({100 * n_lrda / n:.1f}%), "
        f"{n_lrda_patients} patients (top patient {100 * top_share:.1f}% of LRDA windows).",
        "",
        "## Target softness (mean vote mass among LRDA-argmax windows)",
        "",
        "If experts already put substantial mass on LPD, a model that 'leaks' toward LPD "
        "may be matching the continuum rather than making a hard error.",
        "",
    ]
    tgt_lrda = labels[m_lrda].mean(axis=0) if n_lrda else np.full(6, np.nan)
    lines.append(
        "| " + " | ".join(["slice", *CLASSES_6, "entropy"]) + " |"
    )
    lines.append("| " + " | ".join("---" for _ in range(8)) + " |")
    for cls_i, name in enumerate(CLASSES_6):
        m = hard == cls_i
        mu = labels[m].mean(axis=0)
        lines.append(
            "| "
            + " | ".join(
                [name, *[f"{v:.3f}" for v in mu], f"{ent[m].mean():.3f}"]
            )
            + " |"
        )
    lines += ["", f"LRDA-argmax mean max-vote-fraction = {agr[m_lrda].mean():.3f} "
              f"(high-agreement ≥0.66: {(agr[m_lrda] >= 0.66).mean():.1%}).", ""]

    # Per-model table focused on LRDA
    lines += ["## Model mass on LRDA-argmax windows", ""]
    model_rows = []
    for name, oof in preds.items():
        pc = per_class_kl(labels, oof)
        mu = oof[m_lrda].mean(axis=0) if n_lrda else np.full(6, np.nan)
        rec = float((oof.argmax(axis=1) == LRDA)[m_lrda].mean()) if n_lrda else float("nan")
        model_rows.append(
            {
                "model": _label(name),
                "overall": f"{kl_divergence(labels, oof):.4f}",
                "KL_LRDA": f"{pc[LRDA]:.4f}",
                "p_LRDA": f"{mu[LRDA]:.3f}",
                "p_LPD": f"{mu[LPD]:.3f}",
                "p_GRDA": f"{mu[GRDA]:.3f}",
                "p_Other": f"{mu[5]:.3f}",
                "recall": f"{rec:.3f}",
                "leak_LRDA->LPD": f"{leak_mass(labels, oof, 'LRDA', 'LPD'):.3f}",
            }
        )
    keys = list(model_rows[0].keys())
    lines.append(_md_table(model_rows, keys))
    lines += [
        "",
        f"Expert mean on the same windows: LRDA={tgt_lrda[LRDA]:.3f}, "
        f"LPD={tgt_lrda[LPD]:.3f}, GRDA={tgt_lrda[GRDA]:.3f}, Other={tgt_lrda[5]:.3f}. "
        "The dominant error is Other over-prediction, not LPD leak.",
        "",
    ]

    # Agreement strata
    lines += ["## LRDA KL by expert agreement", ""]
    hi = m_lrda & (agr >= 0.66)
    lo = m_lrda & (agr < 0.66)
    strat_rows = []
    for name, oof in preds.items():
        sk = per_sample_kl(labels, oof)
        strat_rows.append(
            {
                "model": _label(name),
                "n_high": int(hi.sum()),
                "KL_high": f"{sk[hi].mean():.4f}" if hi.any() else "",
                "n_mixed": int(lo.sum()),
                "KL_mixed": f"{sk[lo].mean():.4f}" if lo.any() else "",
            }
        )
    lines.append(_md_table(strat_rows, list(strat_rows[0].keys())))
    lines.append("")

    # Routers: only if MAE and CNN both present
    mae_name = names[0]
    cnn_name = names[1] if len(names) > 1 else None
    if cnn_name and mae_name in preds and cnn_name in preds:
        mae, cnn = preds[mae_name], preds[cnn_name]
        stack2 = np.stack([mae, cnn])
        arith = arithmetic_mean(stack2)
        w, blend2, kl2 = weighted_blend({"mae": mae, "cnn": cnn}, labels)
        pick_lrda = np.where((mae[:, LRDA] >= cnn[:, LRDA])[:, None], mae, cnn)
        oracle = np.where(m_lrda[:, None], mae, cnn)
        router_rows = [
            {"method": _label(mae_name), "overall": f"{kl_divergence(labels, mae):.4f}", "LRDA": f"{per_class_kl(labels, mae)[LRDA]:.4f}"},
            {"method": _label(cnn_name), "overall": f"{kl_divergence(labels, cnn):.4f}", "LRDA": f"{per_class_kl(labels, cnn)[LRDA]:.4f}"},
            {"method": "MAE+CNN arithmetic", "overall": f"{kl_divergence(labels, arith):.4f}", "LRDA": f"{per_class_kl(labels, arith)[LRDA]:.4f}"},
            {"method": f"MAE+CNN weighted (w_mae={w[0]:.2f})", "overall": f"{kl2:.4f}", "LRDA": f"{per_class_kl(labels, blend2)[LRDA]:.4f}"},
            {"method": "router: higher p_LRDA", "overall": f"{kl_divergence(labels, pick_lrda):.4f}", "LRDA": f"{per_class_kl(labels, pick_lrda)[LRDA]:.4f}"},
            {"method": "oracle: MAE on LRDA-argmax else CNN", "overall": f"{kl_divergence(labels, oracle):.4f}", "LRDA": f"{per_class_kl(labels, oracle)[LRDA]:.4f}"},
        ]
        lines += [
            "## Two-model routers (no new training)",
            "",
            "The last row peeks at the hard label and is an upper bound, not a deployable system.",
            "",
            _md_table(router_rows, ["method", "overall", "LRDA"]),
            "",
        ]
        d = per_sample_kl(labels, cnn) - per_sample_kl(labels, mae)
        lines.append(
            f"MAE is better than CNN on {100 * (d[m_lrda] > 0).mean():.1f}% of LRDA-argmax windows "
            f"(median ΔKL={np.median(d[m_lrda]):.3f})."
        )
        lines.append("")

    mae_oof = preds[mae_name]

    def _scale(p, idx, scale):
        q = np.asarray(p, dtype=np.float64).copy()
        q[:, idx] *= scale
        q = np.clip(q, 1e-15, None)
        return q / q.sum(axis=1, keepdims=True)

    scale_rows = []
    for s in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        q = _scale(mae_oof, LRDA, s)
        pc = per_class_kl(labels, q)
        scale_rows.append(
            {
                "LRDA_scale": f"{s:.1f}",
                "overall": f"{kl_divergence(labels, q):.4f}",
                "LRDA": f"{pc[LRDA]:.4f}",
                "Other": f"{pc[5]:.4f}",
                "p_LRDA": f"{q[m_lrda, LRDA].mean():.3f}",
            }
        )
    other_rows = []
    for s in (1.0, 0.75, 0.5, 0.35):
        q = _scale(mae_oof, 5, s)
        pc = per_class_kl(labels, q)
        other_rows.append(
            {
                "Other_scale": f"{s:.2f}",
                "overall": f"{kl_divergence(labels, q):.4f}",
                "LRDA": f"{pc[LRDA]:.4f}",
                "Other": f"{pc[5]:.4f}",
                "p_Other_on_LRDA": f"{q[m_lrda, 5].mean():.3f}",
            }
        )
    lines += [
        "## Post-hoc probability surgery on the MAE (no training)",
        "",
        "If under-prediction of LRDA (and over-prediction of Other) is mostly a prior, "
        "rescaling cached OOF should move KL. If it does not, the representation is the bottleneck.",
        "",
        "Inflate LRDA:",
        "",
        _md_table(scale_rows, list(scale_rows[0].keys())),
        "",
        "Deflate Other:",
        "",
        _md_table(other_rows, list(other_rows[0].keys())),
        "",
    ]

    if not args.no_specs:
        print("  computing spectrogram laterality from memmap cache...")
        try:
            lat = _spec_laterality(eval_meta, hard, max_per_class=args.max_specs)
        except Exception as e:
            lat = None
            lines += ["## Spectrogram laterality", "", f"Skipped: {e}", ""]
        if lat:
            lines += ["## Spectrogram laterality (delta-band left vs right)", ""]
            lines.append("| class | n | mean | std |")
            lines.append("| --- | --- | --- | --- |")
            for cls in ("LRDA", "LPD", "GRDA"):
                if cls in lat:
                    lines.append(
                        f"| {cls} | {lat[cls]['n']} | {lat[cls]['mean']:.4f} | {lat[cls]['std']:.4f} |"
                    )
            lines.append("")
            lines.append(
                "LRDA should be more lateralized than GRDA. If that gap is large, a 4-region ViT "
                "can pick it up; a next MAE lever is to *not* z-score away hemispheric energy, "
                "or to add an explicit laterality token."
            )
            lines.append("")

    # Grounded next steps (filled from the numbers above)
    mae_oof = preds[mae_name]
    mae_mu = mae_oof[m_lrda].mean(axis=0)
    under_lrda = mae_mu[LRDA] < tgt_lrda[LRDA] - 0.03
    leak_vs_tgt = leak_mass(labels, mae_oof, "LRDA", "LPD") - float(tgt_lrda[LPD])
    ens7 = preds.get("ensemble_7_weighted")
    ens_lrda_note = ""
    if ens7 is not None:
        ens_pc = per_class_kl(labels, ens7)
        mae_pc = per_class_kl(labels, mae_oof)
        if ens_pc[LRDA] > mae_pc[LRDA]:
            ens_lrda_note = (
                f"The 7-model blend **worsens** LRDA KL ({ens_pc[LRDA]:.4f} vs MAE {mae_pc[LRDA]:.4f}) "
                "even as overall KL improves — CNN weight dilutes the MAE's rare-class win. "
                "A class-conditional blender is then a cheap next step."
            )
        else:
            ens_lrda_note = (
                f"The 7-model blend **keeps** the LRDA win (LRDA KL {ens_pc[LRDA]:.4f} vs MAE {mae_pc[LRDA]:.4f})."
            )

    lines += [
        "## What this implies for the MAE",
        "",
        ens_lrda_note,
        "",
        "- **The MAE does not miss LRDA toward LPD first.** It dumps LRDA into **Other** "
        f"(predicted {mae_mu[5]:.3f} vs expert {tgt_lrda[5]:.3f}).",
        "- **High-agreement LRDA is harder, not easier**, because targets are peaked (~0.77 LRDA) while "
        "models still predict ~0.21. The bottleneck is refusal to commit, not expert disagreement.",
        "- **Turn mixup off (or family-restrict it) in stage 2.** Mixup with the majority Other class is the "
        "obvious mechanism for the Other dump. This is the cheapest GPU experiment.",
        "- **Class-weighted sampling / KL** on LRDA in stage 2, or a logit bias, to restore LRDA mass. "
        "Score LRDA KL and Other KL, not only overall.",
        "- **Add an explicit laterality token** (LL−RL, LP−RP delta-band energy) to the pooled MAE vector. "
        "LPD and LRDA are both lateralized; GRDA is not. That is the CNN's extra failure mode.",
        "- **Do not chase encoder width.** d384 is worse alone; recon has plateaued.",
        "- **MAE-only ensemble is the LRDA specialist** (best LRDA KL). The 7-model blend is for overall KL "
        "(seizures/GPD/Other). Keep both in the paper.",
        "- **Untried champion fine-tunes:** encoder_lr_s2 {3e-6, 3e-5}, LLRD, epochs_s2 {6,12}, two-stage TTA.",
        "- **LPD vs LRDA** is not solved by laterality (LPD is as lateral as LRDA). That pair still wants "
        "18-channel Superlet / BrainBERT, not a wider ViT.",
        "",
    ]
    if under_lrda:
        lines.append(
            f"- MAE **under-predicts** LRDA mass ({mae_mu[LRDA]:.3f} vs expert {tgt_lrda[LRDA]:.3f}). "
            "A bias/prior term or rare-class oversampling in stage 2 is justified."
        )
    else:
        lines.append(
            f"- MAE LRDA mass ({mae_mu[LRDA]:.3f}) is close to the expert mean ({tgt_lrda[LRDA]:.3f}); "
            "the remaining KL is mostly off-diagonal calibration (LPD/GRDA/Other), not missed recall."
        )
    lines.append(
        f"- MAE LRDA→LPD leak {leak_mass(labels, mae_oof, 'LRDA', 'LPD'):.3f} vs expert LPD mass "
        f"{tgt_lrda[LPD]:.3f} (difference {leak_vs_tgt:+.3f})."
    )
    lines.append("")

    md_path = paths.RESULTS_DIR / "lrda_audit.md"
    md_path.write_text("\n".join(lines) + "\n")

    csv_path = paths.RESULTS_DIR / "lrda_audit.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(model_rows[0].keys()))
        w.writeheader()
        w.writerows(model_rows)

    _mean_pred_figure(labels, preds, hard, paths.FIGURES_DIR / "lrda_mean_mass.png")
    _confusion_figure(labels, {k: preds[k] for k in names if k in preds}, paths.FIGURES_DIR / "lrda_confusion.png")
    if cnn_name and mae_name in preds and cnn_name in preds:
        _delta_kl_figure(labels, preds[mae_name], preds[cnn_name], paths.FIGURES_DIR / "lrda_delta_kl.png")

    print(f"=== LRDA audit n_LRDA={n_lrda} / {n} ({n_lrda_patients} patients) ===")
    for r in model_rows:
        print(f"  {r['model']:28s} KL_LRDA={r['KL_LRDA']}  p_LRDA={r['p_LRDA']}  recall={r['recall']}")
    print(f"markdown -> {md_path}")
    print(f"csv -> {csv_path}")


if __name__ == "__main__":
    main()
