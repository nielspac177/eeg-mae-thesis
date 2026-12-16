"""CLI: per-class and epileptiform-family KL on cached two-stage OOF.

This is the paper's Table 2. Overall KL hides where MAE, CNN, and ensembles differ.

Example
-------
    eeg-mae-class-report --oof twostage_mae_mean_v3-8,twostage_cnn_efficientnet_b0_v3-8 \
        --with-ensembles \\
        --with-ensembles
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import paths
from ..constants import (
    CLASSES_6,
    CONFUSABLE_PAIRS,
    DISPLAY_NAMES,
    FAMILY_NAMES,
    PAPER_ENSEMBLES,
)
from ..data import load_train_meta, soft_label_matrix, vote_subset
from ..ensemble import load_oof_members, weighted_blend
from ..metrics import grouped_kl, kl_divergence, leak_mass, per_class_kl
from ..viz import OKABE_ITO, set_style


def display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def _row_for(name: str, labels: np.ndarray, oof: np.ndarray) -> dict:
    pc = per_class_kl(labels, oof)
    fam = grouped_kl(labels, oof)
    row = {
        "model": display_name(name),
        "cache": name,
        "overall": round(kl_divergence(labels, oof), 4),
        **{c: round(float(pc[i]), 4) if np.isfinite(pc[i]) else "" for i, c in enumerate(CLASSES_6)},
        **{f"family_{k}": round(v, 4) if np.isfinite(v) else "" for k, v in fam.items()},
    }
    for a, b in CONFUSABLE_PAIRS:
        row[f"{a}->{b}"] = round(leak_mass(labels, oof, a, b), 4)
        row[f"{b}->{a}"] = round(leak_mass(labels, oof, b, a), 4)
    return row


def _write_markdown(rows: list[dict], out: Path) -> None:
    if not rows:
        out.write_text("# Class report\n\nNo OOF caches found.\n")
        return
    keys = list(rows[0].keys())
    lines = ["# Class report", "", "| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k in keys) + " |")
    lines.append("")
    out.write_text("\n".join(lines))


def _family_figure(rows: list[dict], out: Path) -> None:
    if not rows:
        return
    import matplotlib.pyplot as plt

    set_style()
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(6.5, 1.6 * len(names)), 4.2))
    colors = {"family_Seizure": "#0072B2", "family_Epileptiform": "#E69F00", "family_Other": "#999999"}
    for i, fam in enumerate(FAMILY_NAMES):
        col = f"family_{fam}"
        vals = [float(r[col]) if r[col] != "" else float("nan") for r in rows]
        ax.bar(x + (i - 1) * width, vals, width, label=fam, color=colors[col])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("OOF KL (lower is better)")
    ax.set_title("Seizure vs epileptiform vs other")
    ax.legend()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"  figure -> {out}")


def _per_class_figure(rows: list[dict], out: Path) -> None:
    if not rows:
        return
    import matplotlib.pyplot as plt

    set_style()
    n_models = len(rows)
    x = np.arange(len(CLASSES_6))
    width = 0.8 / n_models
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, r in enumerate(rows):
        vals = [float(r[c]) if r[c] != "" else float("nan") for c in CLASSES_6]
        ax.bar(x + (i - (n_models - 1) / 2) * width, vals, width, label=r["model"], color=OKABE_ITO[i % len(OKABE_ITO)])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES_6)
    ax.set_ylabel("OOF KL (lower is better)")
    ax.set_title("Per-class KL on ≥8-vote OOF")
    ax.legend(fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"  figure -> {out}")


def _parse_ensemble_flag(raw: str) -> tuple[str, list[str]]:
    if "=" not in raw:
        raise ValueError(f"--ensemble must be NAME=m1,m2,... got {raw!r}")
    name, rest = raw.split("=", 1)
    members = [m.strip() for m in rest.split(",") if m.strip()]
    if not name.strip() or not members:
        raise ValueError(f"--ensemble must be NAME=m1,m2,... got {raw!r}")
    return name.strip(), members


def _blend_and_cache(name: str, member_names: list[str], labels: np.ndarray, oof_dir: Path) -> np.ndarray:
    members = load_oof_members(oof_dir, member_names)
    w, blend, kl = weighted_blend(members, labels)
    out_path = oof_dir / f"{name}.npz"
    np.savez(out_path, oof=blend.astype(np.float32), weights=w, members=np.array(member_names), kl_overall=kl)
    print(f"  ensemble {display_name(name)} KL={kl:.4f}  weights={dict(zip(member_names, np.round(w, 3).tolist(), strict=True))}")
    print(f"  cached -> {out_path}")
    return blend


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Per-class / epileptiform KL on cached OOF.")
    p.add_argument("--oof", required=True, help="comma list of OOF npz names under results/oof/")
    p.add_argument("--min-votes-eval", type=int, default=8)
    p.add_argument(
        "--ensemble",
        action="append",
        default=[],
        help="NAME=m1,m2,...  (repeatable). Adds a Dirichlet-weighted blend row.",
    )
    p.add_argument(
        "--with-ensembles",
        action="store_true",
        help="Add the paper MAE-only and 7-model weighted blends.",
    )
    args = p.parse_args(argv)

    paths.ensure_dirs()
    names = [n.strip() for n in args.oof.split(",") if n.strip()]
    oof_dir = paths.RESULTS_DIR / "oof"

    ensembles: list[tuple[str, list[str]]] = [_parse_ensemble_flag(raw) for raw in args.ensemble]
    if args.with_ensembles:
        for ens_name, members in PAPER_ENSEMBLES.items():
            ensembles.append((ens_name, list(members)))

    meta = load_train_meta()
    labels = soft_label_matrix(vote_subset(meta, args.min_votes_eval))

    rows: list[dict] = []
    skipped = []
    for n in names:
        path = oof_dir / f"{n}.npz"
        if not path.exists():
            skipped.append(n)
            print(f"  skip (missing): {path}")
            continue
        oof = np.load(path)["oof"]
        if oof.shape[0] != labels.shape[0]:
            raise ValueError(f"{n}: {oof.shape[0]} rows != {labels.shape[0]} eval rows")
        rows.append(_row_for(n, labels, oof))

    for ens_name, member_names in ensembles:
        try:
            blend = _blend_and_cache(ens_name, member_names, labels, oof_dir)
        except FileNotFoundError as e:
            print(f"  skip ensemble {ens_name}: {e}")
            continue
        if blend.shape[0] != labels.shape[0]:
            raise ValueError(f"{ens_name}: {blend.shape[0]} rows != {labels.shape[0]} eval rows")
        rows.append(_row_for(ens_name, labels, blend))

    fieldnames = (
        ["model", "cache", "overall", *CLASSES_6, "family_Seizure", "family_Epileptiform", "family_Other"]
        + [f"{a}->{b}" for a, b in CONFUSABLE_PAIRS]
        + [f"{b}->{a}" for a, b in CONFUSABLE_PAIRS]
    )
    csv_path = paths.RESULTS_DIR / "class_report.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md_path = paths.RESULTS_DIR / "class_report.md"
    _write_markdown(rows, md_path)
    print(f"=== Class report (>= {args.min_votes_eval}-vote eval) ===")
    for r in rows:
        print(
            f"  {r['model']:28s} overall={r['overall']}  "
            f"SZ={r['Seizure']}  LRDA={r['LRDA']}  epileptiform={r['family_Epileptiform']}"
        )
    if not rows:
        print("No OOF caches found. Train/cache two-stage models, then re-run:")
        print("  eeg-mae-class-report --oof twostage_mae_mean_v3-8,twostage_cnn_efficientnet_b0_v3-8 --with-ensembles")
    else:
        _family_figure(rows, paths.FIGURES_DIR / "class_kl_families.png")
        _per_class_figure(rows, paths.FIGURES_DIR / "class_kl_per_class.png")
    print(f"results -> {csv_path}")
    print(f"markdown -> {md_path}")
    if skipped:
        print(f"skipped: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
