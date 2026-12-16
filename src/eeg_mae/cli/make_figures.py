"""CLI: regenerate report figures from ``results/`` — no manual steps.

Reads the per-study CSVs written by ``run_experiment`` (and the KL-progression CSV if
present) and renders the figures that go into the memoria's "Ensayos y resultados".
Latent maps are produced by the ``latent`` experiment itself; this CLI draws the
quantitative figures (KL vs head depth, KL vs epochs, KL vs enc_dim, frozen-vs-finetune,
CLS-vs-mean, and the overall KL-progression bar/line).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .. import paths
from ..viz import set_style


def _bar(df: pd.DataFrame, x: str, title: str, out: Path, ystd: str | None = None):
    set_style()
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(df)), 4))
    yerr = df[ystd] if ystd and ystd in df else None
    ax.bar(df[x].astype(str), df["kl_overall"], yerr=yerr, capsize=4, color="#0072B2")
    ax.set_ylabel("OOF KL divergence (lower is better)")
    ax.set_xlabel(x)
    ax.set_title(title)
    for i, v in enumerate(df["kl_overall"]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out}")


def _study_figure(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if "kl_overall" not in df.columns:
        return
    name = csv_path.stem
    out = paths.FIGURES_DIR / f"{name}.png"
    # Pick the most informative x-axis that actually exists in this study's CSV.
    candidates = [
        ("head_depth", "Head depth vs OOF KL"),
        ("enc_dim", "Encoder width vs OOF KL"),
        ("epochs", "MAE pretraining epochs vs OOF KL"),
        ("pooling", "CLS vs mean pooling"),
        ("method", "Ensemble methods vs OOF KL"),
        ("name", name),
    ]
    for x, title in candidates:
        if x in df.columns:
            ystd = "kl_fold_std" if "kl_fold_std" in df.columns else None
            _bar(df, x, title, out, ystd=ystd)
            break


def _progression_figure() -> None:
    """KL progression line, continuing the project's existing CSV if available."""
    candidates = [
        paths.RESULTS_DIR / "kl_progression.csv",
        paths.PROCESSED_DIR / "03b2_kl_progression.csv",
    ]
    src = next((c for c in candidates if c.exists()), None)
    if src is None:
        return
    df = pd.read_csv(src)
    ycol = "OOF KL" if "OOF KL" in df.columns else df.columns[-1]
    xcol = "stage" if "stage" in df.columns else df.columns[0]
    set_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(len(df)), df[ycol], "o-", color="#0072B2")
    ax.axhline(0.272, ls="--", color="#009E73", label="Sony 1st place (~0.27)")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df[xcol], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("OOF KL divergence")
    ax.set_title("KL progression across stages")
    ax.legend()
    out = paths.FIGURES_DIR / "kl_progression.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out}")


def _family_figure_from_csv(results_dir: Path) -> None:
    src = results_dir / "class_report.csv"
    if not src.exists():
        return
    df = pd.read_csv(src)
    if "family_Epileptiform" not in df.columns or "model" not in df.columns:
        return
    from ..constants import FAMILY_NAMES

    names = df["model"].astype(str).tolist()
    width = 0.25
    set_style()
    fig, ax = plt.subplots(figsize=(max(6.5, 1.6 * len(df)), 4.2))
    colors = {"Seizure": "#0072B2", "Epileptiform": "#E69F00", "Other": "#999999"}
    import numpy as np

    xs = np.arange(len(names))
    for i, fam in enumerate(FAMILY_NAMES):
        ax.bar(xs + (i - 1) * width, df[f"family_{fam}"], width, label=fam, color=colors[fam])
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("OOF KL (lower is better)")
    ax.set_title("Seizure vs epileptiform vs other")
    ax.legend()
    out = paths.FIGURES_DIR / "class_kl_families.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out}")

    from ..constants import CLASSES_6
    from ..viz import OKABE_ITO

    n_models = len(df)
    x = np.arange(len(CLASSES_6))
    width = 0.8 / n_models
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[c] for c in CLASSES_6]
        ax.bar(
            x + (i - (n_models - 1) / 2) * width,
            vals,
            width,
            label=str(row["model"]),
            color=OKABE_ITO[i % len(OKABE_ITO)],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES_6)
    ax.set_ylabel("OOF KL (lower is better)")
    ax.set_title("Per-class KL on ≥8-vote OOF")
    ax.legend(fontsize=8)
    out = paths.FIGURES_DIR / "class_kl_per_class.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  {out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Regenerate report figures from results/.")
    p.add_argument("--results", type=str, default=None, help="results dir (default: package results/)")
    args = p.parse_args(argv)

    results_dir = Path(args.results) if args.results else paths.RESULTS_DIR
    paths.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Rendering figures from {results_dir} -> {paths.FIGURES_DIR}")

    for csv_path in sorted(results_dir.glob("*.csv")):
        if csv_path.name == "kl_progression.csv":
            continue
        _study_figure(csv_path)
    _progression_figure()
    _family_figure_from_csv(results_dir)
    print("done.")


if __name__ == "__main__":
    main()
