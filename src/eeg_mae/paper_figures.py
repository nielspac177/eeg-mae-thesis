"""Data-driven journal figures for Paper 1, using paper_analysis output tables."""
from __future__ import annotations

import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paper_analysis import FIGURES, OUT


def style():
    # Reuse the paper's typography, palette and export convention.
    spec = importlib.util.spec_from_file_location("paper_plot_defaults", FIGURES / "plot_defaults.py")
    defaults = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(defaults)
    defaults.apply()
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    return defaults


def calibration_figure():
    d = style()
    bins = pd.read_csv(OUT / "calibration_bins.csv")
    mass = pd.read_csv(OUT / "probability_mass.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    settings = [("expert", "all", "A  LRDA response to expert mass", "Expert LRDA vote fraction", "Mean predicted p(LRDA)"),
                ("expert", "LRDA", "B  LRDA-argmax windows", "Expert LRDA vote fraction", "Mean predicted p(LRDA)"),
                ("entropy", "LRDA", "C  Entropy on LRDA-argmax windows", "Expert entropy (nats)", "Mean predicted entropy (nats)")]
    for ax, (kind, population, title, xlabel, ylabel) in zip(axes.flat, settings):
        maximum = np.log(6) if kind == "entropy" else 1
        ax.plot([0, maximum], [0, maximum], ":", color="0.4", label="Identity")
        for i, name in enumerate(("MAE", "CNN")):
            sub = bins[(bins.model == name) & (bins.population == population) & (bins.binning == kind)]
            ax.errorbar(sub.x, sub.response, yerr=np.maximum(0, [sub.response-sub.lo, sub.hi-sub.response]),
                        fmt="o-" if i == 0 else "s--", color=d.OKABE_ITO[i], markersize=4,
                        capsize=2, label=name)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title, xlim=(0, maximum), ylim=(0, maximum))
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    classes = ["LRDA", "Other", "LPD", "GRDA"]
    sub = mass[(mass.hard_class == "LRDA") & (mass.model == "MAE")].set_index("probability_class").loc[classes]
    x = np.arange(4)
    ax.bar(x-.25, sub.expert, .25, color="0.3", label="Experts")
    for i, name in enumerate(("MAE", "CNN")):
        sub = mass[(mass.hard_class == "LRDA") & (mass.model == name)].set_index("probability_class").loc[classes]
        ax.bar(x+i*.25, sub.predicted, .25, color=d.OKABE_ITO[i], label=name)
    ax.set(xticks=x, xticklabels=classes, ylabel="Mean probability", ylim=(0, .75), title="D  Where LRDA probability goes")
    ax.legend()
    d.save(fig, "fig7_lrda_calibration", FIGURES)


def prior_figure():
    d = style()
    table = pd.read_csv(OUT / "prior_kl.csv")
    folds = pd.read_csv(OUT / "prior_folds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for i, method in enumerate(("original", "cross_fitted")):
        sub = table[table.method == method]
        axes[0].plot(np.arange(len(sub)), sub.kl, "o-" if i == 0 else "s--", label=method.replace("_", " "), color=d.OKABE_ITO[i])
    axes[0].set(xticks=np.arange(7), xticklabels=["All", "SZ", "LPD", "GPD", "LRDA", "GRDA", "Other"],
                ylabel="KL (nats)", title="A  Cross-fitted OOF calibration")
    axes[0].legend()
    for _, row in folds.iterrows():
        axes[1].plot([0, 1], [row.test_original_kl, row.test_corrected_kl], "o-", label=f"Fold {int(row.held_out_fold)+1}")
    axes[1].set(xticks=[0, 1], xticklabels=["Original", "Corrected"], ylabel="Held-out fold KL (nats)",
                xlim=(-.25, 1.5), title="B  Four folds fit; fifth fold scored")
    axes[1].legend(fontsize=7)
    d.save(fig, "fig8_cross_fitted_prior", FIGURES)


def latent_figure(xy, hard, conf):
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D

    d = style()
    fig, ax = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
    # Shuffle draw order reproducibly to prevent the final class hiding earlier ones.
    order = np.random.default_rng(20260919).permutation(len(xy))
    colors = np.array([to_rgba(d.OKABE_ITO[c]) for c in hard])
    colors[:, 3] = conf
    ax.scatter(xy[order, 0], xy[order, 1], s=5, c=colors[order], linewidths=0, rasterized=True)
    ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2",
           title="Pretrained CLS features · 9,550 high-agreement spectrograms")
    ax.grid(False)
    handles = [Line2D([], [], marker="o", color=d.OKABE_ITO[i], linestyle="", label=c) for i, c in enumerate(d.CLASSES_6)]
    ax.legend(handles=handles, loc="upper left", ncol=3, fontsize=8)
    d.save(fig, "fig9_cached_umap", FIGURES)


def examples_figure(specs, records):
    d = style()
    titles = ["A  MAE-win LRDA / CNN→GRDA", "B  CNN-win Seizure", "C  LRDA→Other"]
    fig = plt.figure(figsize=(9, 8.3), layout="constrained")
    grid = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, 1.8])
    image_axes = []
    for col, (spec, record, title) in enumerate(zip(specs, records, titles, strict=True)):
        for region, name in enumerate(("LL", "RL", "LP", "RP")):
            ax = fig.add_subplot(grid[region, col])
            image_axes.append(ax)
            im = ax.imshow(spec[region], origin="lower", aspect="auto", cmap="cividis",
                           extent=[0, 600, .59, 19.92], vmin=-2, vmax=3)
            ax.set(yticks=[4, 10, 19], ylabel=f"{name}\nHz")
            ax.grid(False)
            ax.axhline(4, lw=.5, ls=":", color="white")
            if region == 0:
                ax.set_title(title, fontsize=9)
            if region == 3:
                ax.set_xlabel("Time from crop start (s)")
            else:
                ax.set_xticklabels([])
        ax = fig.add_subplot(grid[4, col])
        x = np.arange(6)
        for j, source in enumerate(("expert", "MAE", "CNN")):
            ax.bar(x + (j-1)*.25, record[source], .25,
                   color="0.3" if j == 0 else d.OKABE_ITO[j-1], label=source)
        ax.set(xticks=x, xticklabels=["SZ", "LPD", "GPD", "LRDA", "GRDA", "Oth"], ylim=(0, 1.05),
               ylabel="Probability", title=f"KL: MAE {record['mae_kl']:.3f} / CNN {record['cnn_kl']:.3f}")
        ax.tick_params(axis="x", labelsize=7)
        ax.text(.5, -.30, f"OOF row {record['oof_row']} · {record['total_votes']} votes", transform=ax.transAxes,
                ha="center", fontsize=8)
        if col == 2:
            ax.legend(fontsize=7)
    fig.colorbar(im, ax=image_axes, location="right", fraction=.018, pad=.015, label="Within-region standardized log power")
    d.save(fig, "fig10_spectrogram_examples", FIGURES)


def slices_figure():
    d = style()
    table = pd.read_csv(OUT / "vote_agreement_slices.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.5), layout="constrained")
    for row, cls in enumerate(("overall", "LRDA")):
        for col, variable in enumerate(("votes", "agreement")):
            ax = axes[row, col]
            for i, name in enumerate(("MAE", "CNN")):
                sub = table[(table["class"] == cls) & (table.variable == variable) & (table.model == name)]
                x = np.arange(len(sub)) + (i-.5)*.06
                ax.errorbar(x, sub.kl, yerr=np.maximum(0, [sub.kl-sub.lo, sub.hi-sub.kl]),
                            fmt="o-" if i == 0 else "s--", markersize=4, capsize=2, color=d.OKABE_ITO[i], label=name)
                if i == 0:
                    if variable == "votes":
                        labels = [f"{int(r.bin_lo)}–{int(r.bin_hi)-1}" for _, r in sub.iterrows()]
                    else:
                        labels = [f"{r.bin_lo:g}–{r.bin_hi:g}" for _, r in sub.iterrows()]
                    labels = [f"{label}\nn={int(n):,}" for label, n in zip(labels, sub.n_windows, strict=True)]
                    ax.set_xticks(np.arange(len(sub)), labels, fontsize=7)
            ax.set(xlabel="Expert vote count" if variable == "votes" else "Maximum expert vote fraction",
                   ylabel="KL (nats)", title=f"{'ABCD'[row*2+col]}  {'All windows' if cls == 'overall' else 'LRDA-argmax windows'}")
            ax.legend()
    d.save(fig, "fig11_vote_agreement", FIGURES)


def class_figure():
    d = style()
    table = pd.read_csv(OUT / "clustered_kl.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained", sharey=True)
    classes = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"]
    for i, name in enumerate(("MAE", "CNN")):
        sub = table[table.model == name].set_index("class").loc[classes]
        pos = np.arange(6) + (i-.5)*.15
        axes[0].errorbar(sub.kl, pos, xerr=np.maximum(0, [sub.kl-sub.lo, sub.hi-sub.kl]),
                         fmt="o" if i == 0 else "s", capsize=3, color=d.OKABE_ITO[i], label=name)
    sub = table[table.model == "CNN-minus-MAE"].set_index("class").loc[classes]
    axes[1].errorbar(sub.kl, np.arange(6), xerr=np.maximum(0, [sub.kl-sub.lo, sub.hi-sub.kl]), fmt="o", color="0.2", capsize=3)
    axes[1].axvline(0, color="0.5", ls=":")
    axes[0].set(yticks=np.arange(6), yticklabels=classes, xlabel="Class-conditional KL (nats)", title="A  Patient-clustered 95% intervals")
    axes[0].invert_yaxis()
    axes[0].legend()
    axes[1].set(xlabel="CNN − MAE KL (positive favors MAE)", title="B  Paired window-weighted difference")
    d.save(fig, "fig2_per_class_kl", FIGURES)
