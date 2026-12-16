"""Two-stage soft-label KL for BrainBERT — same patient-grouped protocol as the MAE.

Frozen embeddings (``(18, hidden)`` per window) or live spectrograms ``(18, F, T)``
both work: :class:`~eeg_mae.brainbert.BrainBERTClassifier` dispatches on tensor rank.
Evaluation is OOF KL on held-out **patients** of the ≥8-vote set, matching Table 2.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from . import paths
from .augment import SpecAugment, mixup
from .constants import CLASSES_6
from .data import soft_label_matrix, vote_subset
from .losses import SoftLabelKLLoss, class_weights_from_soft
from .metrics import kl_divergence, oof_score_row
from .raw_eeg import EegSpecDataset
from .trainer import ResumableTrainer


@dataclass
class BrainBERTRunConfig:
    name: str
    min_votes_s1: int = 3
    min_votes_eval: int = 8
    epochs_s1: int = 6
    epochs_s2: int = 8
    lr_head: float = 1e-3          # paper fine-tune head LR
    encoder_lr_s1: float = 1e-4    # paper fine-tune encoder LR
    encoder_lr_s2: float = 1e-5
    weight_decay: float = 0.05
    batch_size: int = 16           # 18-channel 768-d transformer is heavier than SpecMAE
    n_splits: int = 5
    mixup_alpha: float = 0.2
    mixup_s1: float | None = None
    mixup_s2: float | None = None
    class_weight: str | None = None
    use_specaugment: bool = True
    llrd: float = 1.0
    grad_clip: float = 1.0
    seed: int = 42
    extra: dict = field(default_factory=dict)

    def mixup_for(self, stage: int) -> float:
        v = self.mixup_s1 if stage == 1 else self.mixup_s2
        return self.mixup_alpha if v is None else v


def _opt(model, encoder_lr, head_lr, wd, llrd: float = 1.0):
    if hasattr(model, "param_groups"):
        try:
            groups = model.param_groups(encoder_lr=encoder_lr, head_lr=head_lr, llrd=llrd)
        except TypeError:
            groups = model.param_groups(encoder_lr=encoder_lr, head_lr=head_lr)
        return torch.optim.AdamW(groups, weight_decay=wd)
    return torch.optim.AdamW(model.parameters(), lr=head_lr, weight_decay=wd)


def run_brainbert_oof(
    cfg: BrainBERTRunConfig,
    model_factory: Callable[[], torch.nn.Module],
    meta: pd.DataFrame,
    *,
    load_fn=None,
    device: str | torch.device = "cpu",
    cache_dir: Path | None = None,
    runs_dir: Path | None = None,
    progress: bool = False,
    frontend: str = "stft",
) -> dict:
    """Run the two-stage OOF and return ``{oof, fold_kls, kl_overall, score}`` (cached)."""
    cache_dir = Path(cache_dir) if cache_dir is not None else (paths.RESULTS_DIR / "oof")
    runs_dir = Path(runs_dir) if runs_dir is not None else (paths.RUNS_DIR / "brainbert")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cfg.name}.npz"

    eval_meta = vote_subset(meta, cfg.min_votes_eval)
    s1_meta = vote_subset(meta, cfg.min_votes_s1)
    eval_labels = soft_label_matrix(eval_meta)
    if cache_path.exists():
        d = np.load(cache_path)
        score = oof_score_row(eval_labels, d["oof"])
        print(
            f"[{cfg.name}] cached class KL: LRDA={score['LRDA']} LPD={score['LPD']} "
            f"Other={score['Other']} p_LRDA={score['p_LRDA']}"
        )
        return {
            "oof": d["oof"],
            "fold_kls": d["fold_kls"],
            "kl_overall": float(d["kl_overall"]),
            "score": score,
        }

    eval_hard = eval_labels.argmax(axis=1)
    groups = eval_meta["patient_id"].to_numpy()
    gkf = GroupKFold(n_splits=cfg.n_splits)
    aug = SpecAugment(n_time=2, n_freq=2, max_time=20, max_freq=8) if cfg.use_specaugment else None

    def on_batch_for(stage: int):
        alpha = cfg.mixup_for(stage)

        def on_batch(x, y):
            if aug is not None and x.dim() == 4:
                x = aug(x)
            if alpha > 0:
                x, y = mixup(x, y, alpha=alpha)
            return x, y

        return on_batch

    def loader_for(df, generator=None, shuffle=True):
        ds = EegSpecDataset(
            df.reset_index(drop=True), load_fn=load_fn, with_label=True,
            soft_classes=CLASSES_6, frontend=frontend,
        )
        return DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=shuffle,
            num_workers=0, generator=generator,
        )

    oof = np.full_like(eval_labels, np.nan, dtype=np.float32)
    fold_kls = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(eval_labels, eval_hard, groups)):
        val_patients = set(eval_meta.iloc[va_idx]["patient_id"])
        s1_train = s1_meta[~s1_meta["patient_id"].isin(val_patients)]
        s2_train = eval_meta.iloc[tr_idx]
        val_df = eval_meta.iloc[va_idx]
        print(
            f"[{cfg.name}] fold {fold+1}: stage1 {len(s1_train):,} | "
            f"stage2 {len(s2_train):,} | val {len(val_df):,}",
            flush=True,
        )

        model = model_factory()
        loss_s1 = SoftLabelKLLoss()
        if cfg.class_weight:
            w = class_weights_from_soft(soft_label_matrix(s2_train), mode=cfg.class_weight)
            loss_s2 = SoftLabelKLLoss(class_weight=w)
        else:
            loss_s2 = SoftLabelKLLoss()

        t1 = ResumableTrainer(
            model, _opt(model, cfg.encoder_lr_s1, cfg.lr_head, cfg.weight_decay, cfg.llrd),
            loss_s1, device=device, run_dir=runs_dir / cfg.name / f"fold{fold}" / "s1",
            grad_clip=cfg.grad_clip, seed=cfg.seed + fold,
        )
        print(f"[{cfg.name}] fold {fold+1}: stage1 fit ({cfg.epochs_s1} ep, mixup={cfg.mixup_for(1)})", flush=True)
        t1.fit(lambda g, _df=s1_train: loader_for(_df, g), cfg.epochs_s1, on_batch=on_batch_for(1), progress=progress)

        t2 = ResumableTrainer(
            model, _opt(model, cfg.encoder_lr_s2, cfg.lr_head, cfg.weight_decay, cfg.llrd),
            loss_s2, device=device, run_dir=runs_dir / cfg.name / f"fold{fold}" / "s2",
            grad_clip=cfg.grad_clip, seed=cfg.seed + fold,
        )
        print(f"[{cfg.name}] fold {fold+1}: stage2 fit ({cfg.epochs_s2} ep, mixup={cfg.mixup_for(2)})", flush=True)
        t2.fit(lambda g, _df=s2_train: loader_for(_df, g), cfg.epochs_s2, on_batch=on_batch_for(2), progress=progress)

        preds = t2.predict_proba(loader_for(val_df, shuffle=False))
        oof[va_idx] = preds
        kl = kl_divergence(eval_labels[va_idx], preds)
        fold_kls.append(kl)
        print(f"[{cfg.name}] fold {fold+1}: KL = {kl:.4f}", flush=True)
        del model, t1, t2
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    fold_kls = np.array(fold_kls, dtype=np.float32)
    kl_overall = kl_divergence(eval_labels, oof)
    np.savez(cache_path, oof=oof, fold_kls=fold_kls, kl_overall=kl_overall)
    score = oof_score_row(eval_labels, oof)
    print(
        f"[{cfg.name}] class KL: LRDA={score['LRDA']} LPD={score['LPD']} "
        f"Other={score['Other']} p_LRDA={score['p_LRDA']}"
    )
    return {"oof": oof, "fold_kls": fold_kls, "kl_overall": float(kl_overall), "score": score}
