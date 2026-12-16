"""CLI: two-stage full-data fine-tuning of the champion MAE (the push toward ~0.30).

Stage 1 on the >=3/4-vote set, stage 2 on the >=8-vote high-quality set, OOF KL on
held-out >=8-vote patients. This is the MAE-centric version of the competition recipe.

Example
-------
    eeg-mae-twostage --pooling mean --epochs-s1 3 --epochs-s2 8 --mixup-s2 0
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from .. import paths
from ..cache import default_loader
from ..constants import CLASSES_6
from ..data import load_train_meta
from ..device import pick_device
from ..heads import MLPHead
from ..models import POOLINGS, MAEClassifier, SpecMAE, feature_dim
from ..twostage import TwoStageConfig, run_twostage_oof

LEVER_FIELDS = [
    "name", "overall", *CLASSES_6, "p_LRDA",
    "mixup_s2", "class_weight", "laterality", "encoder_lr_s2", "epochs_s2", "llrd",
]


def _append_levers(row: dict) -> None:
    out = paths.RESULTS_DIR / "mae_levers.csv"
    if out.exists():
        with out.open() as f:
            seen = {r.get("name") for r in csv.DictReader(f)}
        if row.get("name") in seen:
            return
    write_header = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEVER_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Two-stage full-data MAE fine-tune.")
    p.add_argument("--name", default=None)
    p.add_argument("--enc-dim", type=int, default=256)
    p.add_argument("--enc-heads", type=int, default=8)
    p.add_argument("--pretrained", default="runs/pretrain/mae_d256_h8/snapshots/encoder_ep90.pt")
    p.add_argument("--pooling", default="mean", choices=list(POOLINGS))
    p.add_argument("--head-depth", type=int, default=3)
    p.add_argument("--head-hidden", type=int, default=512)
    p.add_argument("--min-votes-s1", type=int, default=4)
    p.add_argument("--min-votes-eval", type=int, default=8)
    p.add_argument("--epochs-s1", type=int, default=6)
    p.add_argument("--epochs-s2", type=int, default=8)
    p.add_argument("--cnn", default=None, help="timm CNN arch for a CNN two-stage model (e.g. efficientnet_b0)")
    p.add_argument("--lr-head", type=float, default=None, help="override head/base LR (CNNs want ~3e-4)")
    p.add_argument("--encoder-lr-s2", type=float, default=None)
    p.add_argument("--mixup-s1", type=float, default=None)
    p.add_argument("--mixup-s2", type=float, default=None)
    p.add_argument("--class-weight", default=None, choices=["inv", "inv_sqrt"],
                   help="stage-2 class-weighted KL (inv or inv_sqrt frequency)")
    p.add_argument("--laterality", action="store_true",
                   help="concat LL-RL / LP-RP delta energy onto the pooled feature")
    p.add_argument("--llrd", type=float, default=1.0, help="layer-wise LR decay (<1 enables)")
    p.add_argument("--device", default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    paths.ensure_dirs()

    if args.cnn:
        from ..cnn import make_effnet_classifier
        name = args.name or f"twostage_cnn_{args.cnn}_v{args.min_votes_s1}-{args.min_votes_eval}"

        def model_factory():
            return make_effnet_classifier(args.cnn, n_classes=6).to(device)
    else:
        name = args.name or f"twostage_mae_{args.pooling}_v{args.min_votes_s1}-{args.min_votes_eval}"
        snap = Path(args.pretrained)
        if not snap.is_absolute():
            parts = snap.parts
            snap = paths.RUNS_DIR.joinpath(*parts[1:]) if parts and parts[0] == "runs" else paths.REPO_ROOT / snap

        def model_factory():
            enc = SpecMAE(enc_dim=args.enc_dim, enc_heads=args.enc_heads)
            enc.load_state_dict(torch.load(snap, map_location=device, weights_only=False)["state_dict"])
            in_dim = feature_dim(args.pooling, args.enc_dim, laterality=args.laterality)
            head = MLPHead(in_dim, n_classes=6, depth=args.head_depth, hidden=args.head_hidden, dropout=0.2)
            return MAEClassifier(
                enc, head, pooling=args.pooling, freeze_encoder=False, laterality=args.laterality
            ).to(device)

    cfg = TwoStageConfig(
        name=name, min_votes_s1=args.min_votes_s1, min_votes_eval=args.min_votes_eval,
        epochs_s1=args.epochs_s1, epochs_s2=args.epochs_s2,
        mixup_s1=args.mixup_s1, mixup_s2=args.mixup_s2,
        class_weight=args.class_weight, llrd=args.llrd,
    )
    if args.lr_head is not None:
        cfg.lr_head = args.lr_head
    if args.encoder_lr_s2 is not None:
        cfg.encoder_lr_s2 = args.encoder_lr_s2
    print(
        f"Two-stage '{name}' on {device}: stage1>={args.min_votes_s1}v, "
        f"stage2/eval>={args.min_votes_eval}v  mixup_s2={cfg.mixup_for(2)}  "
        f"class_weight={cfg.class_weight}  laterality={args.laterality}  llrd={cfg.llrd}"
    )
    meta = load_train_meta()
    cache = default_loader()
    res = run_twostage_oof(cfg, model_factory, meta, load_fn=cache, device=device, progress=not args.no_progress)
    print(f"\n=== {name} OOF KL (>= {args.min_votes_eval}-vote eval) = {res['kl_overall']:.4f} "
          f"(folds {res['fold_kls'].mean():.4f} ± {res['fold_kls'].std():.4f}) ===")
    score = res.get("score") or {}
    print(f"    LRDA={score.get('LRDA')}  Other={score.get('Other')}  p_LRDA={score.get('p_LRDA')}")

    out = paths.RESULTS_DIR / "twostage.csv"
    write_header = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "backbone", "min_votes_s1", "min_votes_eval", "kl_overall"])
        if write_header:
            w.writeheader()
        w.writerow({"name": name, "backbone": args.cnn or f"mae_{args.pooling}",
                    "min_votes_s1": args.min_votes_s1,
                    "min_votes_eval": args.min_votes_eval, "kl_overall": round(res["kl_overall"], 4)})
    print(f"results -> {out}")

    lever = {
        "name": name,
        **score,
        "mixup_s2": cfg.mixup_for(2),
        "class_weight": cfg.class_weight or "",
        "laterality": int(args.laterality),
        "encoder_lr_s2": cfg.encoder_lr_s2,
        "epochs_s2": cfg.epochs_s2,
        "llrd": cfg.llrd,
    }
    _append_levers(lever)
    print(f"levers -> {paths.RESULTS_DIR / 'mae_levers.csv'}")


if __name__ == "__main__":
    main()
