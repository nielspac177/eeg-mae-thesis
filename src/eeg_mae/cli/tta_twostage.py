"""CLI: TTA a two-stage MAE using per-fold stage-2 checkpoints (no retraining)."""
from __future__ import annotations

import argparse
import csv

from .. import paths
from ..cache import default_loader
from ..constants import CLASSES_6
from ..data import load_train_meta, soft_label_matrix, vote_subset
from ..device import pick_device
from ..heads import MLPHead
from ..metrics import oof_score_row
from ..models import MAEClassifier, SpecMAE, feature_dim
from ..tta import tta_twostage


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="TTA a two-stage MAE from s2 fold checkpoints.")
    p.add_argument("--name", required=True)
    p.add_argument("--enc-dim", type=int, default=256)
    p.add_argument("--enc-heads", type=int, default=8)
    p.add_argument("--pooling", default="mean")
    p.add_argument("--head-depth", type=int, default=3)
    p.add_argument("--head-hidden", type=int, default=512)
    p.add_argument("--laterality", action="store_true")
    p.add_argument("--min-votes-eval", type=int, default=8)
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = pick_device(args.device)
    paths.ensure_dirs()

    def model_factory():
        enc = SpecMAE(enc_dim=args.enc_dim, enc_heads=args.enc_heads)
        in_dim = feature_dim(args.pooling, args.enc_dim, laterality=args.laterality)
        head = MLPHead(in_dim, n_classes=6, depth=args.head_depth, hidden=args.head_hidden, dropout=0.2)
        return MAEClassifier(
            enc, head, pooling=args.pooling, freeze_encoder=False, laterality=args.laterality
        ).to(device)

    meta = load_train_meta()
    eval_meta = vote_subset(meta, args.min_votes_eval)
    labels = soft_label_matrix(eval_meta)
    cache = default_loader()
    print(f"TTA {args.name} ({args.passes} passes) on {device}")
    oof = tta_twostage(
        args.name, model_factory, eval_meta, labels, load_fn=cache, device=device, n_passes=args.passes
    )
    score = oof_score_row(labels, oof)
    print(f"  overall={score['overall']}  LRDA={score['LRDA']}  Other={score['Other']}  p_LRDA={score['p_LRDA']}")

    out = paths.RESULTS_DIR / "mae_levers.csv"
    row = {
        "name": f"{args.name}_tta",
        **score,
        "mixup_s2": "",
        "class_weight": "",
        "laterality": int(args.laterality),
        "encoder_lr_s2": "",
        "epochs_s2": "",
        "llrd": "",
    }
    write_header = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "overall", *CLASSES_6, "p_LRDA",
                                         "mixup_s2", "class_weight", "laterality",
                                         "encoder_lr_s2", "epochs_s2", "llrd"], extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"levers -> {out}")


if __name__ == "__main__":
    main()
