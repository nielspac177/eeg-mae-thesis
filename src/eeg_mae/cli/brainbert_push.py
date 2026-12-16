"""CLI: two-stage BrainBERT on HMS — frozen probe first, then optional fine-tune.

Paper 2 protocol (``docs/brainbert_phase4_plan.md``):

1. Frozen embeddings (``--mode embeddings``) after ``eeg-mae-brainbert-extract``.
2. Frozen encoder on live STFT/Superlet (``--mode frozen``) — slower, no extract needed.
3. Fine-tune encoder + head (``--mode finetune``) with a low encoder LR.

Scored with the same patient-grouped ≥8-vote KL as the spectrogram MAE. The
scientific readout is **per-class KL on LPD and LRDA**, not Sony 0.27.

Example
-------
    eeg-mae-brainbert --mode embeddings --embeddings ~/.cache/eeg_mae/brainbert/emb_stft_pretrained
    eeg-mae-brainbert --mode frozen --frontend stft --checkpoint ~/.cache/eeg_mae/brainbert/pretrained.pt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .. import paths
from ..brainbert import (
    CHANNEL_POOLS,
    BrainBERTClassifier,
    BrainBERTEncoder,
    StubEncoder,
    brainbert_feature_dim,
    load_brainbert_weights,
)
from ..brainbert_train import BrainBERTRunConfig, run_brainbert_oof
from ..cli.extract_brainbert import EmbeddingCache
from ..constants import CLASSES_6
from ..data import load_train_meta
from ..device import pick_device
from ..heads import MLPHead


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Two-stage BrainBERT KL on HMS EEG.")
    p.add_argument("--mode", default="embeddings", choices=["embeddings", "frozen", "finetune"])
    p.add_argument("--frontend", default="stft", choices=["stft", "superlet"])
    p.add_argument("--channel-pool", default="mean", choices=list(CHANNEL_POOLS))
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--init", default="pretrained", choices=["pretrained", "random"])
    p.add_argument("--embeddings", default=None, help="extract dir (required for --mode embeddings)")
    p.add_argument("--name", default=None)
    p.add_argument("--head-depth", type=int, default=2)
    p.add_argument("--head-hidden", type=int, default=256)
    p.add_argument("--laterality", action="store_true")
    p.add_argument("--min-votes-s1", type=int, default=3)
    p.add_argument("--min-votes-eval", type=int, default=8)
    p.add_argument("--epochs-s1", type=int, default=6)
    p.add_argument("--epochs-s2", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--llrd", type=float, default=1.0)
    p.add_argument("--class-weight", default=None, choices=["inv", "inv_sqrt"])
    p.add_argument("--mixup-s2", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    if args.mode == "embeddings" and args.laterality:
        raise SystemExit("--laterality needs spectrograms; use --mode frozen or finetune")

    device = pick_device(args.device)
    paths.ensure_dirs()
    freeze = args.mode != "finetune"
    name = args.name or f"twostage_brainbert_{args.mode}_{args.frontend}_{args.channel_pool}_v{args.min_votes_s1}-{args.min_votes_eval}"

    ckpt = Path(args.checkpoint) if args.checkpoint else paths.BRAINBERT_CKPT

    def make_encoder() -> BrainBERTEncoder:
        enc = BrainBERTEncoder()
        if args.init == "pretrained":
            if not ckpt.exists():
                raise SystemExit(
                    f"BrainBERT checkpoint not found at {ckpt}. "
                    "Download Superlet weights from https://github.com/czlwang/BrainBERT "
                    "or pass --init random."
                )
            stats = load_brainbert_weights(enc, ckpt, strict=False)
            print(f"loaded {ckpt}  missing={len(stats.missing_keys)} unexpected={len(stats.unexpected_keys)}")
        return enc

    in_dim = brainbert_feature_dim(args.channel_pool, laterality=args.laterality)

    def model_factory():
        head = MLPHead(in_dim, n_classes=6, depth=args.head_depth, hidden=args.head_hidden, dropout=0.2)
        if args.mode == "embeddings":
            return BrainBERTClassifier(
                StubEncoder(), head, channel_pool=args.channel_pool, freeze_encoder=True, laterality=False
            ).to(device)
        return BrainBERTClassifier(
            make_encoder(), head, channel_pool=args.channel_pool,
            freeze_encoder=freeze, laterality=args.laterality,
        ).to(device)

    load_fn = None
    use_specaug = args.mode != "embeddings"
    if args.mode == "embeddings":
        emb_dir = Path(args.embeddings) if args.embeddings else (paths.LOCAL_BASE / "brainbert" / f"emb_{args.frontend}_{args.init}")
        load_fn = EmbeddingCache(emb_dir)
        print(f"using cached embeddings at {emb_dir}")

    cfg = BrainBERTRunConfig(
        name=name,
        min_votes_s1=args.min_votes_s1,
        min_votes_eval=args.min_votes_eval,
        epochs_s1=args.epochs_s1,
        epochs_s2=args.epochs_s2,
        mixup_s2=args.mixup_s2,
        class_weight=args.class_weight,
        use_specaugment=use_specaug,
        llrd=args.llrd,
        batch_size=args.batch_size if args.batch_size is not None else (64 if args.mode == "embeddings" else 16),
    )
    print(
        f"BrainBERT '{name}' on {device}: mode={args.mode} frontend={args.frontend} "
        f"pool={args.channel_pool} freeze={freeze} laterality={args.laterality}"
    )
    meta = load_train_meta()
    res = run_brainbert_oof(
        cfg, model_factory, meta, load_fn=load_fn, device=device,
        progress=not args.no_progress, frontend=args.frontend,
    )
    print(
        f"\n=== {name} OOF KL (>= {args.min_votes_eval}-vote) = {res['kl_overall']:.4f} "
        f"(folds {res['fold_kls'].mean():.4f} ± {res['fold_kls'].std():.4f}) ==="
    )
    score = res.get("score") or {}
    print(
        f"    LPD={score.get('LPD')}  LRDA={score.get('LRDA')}  "
        f"Other={score.get('Other')}  p_LRDA={score.get('p_LRDA')}"
    )

    out = paths.RESULTS_DIR / "brainbert.csv"
    write_header = not out.exists()
    row = {
        "name": name,
        "mode": args.mode,
        "frontend": args.frontend,
        "channel_pool": args.channel_pool,
        "init": args.init,
        "min_votes_s1": args.min_votes_s1,
        "min_votes_eval": args.min_votes_eval,
        "kl_overall": round(res["kl_overall"], 4),
        **{c: score.get(c, "") for c in CLASSES_6},
        "p_LRDA": score.get("p_LRDA", ""),
    }
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
