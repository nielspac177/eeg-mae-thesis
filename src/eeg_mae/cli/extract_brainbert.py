"""CLI: freeze-extract BrainBERT embeddings for every labelled HMS EEG window.

BrainBERT is single-channel. We run it on each of the 18 banana channels, mean-pool
time, and write ``(n, 18, hidden)`` float16 to local disk (idempotent, like the
spectrogram cache). Superlet is the paper front-end and is slow; STFT is the
fast default that still matches the 40-bin ``Win`` matrix.

Do **not** launch this while the MAE lever queue is on MPS.

Example
-------
    eeg-mae-brainbert-extract --frontend stft --checkpoint ~/.cache/eeg_mae/brainbert/pretrained.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import paths
from ..brainbert import BrainBERTEncoder, load_brainbert_weights
from ..constants import BRAINBERT_HIDDEN, N_BANANA
from ..data import load_train_meta, vote_subset
from ..device import pick_device
from ..raw_eeg import eeg_spectrogram, load_eeg_window

INDEX_NAME = "index.json"
DATA_NAME = "embeddings_f16.npy"


def embed_key(eeg_id, offset) -> str:
    return f"{int(eeg_id)}|{round(float(offset), 3)}"


def pairs_from_meta(df) -> list[tuple[int, float]]:
    offs = df.get("eeg_label_offset_seconds")
    out = []
    for i, eid in enumerate(df["eeg_id"].to_numpy()):
        off = 0.0 if offs is None else float(offs.iloc[i] or 0.0)
        out.append((int(eid), off))
    return out


class EmbeddingCache:
    """``(eeg_id, offset) -> (18, hidden)`` float32 from a finished extract."""

    def __init__(self, cache_dir: Path) -> None:
        cache_dir = Path(cache_dir)
        self.index = {k: i for i, k in enumerate(json.loads((cache_dir / INDEX_NAME).read_text()))}
        self.data = np.load(cache_dir / DATA_NAME, mmap_mode="r")

    def __call__(self, eeg_id, offset_seconds: float = 0.0) -> np.ndarray:
        key = embed_key(eeg_id, offset_seconds)
        if key not in self.index:
            raise KeyError(f"BrainBERT embedding missing for {key}")
        return np.asarray(self.data[self.index[key]], dtype=np.float32)


def _open_emb(path: Path, n: int) -> np.ndarray:
    """Memmap of shape ``(n, 18, hidden)``. Creates or reuses; grows if short."""
    if path.exists():
        mm = np.load(path, mmap_mode="r+")
        if mm.shape[0] >= n and mm.shape[1:] == (N_BANANA, BRAINBERT_HIDDEN):
            return mm
        old = np.array(mm)
        del mm
        path.unlink()
        mm = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(n, N_BANANA, BRAINBERT_HIDDEN)
        )
        mm[: old.shape[0]] = old[: min(old.shape[0], n)]
        return mm
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(n, N_BANANA, BRAINBERT_HIDDEN)
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Extract frozen BrainBERT embeddings for HMS EEG windows.")
    p.add_argument("--frontend", default="stft", choices=["stft", "superlet"])
    p.add_argument("--checkpoint", default=None, help="Wang et al. 2023 weights; omit with --init random")
    p.add_argument("--init", default="pretrained", choices=["pretrained", "random"])
    p.add_argument("--min-votes", type=int, default=3, help="extract every window used in stage 1")
    p.add_argument("--name", default=None, help="subdir under ~/.cache/eeg_mae/brainbert/")
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="smoke: only the first N windows")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    name = args.name or f"emb_{args.frontend}_{args.init}"
    cache_dir = paths.LOCAL_BASE / "brainbert" / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = cache_dir / DATA_NAME
    index_path = cache_dir / INDEX_NAME

    filled_path = cache_dir / "filled.json"
    filled = set(json.loads(filled_path.read_text())) if filled_path.exists() else set()

    enc = BrainBERTEncoder()
    ckpt = Path(args.checkpoint) if args.checkpoint else paths.BRAINBERT_CKPT
    if args.init == "pretrained":
        if not ckpt.exists():
            raise SystemExit(
                f"BrainBERT checkpoint not found at {ckpt}. Download the Superlet weights from "
                "https://github.com/czlwang/BrainBERT and set EEG_MAE_BRAINBERT_CKPT, "
                "or pass --init random for an architecture-only ablation."
            )
        stats = load_brainbert_weights(enc, ckpt, strict=False)
        missing = getattr(stats, "missing_keys", [])
        print(f"loaded {ckpt}  missing={len(missing)} unexpected={len(getattr(stats, 'unexpected_keys', []))}")
        if missing:
            print(f"  missing (first 8): {missing[:8]}")
    enc.eval().to(device)

    meta = vote_subset(load_train_meta(), args.min_votes)
    pairs = pairs_from_meta(meta)
    uniq, ordered = set(), []
    for eid, off in pairs:
        k = embed_key(eid, off)
        if k not in uniq:
            uniq.add(k)
            ordered.append((eid, off, k))
    if args.limit is not None:
        ordered = ordered[: args.limit]
    final_keys = [k for _, _, k in ordered]
    n_todo = sum(1 for *_, k in ordered if k not in filled)
    print(
        f"BrainBERT extract '{name}' on {device}: {len(filled)} cached, "
        f"{n_todo} to run, frontend={args.frontend}"
    )

    mm = _open_emb(data_path, len(ordered))
    with torch.no_grad():
        for i, (eid, off, k) in enumerate(ordered):
            if k in filled:
                continue
            wav = load_eeg_window(eid, off)
            spec = eeg_spectrogram(wav, frontend=args.frontend)
            frames = torch.from_numpy(spec).permute(0, 2, 1).to(device)
            row = enc.encode(frames).mean(dim=1).cpu().numpy()
            mm[i] = row.astype(np.float16)
            filled.add(k)
            if len(filled) % 50 == 0 or len(filled) == len(ordered):
                mm.flush()
                filled_path.write_text(json.dumps(sorted(filled)))
                print(f"  {len(filled)} / {len(ordered)}  last={k}", flush=True)

    mm.flush()
    if filled >= set(final_keys):
        index_path.write_text(json.dumps(final_keys))
        print(f"embeddings -> {cache_dir}  n={len(final_keys)}")
    else:
        filled_path.write_text(json.dumps(sorted(filled)))
        print(f"partial extract: {len(filled)} / {len(ordered)}  (index.json written when complete)")


if __name__ == "__main__":
    main()
