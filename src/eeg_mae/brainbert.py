"""BrainBERT encoder (Wang et al., ICLR 2023) and the HMS multi-channel wrapper.

Vendor repo: https://github.com/czlwang/BrainBERT — we reimplement the encoder so
the package does not depend on their Hydra stack. Module names match
``MaskedTFModel`` so a released checkpoint can load with ``strict=False``.

Architecture (``conf/model/superlet2vec_model.yaml`` / ``masked_tf_model_large``):

    Linear(40 → 768) + sinusoidal PE + LayerNorm + Dropout
    → TransformerEncoder × 6 (12 heads, FFN 3072, GELU)
    → optional spectrogram prediction head (pretraining only)

Input layout: each **time frame** is a 40-bin frequency vector, ``(B, T, 40)``.
BrainBERT is single-channel; :class:`BrainBERTClassifier` runs the encoder per
banana channel and pools across the 18 channels.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from .constants import (
    BANANA_REGION_SLICES,
    BRAINBERT_DROPOUT,
    BRAINBERT_FF,
    BRAINBERT_HEADS,
    BRAINBERT_HIDDEN,
    BRAINBERT_LAYERS,
    BRAINBERT_N_FREQ,
    LATERALITY_DIM,
    N_BANANA,
)
from .raw_eeg import banana_laterality

CHANNEL_POOLS = ("mean", "attn", "region", "concat")


class StubEncoder(nn.Module):
    """Hidden-dim holder for ``--mode embeddings`` (no Transformer allocated)."""

    def __init__(self, hidden_dim: int = BRAINBERT_HIDDEN) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim


class PositionalEncoding(nn.Module):
    """Sinusoidal PE, BrainBERT ``models/transformer_encoder_input.py``."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.pe[:, : seq.size(1)]
        return seq + pos, pos


class TransformerEncoderInput(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = BRAINBERT_DROPOUT) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.positional_encoding = PositionalEncoding(hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, specs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        specs, pos = self.positional_encoding(self.in_proj(specs))
        return self.dropout(self.layer_norm(specs)), pos


class SpecPredictionHead(nn.Module):
    """Linear → GELU → LayerNorm → Linear back to ``n_freq`` (pretraining only)."""

    def __init__(self, hidden_dim: int, n_freq: int) -> None:
        super().__init__()
        self.hidden_layer = nn.Linear(hidden_dim, hidden_dim)
        self.act_fn = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, n_freq)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output(self.layer_norm(self.act_fn(self.hidden_layer(hidden))))


class BrainBERTEncoder(nn.Module):
    """Single-channel BrainBERT. ``forward`` encodes; ``reconstruct`` is the SSL head."""

    def __init__(
        self,
        n_freq: int = BRAINBERT_N_FREQ,
        hidden_dim: int = BRAINBERT_HIDDEN,
        nhead: int = BRAINBERT_HEADS,
        num_layers: int = BRAINBERT_LAYERS,
        dim_feedforward: int = BRAINBERT_FF,
        dropout: float = BRAINBERT_DROPOUT,
    ) -> None:
        super().__init__()
        self.n_freq = n_freq
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_encoding = TransformerEncoderInput(input_dim=n_freq, hidden_dim=hidden_dim, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        try:
            self.transformer = nn.TransformerEncoder(
                layer, num_layers=num_layers, enable_nested_tensor=False
            )
        except TypeError:
            self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.spec_prediction_head = SpecPredictionHead(hidden_dim, n_freq)

    def encode(self, specs: torch.Tensor) -> torch.Tensor:
        """``(B, T, F) -> (B, T, hidden)`` contextual embeddings (no mask)."""
        x, _ = self.input_encoding(specs)
        return self.transformer(x)

    def reconstruct(self, specs: torch.Tensor) -> torch.Tensor:
        return self.spec_prediction_head(self.encode(specs))

    def forward(self, specs: torch.Tensor) -> torch.Tensor:
        return self.encode(specs)


def _unwrap_state_dict(obj) -> dict:
    if isinstance(obj, dict):
        if any(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
        for k in ("state_dict", "model", "model_state_dict", "net", "encoder"):
            if k in obj:
                return _unwrap_state_dict(obj[k])
    raise ValueError("could not find a tensor state_dict in the checkpoint")


def _strip_prefix(key: str) -> str:
    for p in ("module.", "model.", "encoder."):
        if key.startswith(p):
            return _strip_prefix(key[len(p) :])
    return key


def load_brainbert_weights(encoder: BrainBERTEncoder, path: str | Path, *, strict: bool = False) -> dict:
    """Load a vendor or native checkpoint. Returns ``load_state_dict`` stats."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    raw = _unwrap_state_dict(ckpt)
    if any(k.startswith("encoder.") for k in raw):
        mapped = {k[len("encoder.") :]: v for k, v in raw.items() if k.startswith("encoder.")}
    else:
        mapped = {_strip_prefix(k): v for k, v in raw.items()}
    mapped = {_strip_prefix(k): v for k, v in mapped.items()}
    return encoder.load_state_dict(mapped, strict=strict)


class ChannelAttnPool(nn.Module):
    """Learned attention over the 18 banana channels (trains even if the encoder is frozen)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        w = self.score(tokens).softmax(dim=1)
        return (w * tokens).sum(dim=1)


def brainbert_feature_dim(channel_pool: str, hidden_dim: int = BRAINBERT_HIDDEN, laterality: bool = False) -> int:
    if channel_pool == "mean":
        d = hidden_dim
    elif channel_pool == "attn":
        d = hidden_dim
    elif channel_pool == "region":
        d = 4 * hidden_dim  # LT, LP, RT, RP (midline dropped)
    elif channel_pool == "concat":
        d = N_BANANA * hidden_dim
    else:
        raise ValueError(f"unknown channel_pool={channel_pool!r}; use one of {CHANNEL_POOLS}")
    if laterality:
        d += LATERALITY_DIM
    return d


class BrainBERTClassifier(nn.Module):
    """Per-channel BrainBERT + channel pool + :class:`~eeg_mae.heads.MLPHead`.

    ``spec`` is ``(B, 18, F, T)`` — the same layout SpecAugment expects. The encoder
    sees ``(B*18, T, F)``. ``freeze_encoder=True`` is the Phase-4 frozen-probe
    baseline; unfreeze with a low encoder LR for fine-tune.
    """

    def __init__(
        self,
        encoder: BrainBERTEncoder,
        head: nn.Module,
        channel_pool: str = "mean",
        freeze_encoder: bool = True,
        laterality: bool = False,
    ) -> None:
        super().__init__()
        if channel_pool not in CHANNEL_POOLS:
            raise ValueError(f"unknown channel_pool={channel_pool!r}; use one of {CHANNEL_POOLS}")
        self.encoder = encoder
        self.head = head
        self.channel_pool = channel_pool
        self.freeze_encoder = freeze_encoder
        self.laterality = laterality
        self.attn_pool = ChannelAttnPool(encoder.hidden_dim) if channel_pool == "attn" else None
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def _pool_channels(self, z: torch.Tensor) -> torch.Tensor:
        """``z`` is ``(B, 18, hidden)`` after mean-pooling time."""
        if self.channel_pool == "mean":
            return z.mean(dim=1)
        if self.channel_pool == "attn":
            return self.attn_pool(z)
        if self.channel_pool == "concat":
            return z.reshape(z.size(0), -1)
        # region: drop midline, mean within LT/LP/RT/RP, concat
        parts = [z[:, sl].mean(dim=1) for name, sl in BANANA_REGION_SLICES.items() if name != "ML"]
        return torch.cat(parts, dim=-1)

    def encode_window(self, spec: torch.Tensor) -> torch.Tensor:
        """``(B, 18, F, T) -> (B, 18, hidden)`` mean-pooled over time."""
        b, c, f, t = spec.shape
        frames = spec.permute(0, 1, 3, 2).reshape(b * c, t, f)  # (B*C, T, F)
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                tok = self.encoder.encode(frames)
        else:
            tok = self.encoder.encode(frames)
        return tok.mean(dim=1).view(b, c, -1)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # Cached frozen embeddings are ``(B, 18, hidden)``; spectrograms are ``(B, 18, F, T)``.
        z = spec if spec.dim() == 3 else self.encode_window(spec)
        feat = self._pool_channels(z)
        if self.laterality:
            if spec.dim() != 4:
                raise ValueError("laterality needs the spectrogram ``(B, 18, F, T)``, not cached embeddings")
            feat = torch.cat([feat, banana_laterality(spec)], dim=-1)
        return self.head(feat)

    def _head_params(self):
        params = list(self.head.parameters())
        if self.attn_pool is not None:
            params += list(self.attn_pool.parameters())
        return params

    def param_groups(self, encoder_lr: float, head_lr: float, llrd: float = 1.0):
        """Discriminative LR. Frozen encoder params are omitted.

        ``llrd < 1`` decays earlier Transformer layers the same way as the MAE.
        """
        head = {"params": self._head_params(), "lr": head_lr}
        if self.freeze_encoder:
            return [head]
        n = len(self.encoder.transformer.layers)
        if llrd >= 0.999:
            return [
                {"params": [p for p in self.encoder.parameters() if p.requires_grad], "lr": encoder_lr},
                head,
            ]
        groups = [
            {
                "params": list(self.encoder.input_encoding.parameters()),
                "lr": encoder_lr * (llrd ** n),
            }
        ]
        assigned = {id(p) for p in self.encoder.input_encoding.parameters()}
        for i, blk in enumerate(self.encoder.transformer.layers):
            params = list(blk.parameters())
            assigned.update(id(p) for p in params)
            groups.append({"params": params, "lr": encoder_lr * (llrd ** (n - 1 - i))})
        rest = [p for p in self.encoder.parameters() if id(p) not in assigned and p.requires_grad]
        if rest:
            groups.append({"params": rest, "lr": encoder_lr})
        groups.append(head)
        return groups
