"""BrainBERT Superlet/STFT front-end, encoder, channel pool, and weight loading."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eeg_mae.brainbert import (
    BrainBERTClassifier,
    BrainBERTEncoder,
    brainbert_feature_dim,
    load_brainbert_weights,
)
from eeg_mae.constants import (
    BRAINBERT_HIDDEN,
    BRAINBERT_N_FREQ,
    EEG_FS,
    EEG_N_SAMPLES,
    LATERALITY_DIM,
    N_BANANA,
)
from eeg_mae.heads import MLPHead
from eeg_mae.raw_eeg import (
    EEG_CHANNELS,
    apply_banana_montage,
    banana_laterality,
    eeg_spectrogram,
    stft_spectrogram,
)
from eeg_mae.superlet import superlet_spectrogram


def test_banana_montage_is_bipolar_difference():
    n = 16
    df = pd.DataFrame({ch: np.zeros(n, dtype=np.float32) for ch in EEG_CHANNELS})
    df["Fp1"] = 3.0
    df["F7"] = 1.0
    mont = apply_banana_montage(df)
    assert mont.shape == (n, N_BANANA)
    assert np.allclose(mont[:, 0], 2.0)  # Fp1-F7


def test_stft_shape_and_10hz_peak():
    t = np.arange(EEG_N_SAMPLES) / EEG_FS
    x = np.sin(2 * np.pi * 10.0 * t).astype(np.float32)
    spec = stft_spectrogram(x, zscore=False)
    assert spec.shape[0] == BRAINBERT_N_FREQ
    # 0.5 Hz bins, 10 Hz → bin 20; skip DC. Z-score is skipped: a stationary tone
    # is flat in its bin and would vanish after the BrainBERT time-zscore.
    peak = int(spec[1:].mean(axis=-1).argmax()) + 1
    assert abs(peak - 20) <= 2
    zsc = stft_spectrogram(x, zscore=True)
    assert zsc.shape == spec.shape


def test_stft_multichannel_layout():
    x = np.random.randn(N_BANANA, EEG_N_SAMPLES).astype(np.float32)
    spec = stft_spectrogram(x)
    assert spec.shape[0] == N_BANANA
    assert spec.shape[1] == BRAINBERT_N_FREQ
    assert spec.ndim == 3


def test_eeg_spectrogram_stft_from_window():
    wav = np.random.randn(EEG_N_SAMPLES, N_BANANA).astype(np.float32)
    spec = eeg_spectrogram(wav, frontend="stft")
    assert spec.shape[0] == N_BANANA
    assert spec.shape[1] == BRAINBERT_N_FREQ


def test_superlet_peaks_near_tone_frequency():
    fs = 200
    t = np.arange(fs) / fs  # 1 s, short so FASLT stays cheap
    x = np.sin(2 * np.pi * 10.0 * t).astype(np.float32)
    foi = np.linspace(2.0, 20.0, 8)
    spec = superlet_spectrogram(
        x, fs=fs, foi=foi, order_min=3, order_max=5, c_1=1, decim=4, clip=2, adaptive=True
    )
    assert spec.ndim == 2
    peak_f = foi[spec.mean(axis=1).argmax()]
    assert abs(peak_f - 10.0) <= 4.0


def _tiny_encoder() -> BrainBERTEncoder:
    return BrainBERTEncoder(n_freq=8, hidden_dim=32, nhead=4, num_layers=2, dim_feedforward=64)


def test_encoder_encode_shape():
    enc = _tiny_encoder()
    x = torch.randn(2, 11, 8)
    z = enc.encode(x)
    assert z.shape == (2, 11, 32)
    rec = enc.reconstruct(x)
    assert rec.shape == x.shape


def test_classifier_spectrogram_and_embedding_paths():
    enc = _tiny_encoder()
    head = MLPHead(32, n_classes=6, depth=1, hidden=16)
    clf = BrainBERTClassifier(enc, head, channel_pool="mean", freeze_encoder=True)
    spec = torch.randn(3, N_BANANA, 8, 11)
    logits = clf(spec)
    assert logits.shape == (3, 6)
    emb = torch.randn(3, N_BANANA, 32)
    assert clf(emb).shape == (3, 6)


def test_channel_pool_dims():
    assert brainbert_feature_dim("mean") == BRAINBERT_HIDDEN
    assert brainbert_feature_dim("region") == 4 * BRAINBERT_HIDDEN
    assert brainbert_feature_dim("concat") == N_BANANA * BRAINBERT_HIDDEN
    assert brainbert_feature_dim("mean", laterality=True) == BRAINBERT_HIDDEN + LATERALITY_DIM


def test_region_and_attn_forward():
    enc = _tiny_encoder()
    spec = torch.randn(2, N_BANANA, 8, 9)
    for pool, dim in (("attn", 32), ("region", 128), ("concat", 32 * N_BANANA)):
        head = MLPHead(dim, n_classes=6, depth=1)
        clf = BrainBERTClassifier(enc, head, channel_pool=pool, freeze_encoder=True)
        assert clf(spec).shape == (2, 6)


def test_laterality_sign_and_concat():
    spec = torch.zeros(1, N_BANANA, 8, 5)
    spec[0, 0:4, :8] = 1.0   # LT high
    spec[0, 8:12, :8] = -1.0  # RT low → LT-RT > 0
    lat = banana_laterality(spec)
    assert lat.shape == (1, 2)
    assert lat[0, 0] > 0
    enc = _tiny_encoder()
    head = MLPHead(32 + LATERALITY_DIM, n_classes=6, depth=1)
    clf = BrainBERTClassifier(enc, head, channel_pool="mean", freeze_encoder=True, laterality=True)
    assert clf(spec).shape == (1, 6)


def test_load_weights_roundtrip(tmp_path: Path):
    enc = _tiny_encoder()
    path = tmp_path / "bb.pt"
    torch.save({"model": enc.state_dict()}, path)
    other = _tiny_encoder()
    with torch.no_grad():
        for p in other.parameters():
            p.zero_()
    stats = load_brainbert_weights(other, path, strict=True)
    assert stats.missing_keys == []
    assert torch.allclose(
        enc.state_dict()["input_encoding.in_proj.weight"],
        other.state_dict()["input_encoding.in_proj.weight"],
    )


def test_stub_encoder_embeddings_forward():
    from eeg_mae.brainbert import StubEncoder

    clf = BrainBERTClassifier(
        StubEncoder(32), MLPHead(32, n_classes=6, depth=1), channel_pool="mean", freeze_encoder=True
    )
    assert clf(torch.randn(4, N_BANANA, 32)).shape == (4, 6)
    enc = _tiny_encoder()
    clf = BrainBERTClassifier(enc, MLPHead(32, depth=1), channel_pool="mean", freeze_encoder=True)
    groups = clf.param_groups(encoder_lr=1e-4, head_lr=1e-3)
    assert len(groups) == 1
    assert groups[0]["lr"] == 1e-3
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == sum(p.numel() for p in clf.head.parameters())


def test_finetune_llrd_orders_layer_lrs():
    enc = _tiny_encoder()
    clf = BrainBERTClassifier(enc, MLPHead(32, depth=1), channel_pool="mean", freeze_encoder=False)
    groups = clf.param_groups(encoder_lr=1e-4, head_lr=1e-3, llrd=0.5)
    block_lrs = [g["lr"] for g in groups[1:-1]]  # transformer layers, skip input + head
    assert block_lrs == sorted(block_lrs)
    assert groups[-1]["lr"] == 1e-3
