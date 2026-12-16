"""Raw HMS EEG: banana montage, bandpass, BrainBERT STFT / Superlet spectrograms.

The spectrogram-MAE package is otherwise spectrogram-only. BrainBERT (paper 2) needs
the 50 s, 200 Hz windows in ``train_eegs/``. This module is self-contained — it does
not import the project-level ``hms_utils``.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, lfilter, stft
from torch.utils.data import Dataset

from . import paths
from .constants import (
    BANANA_REGION_SLICES,
    BRAINBERT_N_FREQ,
    CLASSES_6,
    EEG_FS,
    EEG_N_SAMPLES,
    EEG_WINDOW_SEC,
    N_BANANA,
    STFT_CLIP,
    STFT_NOVERLAP,
    STFT_NPERSEG,
    SUPERLET_C1,
    SUPERLET_CLIP,
    SUPERLET_DECIM,
    SUPERLET_FMAX,
    SUPERLET_FMIN,
    SUPERLET_ORDER_MAX,
    SUPERLET_ORDER_MIN,
)

# 10–20 electrodes in the HMS parquet, plus EKG (unused by the banana montage).
EEG_CHANNELS = [
    "Fp1", "F3", "C3", "P3", "F7", "T3", "T5", "O1",
    "Fz", "Cz", "Pz",
    "Fp2", "F4", "C4", "P4", "F8", "T4", "T6", "O2",
    "EKG",
]

BANANA_MONTAGE = [
    ("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
    ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
    ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
    ("Fz", "Cz"), ("Cz", "Pz"),
]
BANANA_NAMES = [f"{a}-{b}" for a, b in BANANA_MONTAGE]


def load_eeg(eeg_id: int, data_root: Path | None = None) -> pd.DataFrame:
    """Read one raw EEG parquet (20 columns, 200 Hz)."""
    root = data_root or paths.DATA_ROOT
    return pd.read_parquet(root / "train_eegs" / f"{int(eeg_id)}.parquet")


def apply_banana_montage(eeg_df: pd.DataFrame) -> np.ndarray:
    """``(n_samples, 18)`` bipolar banana montage."""
    n = len(eeg_df)
    out = np.zeros((n, len(BANANA_MONTAGE)), dtype=np.float32)
    for i, (ch_a, ch_b) in enumerate(BANANA_MONTAGE):
        a = eeg_df[ch_a].to_numpy(dtype=np.float32) if ch_a in eeg_df.columns else np.zeros(n, np.float32)
        b = eeg_df[ch_b].to_numpy(dtype=np.float32) if ch_b in eeg_df.columns else np.zeros(n, np.float32)
        diff = a - b
        nan = np.isnan(diff)
        if nan.any():
            mu = np.nanmean(diff)
            diff[nan] = 0.0 if np.isnan(mu) else mu
        out[:, i] = diff
    return out


def butter_bandpass(
    data: np.ndarray, low: float = 0.5, high: float = 40.0, fs: int = EEG_FS, order: int = 2
) -> np.ndarray:
    b, a = butter(order, [low, high], fs=fs, btype="band")
    return lfilter(b, a, data, axis=0).astype(np.float32)


def preprocess_eeg_segment(
    eeg_df: pd.DataFrame,
    offset_seconds: float = 0.0,
    duration_seconds: float = EEG_WINDOW_SEC,
    bandpass_low: float = 0.5,
    bandpass_high: float = 40.0,
    normalize: bool = True,
) -> np.ndarray:
    """Extract a labelled window → banana → bandpass → clip → per-channel z-score.

    Returns ``(n_samples, 18)`` float32, padded/truncated to ``duration * fs``.
    """
    n_target = int(duration_seconds * EEG_FS)
    start = int(offset_seconds * EEG_FS)
    if start + n_target > len(eeg_df):
        start = max(0, (len(eeg_df) - n_target) // 2)
    end = min(start + n_target, len(eeg_df))
    montage = apply_banana_montage(eeg_df.iloc[start:end])
    if montage.shape[0] < n_target:
        montage = np.pad(montage, ((0, n_target - montage.shape[0]), (0, 0)))
    montage = butter_bandpass(montage, bandpass_low, bandpass_high, fs=EEG_FS)
    montage = np.clip(montage, -1024, 1024)
    if normalize:
        mu = montage.mean(axis=0, keepdims=True)
        std = montage.std(axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        montage = (montage - mu) / std
    return montage.astype(np.float32)


def load_eeg_window(
    eeg_id: int,
    offset_seconds: float = 0.0,
    data_root: Path | None = None,
) -> np.ndarray:
    """Load one labelled window, or zeros if the parquet is missing/corrupt."""
    try:
        df = load_eeg(int(eeg_id), data_root=data_root)
        return preprocess_eeg_segment(eeg_df=df, offset_seconds=offset_seconds)
    except Exception:
        return np.zeros((EEG_N_SAMPLES, N_BANANA), dtype=np.float32)


def _zscore_time(mag: np.ndarray) -> np.ndarray:
    """Z-score the last axis (time) of a ``(..., F, T)`` magnitude spectrogram."""
    mu = mag.mean(axis=-1, keepdims=True)
    std = mag.std(axis=-1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return np.nan_to_num((mag - mu) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def stft_spectrogram(
    x: np.ndarray,
    fs: int = EEG_FS,
    nperseg: int = STFT_NPERSEG,
    noverlap: int = STFT_NOVERLAP,
    n_freq: int = BRAINBERT_N_FREQ,
    clip: int = STFT_CLIP,
    zscore: bool = True,
) -> np.ndarray:
    """BrainBERT STFT: ``x (C, T) -> (C, F, T_spec)`` with F = ``n_freq`` (z-scored).

    Vendor settings: ``nperseg=400``, ``noverlap=350``, onesided cutoff 40, drop 10
    edge frames, z-score over time. At 200 Hz the 40 bins span 0–19.5 Hz.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
        squeeze = True
    elif x.ndim == 2:
        squeeze = False
    else:
        raise ValueError(f"expected (T,) or (C, T), got {x.shape}")
    _, _, zxx = stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1)
    mag = np.abs(zxx)[:, :n_freq]
    if clip > 0 and mag.shape[-1] > 2 * clip:
        mag = mag[..., clip:-clip]
    mag = _zscore_time(mag) if zscore else mag.astype(np.float32)
    return mag[0] if squeeze else mag


def superlet_eeg_spectrogram(
    x: np.ndarray,
    fs: int = EEG_FS,
    n_freq: int = BRAINBERT_N_FREQ,
    fmin: float = SUPERLET_FMIN,
    fmax: float = SUPERLET_FMAX,
    order_min: int = SUPERLET_ORDER_MIN,
    order_max: int = SUPERLET_ORDER_MAX,
    c_1: float = SUPERLET_C1,
    decim: int = SUPERLET_DECIM,
    clip: int = SUPERLET_CLIP,
    adaptive: bool = True,
) -> np.ndarray:
    """BrainBERT Superlet: ``x (C, T) -> (C, F, T_spec)``.

    Frequencies are linspace ``[fmin, fmax]`` (40 bins) so the published ``Win``
    matrix still loads. ``fmax`` is 40 Hz for 200 Hz scalp (the iEEG checkpoint
    was trained on 0.1–200 Hz — that domain gap is the transfer experiment).
    """
    from .superlet import superlet_spectrogram as _slt

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
        squeeze = True
    else:
        squeeze = False
    foi = np.linspace(fmin, fmax, n_freq)
    spec = _slt(
        x.T, fs=fs, foi=foi, order_min=order_min, order_max=order_max,
        c_1=c_1, decim=decim, clip=clip, adaptive=adaptive,
    )  # (F, T, C)
    spec = np.transpose(spec, (2, 0, 1))  # (C, F, T)
    return spec[0] if squeeze else spec.astype(np.float32)


def banana_laterality(spec: torch.Tensor, n_delta: int = 8) -> torch.Tensor:
    """``(B, 18, F, T) -> (B, 2)``: LT−RT and LP−RP mean energy in the lowest ``n_delta`` bins."""
    energy = spec[:, :, :n_delta, :].mean(dim=(2, 3))
    lt = energy[:, BANANA_REGION_SLICES["LT"]].mean(dim=1)
    lp = energy[:, BANANA_REGION_SLICES["LP"]].mean(dim=1)
    rt = energy[:, BANANA_REGION_SLICES["RT"]].mean(dim=1)
    rp = energy[:, BANANA_REGION_SLICES["RP"]].mean(dim=1)
    return torch.stack([lt - rt, lp - rp], dim=-1)


def eeg_spectrogram(
    window: np.ndarray,
    frontend: str = "stft",
) -> np.ndarray:
    """``(T, 18)`` window → ``(18, F, T_spec)`` for ``frontend`` in {stft, superlet}."""
    x = np.asarray(window, dtype=np.float32)
    if x.shape[0] != N_BANANA and x.shape[-1] == N_BANANA:
        x = x.T
    if frontend == "stft":
        return stft_spectrogram(x)
    if frontend == "superlet":
        return superlet_eeg_spectrogram(x)
    raise ValueError(f"unknown frontend={frontend!r}; use 'stft' or 'superlet'")


class EegSpecDataset(Dataset):
    """``(eeg spectrogram, soft_label)`` over a metadata frame with ``eeg_id``.

    ``load_fn(eeg_id, offset_seconds) -> (18, F, T)``. Inject a stub in tests.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        load_fn: Callable[..., np.ndarray] | None = None,
        with_label: bool = False,
        soft_classes: Sequence[str] = CLASSES_6,
        frontend: str = "stft",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.frontend = frontend
        self.load_fn = load_fn or (lambda eeg_id, offset_seconds=0.0: eeg_spectrogram(
            load_eeg_window(int(eeg_id), offset_seconds), frontend=frontend
        ))
        self.with_label = with_label
        self.soft_cols = [f"soft_label_{c}" for c in soft_classes]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        x = self.load_fn(int(row["eeg_id"]), float(row.get("eeg_label_offset_seconds", 0) or 0))
        x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if not self.with_label:
            return x
        soft = np.array([row[c] for c in self.soft_cols], dtype=np.float32)
        soft = soft / max(float(soft.sum()), 1e-8)
        return x, torch.from_numpy(soft)
