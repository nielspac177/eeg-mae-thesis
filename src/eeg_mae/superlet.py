"""Multiplicative / fractional-adaptive Superlet transform (Moca et al. 2021).

Ported from the BrainBERT vendor file ``preprocessors/superlet.py`` (Gregor Mönke /
tensionhead), which is the implementation Wang et al. 2023 actually call. Kept as a
dependency-free numpy/scipy module so we do not import their Hydra/fairseq stack.

A superlet is a set of Morlet wavelets with increasing cycle counts; the transform is
the geometric mean of those CWTs. BrainBERT uses the **adaptive** (FASLT) variant.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def scale_from_period(period: np.ndarray | float) -> np.ndarray:
    """Morlet scale for this formulation (w0 = 1): ``s(f) = 1 / (2 π f)``."""
    return np.asarray(period, dtype=np.float64) / (2.0 * np.pi)


class MorletSL:
    """Moca et al. Morlet: admissibility is on cycle count ``c_i``, not central freq."""

    def __init__(self, c_i: float = 3, k_sd: float = 5) -> None:
        self.c_i = float(c_i)
        self.k_sd = float(k_sd)

    def __call__(self, t: np.ndarray, s: float = 1.0) -> np.ndarray:
        ts = t / s
        b_c = self.k_sd / (s * self.c_i * (2 * np.pi) ** 1.5)
        envelope = np.exp(-0.5 * (self.k_sd * ts / (2 * np.pi * self.c_i)) ** 2)
        return b_c * np.exp(1j * ts) * envelope


def _support(scale: float, dt: float, cycles: float) -> np.ndarray:
    m = 10 * scale * cycles / dt
    return np.arange((-m + 1) / 2.0, (m + 1) / 2.0) * dt


def _cwt(data: np.ndarray, wavelet: MorletSL, scales: np.ndarray, dt: float) -> np.ndarray:
    """CWT with time on axis 0. ``data`` may have extra trailing dimensions (channels)."""
    out = np.zeros((len(scales),) + data.shape, dtype=np.complex64)
    slices: list[slice | None] = [None] * data.ndim
    slices[0] = slice(None)
    for i, scale in enumerate(scales):
        t = _support(scale, dt, wavelet.c_i)
        norm = dt ** 0.5 / (4 * np.pi)
        wav = (norm * wavelet(t, scale)).astype(np.complex64)
        out[i] = fftconvolve(data, wav[tuple(slices)], mode="same")
    return out


def _adaptive_order(freq: np.ndarray, order_min: int, order_max: int) -> np.ndarray:
    f_min, f_max = float(freq[0]), float(freq[-1])
    if f_min >= f_max:
        raise ValueError("frequencies of interest must be strictly increasing")
    return order_min + (order_max - order_min) * (freq - f_min) / (f_max - f_min)


def multiplicative_slt(
    data: np.ndarray,
    fs: float,
    scales: np.ndarray,
    order_max: int,
    order_min: int = 1,
    c_1: float = 3,
) -> np.ndarray:
    dt = 1.0 / fs
    cycles = c_1 * np.arange(order_min, order_max + 1)
    order_num = order_max + 1 - order_min
    sl = [MorletSL(c) for c in cycles]
    gmean = _cwt(data, sl[0], scales, dt)
    gmean = np.power(gmean, 1 / order_num)
    for wav in sl[1:]:
        gmean *= np.power(_cwt(data, wav, scales, dt), 1 / order_num)
    return gmean


def faslt(
    data: np.ndarray,
    fs: float,
    scales: np.ndarray,
    order_max: int,
    order_min: int = 1,
    c_1: float = 3,
) -> np.ndarray:
    """Fractional adaptive superlet transform (BrainBERT ``adaptive=True``)."""
    dt = 1.0 / fs
    foi = 1.0 / (2 * np.pi * scales)
    orders = _adaptive_order(foi, order_min, order_max)
    orders_int = np.int32(np.floor(orders))
    cycles = c_1 * np.unique(orders_int)
    sl = [MorletSL(c) for c in cycles]
    exponents = 1.0 / (orders - order_min + 1)
    order_jumps = np.where(np.diff(orders_int))[0]
    alphas = orders % np.maximum(orders_int, 1)

    gmean = _cwt(data, sl[0], scales, dt)
    gmean = np.power(gmean.T, exponents).T
    last_jump = 1
    for i, jump in enumerate(order_jumps):
        scales_o = scales[last_jump:]
        next_spec = _cwt(data, sl[i + 1], scales_o, dt)
        span = slice(last_jump, jump + 1)
        gmean[span] *= np.power(
            next_spec[: jump - last_jump + 1].T,
            alphas[span] * exponents[span],
        ).T
        gmean[jump + 1 :] *= np.power(next_spec[jump - last_jump + 1 :].T, exponents[jump + 1 :]).T
        last_jump = jump + 1
    return gmean


def superlet(
    data: np.ndarray,
    fs: float,
    scales: np.ndarray,
    order_max: int,
    order_min: int = 1,
    c_1: float = 3,
    adaptive: bool = True,
) -> np.ndarray:
    """``data`` has time on axis 0. Returns complex spectrogram ``(n_freq, T, ...)``."""
    if adaptive:
        return faslt(data, fs, scales, order_max, order_min, c_1)
    return multiplicative_slt(data, fs, scales, order_max, order_min, c_1)


def superlet_spectrogram(
    x: np.ndarray,
    fs: float,
    foi: np.ndarray,
    *,
    order_min: int = 3,
    order_max: int = 30,
    c_1: float = 1,
    decim: int = 50,
    clip: int = 5,
    adaptive: bool = True,
) -> np.ndarray:
    """Magnitude Superlet, z-scored per frequency, BrainBERT layout ``(n_freq, n_time)``.

    ``x`` is 1-D (samples,) or 2-D ``(samples, channels)``. Multi-channel returns
    ``(n_freq, n_time, n_channels)``.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    elif x.ndim == 2:
        squeeze = False
    else:
        raise ValueError(f"expected (T,) or (T, C), got {x.shape}")
    foi = np.asarray(foi, dtype=np.float64)
    scales = scale_from_period(1.0 / foi)
    spec = np.abs(superlet(x, fs, scales, order_max, order_min, c_1, adaptive=adaptive))
    spec = spec[:, :: max(int(decim), 1)]
    if clip > 0 and spec.shape[1] > 2 * clip:
        spec = spec[:, clip:-clip]
    # z-score along time (axis=1) per frequency (and channel)
    mean = spec.mean(axis=1, keepdims=True)
    std = spec.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    spec = np.nan_to_num((spec - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    if squeeze:
        return spec[..., 0]
    return spec.astype(np.float32)
