"""Epileptiform-vs-seizure metrics: the paper's primary scientific claim."""
import numpy as np

from eeg_mae.ensemble import arithmetic_mean, weighted_blend
from eeg_mae.metrics import (
    argmax_confusion,
    grouped_kl,
    leak_mass,
    mean_by_hard,
    per_class_kl,
    row_entropy,
)


def _onehot(ids, n_classes=6):
    y = np.zeros((len(ids), n_classes))
    y[np.arange(len(ids)), ids] = 1.0
    return y


def test_grouped_kl_seizure_easier_than_epileptiform():
    # 0=SZ, 1=LPD, 3=LRDA. Perfect seizures; LPD fully confused with LRDA.
    yt = _onehot([0, 0, 1, 1])
    yp = _onehot([0, 0, 3, 3])
    g = grouped_kl(yt, yp)
    assert g["Seizure"] < 1e-6
    assert g["Epileptiform"] > 1.0
    assert np.isnan(g["Other"])


def test_leak_mass_lpd_to_lrda():
    yt = _onehot([1, 1])
    yp = np.array([[0, 0.2, 0, 0.8, 0, 0], [0, 0.1, 0, 0.9, 0, 0]], dtype=float)
    assert abs(leak_mass(yt, yp, "LPD", "LRDA") - 0.85) < 1e-9


def test_per_class_kl_isolates_hard_class():
    yt = _onehot([0, 1])
    yp = _onehot([0, 3])
    pc = per_class_kl(yt, yp)
    assert pc[0] < 1e-6  # Seizure
    assert pc[1] > 1.0  # LPD
    assert np.isnan(pc[2])


def test_mean_by_hard_recovers_class_prototype():
    yt = _onehot([0, 0, 3])
    arr = np.array([[1.0, 0], [0.5, 0], [0, 1.0]])
    mu = mean_by_hard(yt, arr)
    assert abs(mu[0, 0] - 0.75) < 1e-9
    assert abs(mu[3, 1] - 1.0) < 1e-9
    assert np.isnan(mu[1, 0])


def test_argmax_confusion_and_entropy():
    yt = _onehot([0, 3])
    yp = _onehot([0, 1])
    cm = argmax_confusion(yt, yp)
    assert cm[0, 0] == 1
    assert cm[3, 1] == 1
    assert row_entropy(yt).max() < 1e-9


def test_weighted_blend_of_identical_members_is_identity():
    rng = np.random.default_rng(0)
    p = rng.random((12, 6))
    p = p / p.sum(axis=1, keepdims=True)
    _, blend, kl = weighted_blend({"a": p, "b": p.copy()}, p)
    assert abs(kl) < 1e-9
    assert np.allclose(blend, p)
    assert np.max(np.abs(arithmetic_mean(np.stack([p, p])) - p)) < 1e-9
