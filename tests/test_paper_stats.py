"""Patient-clustered statistics, nested prior, and example picking for the paper."""
import numpy as np

from eeg_mae.paper_stats import (
    entropy_by_class,
    nested_prior,
    paired_patient_test,
    patient_bootstrap,
    pick_examples,
    reliability_bins,
    scale_probs,
    slice_kl,
)


def _probs(n, seed):
    rng = np.random.default_rng(seed)
    p = rng.random((n, 6))
    return p / p.sum(axis=1, keepdims=True)


def test_patient_bootstrap_brackets_mean_and_is_clustered():
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(20), 10)
    hard = rng.integers(0, 6, 200)
    kl = rng.random(200) + patients / 20.0  # strong patient effect
    out = patient_bootstrap(kl, patients, hard, n_boot=300, seed=1)
    m, lo, hi = out["overall"]
    assert lo <= m <= hi
    assert abs(m - kl.mean()) < 1e-9
    assert set(out) == {"overall", "Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"}
    # Clustered CI must be wider than a naive window-level CI under a patient effect.
    naive = np.array([rng.choice(kl, len(kl)).mean() for _ in range(300)])
    assert (hi - lo) > np.quantile(naive, 0.975) - np.quantile(naive, 0.025)


def test_paired_patient_test_detects_consistent_win():
    patients = np.repeat(np.arange(30), 5)
    a = np.full(150, 0.5)
    b = a + 0.2 + np.tile(np.linspace(-0.05, 0.05, 5), 30)
    out = paired_patient_test(a, b, patients, np.ones(150, bool))
    assert out["n_patients"] == 30
    assert out["wilcoxon_p"] < 1e-3
    assert out["frac_a_better"] == 1.0
    assert out["diff_lo"] > 0
    assert abs(out["mean_diff"] - 0.2) < 1e-9


def test_paired_patient_test_drops_patients_without_masked_windows():
    patients = np.repeat(np.arange(4), 3)
    a = np.zeros(12)
    b = np.ones(12)
    mask = patients < 2
    out = paired_patient_test(a, b, patients, mask)
    assert out["n_patients"] == 2


def test_scale_probs_renormalises():
    p = _probs(10, 0)
    q = scale_probs(p, {5: 0.5, 3: 2.0})
    assert np.allclose(q.sum(axis=1), 1.0)
    assert np.all(q[:, 5] < p[:, 5])
    assert np.all(q[:, 3] > p[:, 3])


def test_nested_prior_picks_scale_from_training_folds_only():
    labels = np.zeros((100, 6))
    labels[:, 3] = 1.0  # every window is pure LRDA
    oof = np.full((100, 6), 1 / 6)
    folds = np.repeat(np.arange(5), 20)
    grid = {3: np.array([1.0, 2.0, 4.0])}
    adj, scales = nested_prior(oof, labels, folds, grid)
    assert len(scales) == 5 and all(s[3] == 4.0 for s in scales)
    assert np.all(adj[:, 3] > oof[:, 3])
    assert np.allclose(adj.sum(axis=1), 1.0)


def test_reliability_entropy_slices_shapes():
    labels, oof = _probs(50, 1), _probs(50, 2)
    rb = reliability_bins(labels[:, 3], oof[:, 3], np.linspace(0, 1, 6))
    assert list(rb.columns) == ["bin_lo", "bin_hi", "n", "expert_mean", "pred_mean"]
    assert rb["n"].sum() == 50
    ent = entropy_by_class(labels, oof)
    assert set(ent["class"]) == {"Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other", "all"}
    assert list(ent.columns) == ["class", "n", "target_entropy", "pred_entropy"]
    sk = np.random.default_rng(3).random(50)
    sl = slice_kl(sk, np.arange(50), np.array([0, 25, 50]))
    assert sl["n"].tolist() == [25, 25]
    assert list(sl.columns) == ["bin_lo", "bin_hi", "n", "kl"]


def test_pick_examples_returns_three_distinct_rows():
    labels, mae, cnn = _probs(300, 5), _probs(300, 6), _probs(300, 7)
    agr = labels.max(axis=1)
    out = pick_examples(labels, mae, cnn, agr, min_agreement=0.0)
    assert set(out) == {"mae_win_lrda", "cnn_win_seizure", "lrda_other_dump"}
    assert len(set(out.values())) == 3
