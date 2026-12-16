"""Inference checks: leakage, estimand weighting, and exact bin endpoints."""
import numpy as np
import pytest

from eeg_mae.paper_stats import cluster_interval, nested_prior, reliability_bins, pick_examples


def test_cluster_bootstrap_keeps_window_weighting_and_whole_patients():
    # Two patients: resamples AA, AB, BB have means 0, 9, 10.
    values = np.r_[0., np.full(9, 10.)]
    patients = np.r_[0, np.ones(9)]
    mean, lo, hi = cluster_interval(values, patients, n_boot=1000, seed=0)
    assert (mean, lo, hi) == (9., 0., 10.)


def test_held_out_label_changes_cannot_change_own_prior_fit():
    p = np.full((20, 6), 1/6)
    y = np.zeros_like(p)
    y[:, 3] = 1
    folds = np.repeat(np.arange(5), 4)
    grid = {3: [.5, 1., 4.], 5: [.5, 1., 2.]}
    a, sa = nested_prior(p, y, folds, grid)
    changed = y.copy()
    changed[folds == 0] = [0, 0, 0, 0, 0, 1]
    b, sb = nested_prior(p, changed, folds, grid)
    np.testing.assert_array_equal(a[folds == 0], b[folds == 0])
    assert sa[0] == sb[0]


def test_reliability_includes_pure_targets_and_internal_edges_once():
    x = np.array([0, .5, 1.])
    table = reliability_bins(x, x, [0, .5, 1])
    assert table.n.tolist() == [1, 2]


def test_strict_laterality_picker_refuses_nonexistent_example():
    y = np.tile([0, 0, 0, 1, 0, 0], (5, 1))
    with pytest.raises(ValueError, match="No eligible example"):
        pick_examples(y, y, y, np.ones(5), strict_laterality=True)
