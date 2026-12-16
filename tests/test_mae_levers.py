"""Laterality token, class-weighted KL, and LLRD groups for the MAE levers."""
import numpy as np
import torch

from eeg_mae.constants import LATERALITY_DIM, SPEC_C, SPEC_F, SPEC_T
from eeg_mae.heads import MLPHead
from eeg_mae.losses import SoftLabelKLLoss, class_weights_from_soft
from eeg_mae.models import MAEClassifier, SpecMAE, feature_dim, laterality_features


def test_laterality_features_sign():
    x = torch.zeros(2, SPEC_C, SPEC_F, SPEC_T)
    x[0, 0, :10] = 1.0   # LL high
    x[0, 1, :10] = -1.0  # RL low -> LL-RL > 0
    x[1, 2, :10] = -1.0  # LP low
    x[1, 3, :10] = 1.0   # RP high -> LP-RP < 0
    feat = laterality_features(x)
    assert feat.shape == (2, LATERALITY_DIM)
    assert feat[0, 0] > 0
    assert feat[1, 1] < 0


def test_feature_dim_laterality_adds_two():
    assert feature_dim("mean", 256) == 256
    assert feature_dim("mean", 256, laterality=True) == 256 + LATERALITY_DIM
    assert feature_dim("concat", 256, laterality=True) == 512 + LATERALITY_DIM


def test_classifier_laterality_forward_shape():
    enc = SpecMAE(enc_dim=64, enc_depth=2, enc_heads=4, dec_dim=64, dec_depth=1, dec_heads=4)
    head = MLPHead(64 + LATERALITY_DIM, n_classes=6, depth=2, hidden=32)
    clf = MAEClassifier(enc, head, pooling="mean", laterality=True)
    out = clf(torch.randn(3, SPEC_C, SPEC_F, SPEC_T))
    assert out.shape == (3, 6)


def test_class_weights_upweight_rare_class():
    y = np.zeros((10, 6))
    y[:9, 5] = 1.0  # Other
    y[9, 3] = 1.0   # LRDA
    w = class_weights_from_soft(y, mode="inv_sqrt")
    assert w[3] > w[5]
    assert abs(float(w.mean()) - 1.0) < 1e-6


def test_class_weighted_loss_matches_unweighted_when_weights_are_one():
    logits = torch.randn(8, 6)
    y = torch.softmax(torch.randn(8, 6), dim=-1)
    plain = SoftLabelKLLoss()(logits, y)
    ones = SoftLabelKLLoss(class_weight=torch.ones(6))(logits, y)
    assert torch.allclose(plain, ones, atol=1e-5)


def test_llrd_earlier_blocks_have_lower_lr():
    enc = SpecMAE(enc_dim=64, enc_depth=4, enc_heads=4, dec_dim=64, dec_depth=1, dec_heads=4)
    clf = MAEClassifier(enc, MLPHead(64, depth=1), pooling="mean")
    groups = clf.param_groups(encoder_lr=1e-4, head_lr=1e-3, llrd=0.5)
    block_lrs = [g["lr"] for g in groups[1:5]]
    assert block_lrs == sorted(block_lrs)
    assert groups[-1]["lr"] == 1e-3
    n_params = sum(p.numel() for g in groups for p in g["params"])
    assert n_params == sum(p.numel() for p in clf.parameters())
