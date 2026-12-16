"""Training objectives.

The supervised stage (experiment 1) trains on **soft labels** with KL divergence —
the same objective the Kaggle competition scores — rather than hard cross-entropy.
``nn.KLDivLoss`` expects log-probabilities as input and a probability target, so we
wrap the ``log_softmax`` here to make call sites hard to get wrong.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftLabelKLLoss(nn.Module):
    """KL(target || softmax(logits)) averaged over the batch.

    Parameters
    ----------
    logits
        Raw classifier outputs, shape ``(B, C)``.
    target
        Soft-label distributions, shape ``(B, C)``, each row summing to ~1.
    class_weight
        Optional ``(C,)`` weights. The per-sample KL is multiplied by
        ``class_weight[argmax(target)]``. Weights should have mean 1 so the
        loss scale matches the unweighted metric.

    This is the differentiable training analogue of :func:`eeg_mae.metrics.kl_divergence`
    (the eval metric); both measure the same quantity up to the input convention.
    """

    def __init__(self, class_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.kl = nn.KLDivLoss(reduction="batchmean")
        if class_weight is not None:
            self.register_buffer("class_weight", class_weight.float())
        else:
            self.class_weight = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1)
        if self.class_weight is None:
            return self.kl(logp, target)
        per = (target * (target.clamp_min(1e-8).log() - logp)).sum(dim=-1)
        w = self.class_weight.to(device=logits.device, dtype=logits.dtype)[target.argmax(dim=-1)]
        return (per * w).mean()


def class_weights_from_soft(y, mode: str = "inv_sqrt") -> torch.Tensor:
    """Inverse (sqrt) frequency weights of the hard class, normalised to mean 1."""
    import numpy as np

    hard = np.asarray(y).argmax(axis=1)
    n_classes = np.asarray(y).shape[1]
    counts = np.bincount(hard, minlength=n_classes).astype(np.float64)
    freq = counts / np.clip(counts.sum(), 1, None)
    freq = np.clip(freq, 1e-6, None)
    if mode == "inv":
        w = 1.0 / freq
    elif mode == "inv_sqrt":
        w = 1.0 / np.sqrt(freq)
    else:
        raise ValueError(f"unknown class-weight mode {mode!r}; use inv or inv_sqrt")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)
