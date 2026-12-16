"""Canonical shapes and class names shared across the package.

These mirror the data pipeline used in the original ``03b`` notebook so that a
model trained there and one trained here see byte-identical tensors.
"""
from __future__ import annotations

# Spectrogram canonical shape: 4 EEG regions x 100 frequency bins x 300 time bins (~10 min).
SPEC_C = 4
SPEC_F = 100
SPEC_T = 300

# Patch size for the ViT tokeniser -> (100/10) x (300/10) = 10 x 30 = 300 patches.
PATCH_F = 10
PATCH_T = 10

# The 6-class soft-label target used by the Kaggle KL metric, and the 5-class
# (non-"Other") view used by some ablations.
CLASSES_6 = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"]
CLASSES_5 = ["Seizure", "LPD", "GPD", "LRDA", "GRDA"]

# IIIC families: seizures are easy; periodic/rhythmic epileptiform patterns are hard.
SEIZURE_IDX = 0
EPILEPTIFORM_IDX = (1, 2, 3, 4)  # LPD, GPD, LRDA, GRDA
OTHER_IDX = 5
FAMILY_NAMES = ("Seizure", "Epileptiform", "Other")
CONFUSABLE_PAIRS = (("LPD", "LRDA"), ("GPD", "GRDA"))

# HMS 4-region spectrogram order (train_spectrograms parquet): LL, RL, LP, RP.
REGION_NAMES = ("LL", "RL", "LP", "RP")
LEFT_REGION_IDX = (0, 2)   # LL, LP
RIGHT_REGION_IDX = (1, 3)  # RL, RP
# ~0.59–4 Hz on the competition 0.59–19.92 Hz axis (100 bins).
DELTA_N_BINS = 18
# Concatenated onto the pooled MAE vector: (LL-RL, LP-RP) delta-band energy.
LATERALITY_DIM = 2

# Raw HMS EEG (train_eegs parquet): 19 electrodes + EKG at 200 Hz, 50 s labelled window.
EEG_FS = 200
EEG_WINDOW_SEC = 50
EEG_N_SAMPLES = EEG_FS * EEG_WINDOW_SEC  # 10_000
N_BANANA = 18

# BrainBERT (Wang et al., ICLR 2023): each time frame is a 40-bin spectrogram column
# projected to dh=768, then a 6-layer Transformer (superlet2vec / masked_tf_model_large).
BRAINBERT_N_FREQ = 40
BRAINBERT_HIDDEN = 768
BRAINBERT_HEADS = 12
BRAINBERT_LAYERS = 6
BRAINBERT_FF = 3072
BRAINBERT_DROPOUT = 0.1

# Superlet preprocessor (czlwang/BrainBERT conf/preprocessor/superlet.yaml).
# Official iEEG used 0.1–200 Hz at 2 kHz; HMS is 200 Hz scalp so fmax is Nyquist-limited.
# Keep n_f_steps=40 so the published Win ∈ R^{768×40} can load.
SUPERLET_C1 = 1
SUPERLET_ORDER_MIN = 3
SUPERLET_ORDER_MAX = 30
SUPERLET_DECIM = 50
SUPERLET_FMIN = 0.5
SUPERLET_FMAX = 40.0
SUPERLET_CLIP = 5

# BrainBERT STFT preprocessor (conf/preprocessor/stft.yaml). nperseg=400 / hop=50 at
# 200 Hz → ~0.5 Hz bins; the first 40 onesided bins are 0–19.5 Hz (ACNS-range).
STFT_NPERSEG = 400
STFT_NOVERLAP = 350
STFT_CLIP = 10

# Banana-montage region slices into the 18 bipolar channels (hms_utils.BANANA_MONTAGE).
BANANA_REGION_SLICES = {
    "LT": slice(0, 4),
    "LP": slice(4, 8),
    "RT": slice(8, 12),
    "RP": slice(12, 16),
    "ML": slice(16, 18),
}

# Paper ensembles: member lists must match scripts/run_squeeze.sh and autoresearch.sh.
DISPLAY_NAMES = {
    "twostage_mae_mean_v3-8": "MAE d256 mean",
    "twostage_cnn_efficientnet_b0_v3-8": "EfficientNet-B0",
    "ensemble_mae_weighted": "MAE-only ensemble",
    "ensemble_7_weighted": "7-model ensemble",
}

PAPER_ENSEMBLES = {
    "ensemble_mae_weighted": (
        "twostage_mae_mean_v3-8",
        "twostage_mae_d384_mean_v3-8",
        "twostage_mae_attn_v3-8",
        "twostage_mae_d384_attn_v3-8",
    ),
    "ensemble_7_weighted": (
        "twostage_mae_mean_v4-8",
        "twostage_mae_cls_v4-8",
        "twostage_cnn_efficientnet_b0_v4-8",
        "twostage_cnn_efficientnet_b1_v4-8",
        "twostage_mae_mean_v3-8",
        "twostage_cnn_efficientnet_b0_v3-8",
        "twostage_mae_d384_mean_v3-8",
    ),
}
