# Paper statistics (cached OOF, no training)

Eval: ≥8-vote windows, n=39946, 1063 patients; bootstrap: 10000 patient-clustered resamples, seed 0.

## Per-class KL with patient-clustered 95% CI

| model | overall | Seizure | LPD | GPD | LRDA | GRDA | Other |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7-model ensemble | 0.541 [0.491, 0.598] | 0.706 [0.607, 0.805] | 0.720 [0.651, 0.785] | 0.499 [0.356, 0.677] | 0.747 [0.670, 0.819] | 0.576 [0.505, 0.680] | 0.299 [0.287, 0.312] |
| EfficientNet-B0 | 0.644 [0.582, 0.708] | 0.822 [0.694, 0.961] | 0.919 [0.813, 1.022] | 0.550 [0.383, 0.742] | 0.968 [0.852, 1.080] | 0.588 [0.509, 0.698] | 0.357 [0.338, 0.377] |
| MAE d256 mean | 0.656 [0.598, 0.719] | 0.925 [0.756, 1.118] | 0.914 [0.797, 1.029] | 0.620 [0.467, 0.785] | 0.788 [0.693, 0.889] | 0.655 [0.558, 0.785] | 0.410 [0.389, 0.431] |
| MAE-only ensemble | 0.596 [0.537, 0.664] | 0.766 [0.645, 0.887] | 0.803 [0.699, 0.908] | 0.601 [0.436, 0.797] | 0.744 [0.656, 0.822] | 0.576 [0.484, 0.704] | 0.350 [0.334, 0.366] |

## Paired patient-level comparisons (diff = KL(b) − KL(a); positive = a better; mean_diff window-weighted, patient_mean_diff = mean of per-patient means)

| comparison | slice | n_patients | n_windows | mean_diff | diff_lo | diff_hi | patient_mean_diff | median_diff | frac_a_better | wilcoxon_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE vs CNN | all | 1063 | 39946 | -0.013 | -0.053 | 0.030 | -0.040 | -0.030 | 0.443 | 1.13e-06 |
| MAE vs CNN | Seizure | 126 | 596 | -0.103 | -0.206 | 0.005 | -0.088 | -0.039 | 0.468 | 0.233 |
| MAE vs CNN | LPD | 195 | 7440 | 0.006 | -0.090 | 0.120 | 0.066 | 0.084 | 0.559 | 0.148 |
| MAE vs CNN | GPD | 189 | 10077 | -0.070 | -0.152 | 0.008 | -0.134 | -0.080 | 0.376 | 9.53e-05 |
| MAE vs CNN | LRDA | 128 | 6230 | 0.180 | 0.040 | 0.319 | 0.127 | 0.001 | 0.500 | 0.038 |
| MAE vs CNN | GRDA | 207 | 5383 | -0.067 | -0.164 | 0.007 | -0.050 | -0.046 | 0.440 | 0.042 |
| MAE vs CNN | Other | 848 | 10220 | -0.053 | -0.074 | -0.032 | -0.056 | -0.033 | 0.423 | 1.33e-09 |
| MAE vs CNN | LRDA high-agreement | 38 | 1889 | 0.291 | 0.084 | 0.483 | 0.227 | 0.058 | 0.553 | 0.175 |
| MAE vs CNN | LRDA mixed | 114 | 4341 | 0.132 | -0.003 | 0.289 | 0.104 | 0.024 | 0.518 | 0.068 |
| MAE vs CNN | LRDA drop top patient | 127 | 5605 | 0.162 | 0.023 | 0.315 | 0.125 | -0.003 | 0.496 | 0.047 |
| MAE-only ens vs 7-model | all | 1063 | 39946 | -0.055 | -0.078 | -0.032 | -0.047 | -0.025 | 0.402 | 5.85e-16 |
| MAE-only ens vs 7-model | Seizure | 126 | 596 | -0.060 | -0.106 | -0.010 | -0.060 | -0.008 | 0.484 | 0.182 |
| MAE-only ens vs 7-model | LPD | 195 | 7440 | -0.084 | -0.145 | -0.017 | -0.054 | -0.027 | 0.472 | 0.120 |
| MAE-only ens vs 7-model | GPD | 189 | 10077 | -0.102 | -0.137 | -0.065 | -0.134 | -0.069 | 0.270 | 2.45e-14 |
| MAE-only ens vs 7-model | LRDA | 128 | 6230 | 0.003 | -0.052 | 0.055 | 0.005 | 0.011 | 0.531 | 0.768 |
| MAE-only ens vs 7-model | GRDA | 207 | 5383 | -0.000 | -0.067 | 0.055 | -0.015 | -0.000 | 0.498 | 0.792 |
| MAE-only ens vs 7-model | Other | 848 | 10220 | -0.050 | -0.060 | -0.041 | -0.045 | -0.026 | 0.373 | 2.07e-23 |
| MAE-only ens vs 7-model | LRDA high-agreement | 38 | 1889 | 0.071 | -0.016 | 0.175 | 0.052 | 0.053 | 0.605 | 0.232 |
| MAE-only ens vs 7-model | LRDA mixed | 114 | 4341 | -0.027 | -0.084 | 0.031 | -0.012 | 0.001 | 0.509 | 0.768 |
| MAE-only ens vs 7-model | LRDA drop top patient | 127 | 5605 | -0.003 | -0.060 | 0.055 | 0.004 | 0.008 | 0.528 | 0.784 |
| 7-model vs CNN | all | 1063 | 39946 | 0.103 | 0.079 | 0.128 | 0.076 | 0.028 | 0.607 | 1.59e-22 |
| 7-model vs CNN | Seizure | 126 | 596 | 0.115 | 0.047 | 0.186 | 0.125 | 0.083 | 0.667 | 4.61e-05 |
| 7-model vs CNN | LPD | 195 | 7440 | 0.200 | 0.146 | 0.253 | 0.222 | 0.151 | 0.687 | 2.66e-14 |
| 7-model vs CNN | GPD | 189 | 10077 | 0.051 | 0.013 | 0.101 | 0.065 | 0.023 | 0.582 | 0.001 |
| 7-model vs CNN | LRDA | 128 | 6230 | 0.221 | 0.143 | 0.316 | 0.212 | 0.187 | 0.758 | 1.49e-11 |
| 7-model vs CNN | GRDA | 207 | 5383 | 0.012 | -0.026 | 0.053 | 0.038 | 0.000 | 0.502 | 0.355 |
| 7-model vs CNN | Other | 848 | 10220 | 0.058 | 0.045 | 0.070 | 0.042 | 0.022 | 0.618 | 1.55e-16 |
| 7-model vs CNN | LRDA high-agreement | 38 | 1889 | 0.163 | 0.059 | 0.354 | 0.266 | 0.171 | 0.684 | 6.83e-04 |
| 7-model vs CNN | LRDA mixed | 114 | 4341 | 0.246 | 0.169 | 0.337 | 0.217 | 0.189 | 0.781 | 7.37e-11 |
| 7-model vs CNN | LRDA drop top patient | 127 | 5605 | 0.236 | 0.150 | 0.328 | 0.213 | 0.187 | 0.756 | 1.81e-11 |

## LRDA sensitivity (top LRDA patient 56885 holds 10.0% of LRDA windows)

| model | condition | n_windows | n_patients | kl_lrda | p_lrda | p_other | recall_lrda |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MAE d256 mean | all LRDA-argmax | 6230 | 128 | 0.788 | 0.207 | 0.441 | 0.147 |
| MAE d256 mean | drop top LRDA patient | 5605 | 127 | 0.795 | 0.191 | 0.452 | 0.105 |
| EfficientNet-B0 | all LRDA-argmax | 6230 | 128 | 0.968 | 0.165 | 0.435 | 0.102 |
| EfficientNet-B0 | drop top LRDA patient | 5605 | 127 | 0.957 | 0.156 | 0.448 | 0.109 |
| MAE-only ensemble | all LRDA-argmax | 6230 | 128 | 0.744 | 0.203 | 0.436 | 0.122 |
| MAE-only ensemble | drop top LRDA patient | 5605 | 127 | 0.723 | 0.192 | 0.449 | 0.092 |
| 7-model ensemble | all LRDA-argmax | 6230 | 128 | 0.747 | 0.182 | 0.460 | 0.056 |
| 7-model ensemble | drop top LRDA patient | 5605 | 127 | 0.720 | 0.171 | 0.465 | 0.062 |

## Nested prior (scales fitted on four folds, applied to the fifth)

| variant | overall | Seizure | LPD | GPD | LRDA | GRDA | Other | p_LRDA | p_Other_on_LRDA | recall_LRDA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE champion (no prior) | 0.656 | 0.925 | 0.914 | 0.620 | 0.788 | 0.655 | 0.410 | 0.207 | 0.441 | 0.147 |
| MAE nested Other scale | 0.625 | 0.825 | 0.784 | 0.563 | 0.701 | 0.597 | 0.528 | 0.252 | 0.324 | 0.339 |
| MAE nested LRDA scale | 0.655 | 0.938 | 0.927 | 0.632 | 0.676 | 0.702 | 0.426 | 0.259 | 0.413 | 0.297 |
| MAE nested Other+LRDA scale | 0.629 | 0.832 | 0.791 | 0.567 | 0.681 | 0.616 | 0.536 | 0.263 | 0.320 | 0.354 |
| MAE nested six-class prior | 0.638 | 0.807 | 0.824 | 0.556 | 0.687 | 0.645 | 0.541 | 0.262 | 0.319 | 0.361 |
| MAE eval-tuned Other x0.5 (optimistic, not OOF) | 0.625 | 0.809 | 0.762 | 0.557 | 0.690 | 0.593 | 0.558 | 0.261 | 0.301 | 0.368 |
| CNN (no prior) | 0.644 | 0.822 | 0.919 | 0.550 | 0.968 | 0.588 | 0.357 | 0.165 | 0.435 | 0.102 |
| CNN nested six-class prior | 0.632 | 0.752 | 0.787 | 0.560 | 0.754 | 0.694 | 0.477 | 0.256 | 0.303 | 0.333 |

Fold scales:

- MAE nested Other scale: [{"Other": 0.55}, {"Other": 0.6}, {"Other": 0.55}, {"Other": 0.55}, {"Other": 0.55}]
- MAE nested LRDA scale: [{"LRDA": 1.6}, {"LRDA": 1.3}, {"LRDA": 1.7}, {"LRDA": 1.4}, {"LRDA": 1.3}]
- MAE nested Other+LRDA scale: [{"Other": 0.55, "LRDA": 1.2}, {"Other": 0.6, "LRDA": 1.0}, {"Other": 0.55, "LRDA": 1.3}, {"Other": 0.55, "LRDA": 1.1}, {"Other": 0.55, "LRDA": 1.0}]
- MAE nested six-class prior: [{"Seizure": 1.487, "LPD": 1.781, "GPD": 1.902, "LRDA": 2.108, "GRDA": 1.737, "Other": 1.0}, {"Seizure": 2.16, "LPD": 1.424, "GPD": 1.991, "LRDA": 1.698, "GRDA": 1.746, "Other": 1.0}, {"Seizure": 2.269, "LPD": 1.738, "GPD": 1.987, "LRDA": 2.249, "GRDA": 1.512, "Other": 1.0}, {"Seizure": 2.398, "LPD": 1.775, "GPD": 2.12, "LRDA": 1.99, "GRDA": 1.657, "Other": 1.0}, {"Seizure": 2.105, "LPD": 1.906, "GPD": 2.031, "LRDA": 1.805, "GRDA": 1.807, "Other": 1.0}]
- MAE eval-tuned Other x0.5 (optimistic, not OOF): [{"Other": 0.5}]
- CNN nested six-class prior: [{"Seizure": 1.226, "LPD": 2.03, "GPD": 1.529, "LRDA": 2.728, "GRDA": 1.304, "Other": 1.0}, {"Seizure": 1.964, "LPD": 1.556, "GPD": 1.867, "LRDA": 2.381, "GRDA": 1.536, "Other": 1.0}, {"Seizure": 2.318, "LPD": 2.187, "GPD": 1.993, "LRDA": 3.436, "GRDA": 1.194, "Other": 1.0}, {"Seizure": 2.193, "LPD": 1.826, "GPD": 1.948, "LRDA": 2.431, "GRDA": 1.41, "Other": 1.0}, {"Seizure": 2.014, "LPD": 2.362, "GPD": 1.946, "LRDA": 2.329, "GRDA": 1.543, "Other": 1.0}]

## Reliability of p(LRDA) against expert LRDA mass (all windows)

| model | bin_lo | bin_hi | n | expert_mean | pred_mean |
| --- | --- | --- | --- | --- | --- |
| MAE d256 mean | 0.000 | 0.100 | 28421 | 0.011 | 0.067 |
| MAE d256 mean | 0.100 | 0.200 | 2014 | 0.147 | 0.143 |
| MAE d256 mean | 0.200 | 0.300 | 1571 | 0.244 | 0.155 |
| MAE d256 mean | 0.300 | 0.400 | 1609 | 0.348 | 0.132 |
| MAE d256 mean | 0.400 | 0.500 | 1928 | 0.440 | 0.142 |
| MAE d256 mean | 0.500 | 0.600 | 1805 | 0.532 | 0.197 |
| MAE d256 mean | 0.600 | 0.700 | 1403 | 0.648 | 0.253 |
| MAE d256 mean | 0.700 | 0.800 | 331 | 0.736 | 0.216 |
| MAE d256 mean | 0.800 | 0.900 | 684 | 0.841 | 0.281 |
| MAE d256 mean | 0.900 | 1.000 | 180 | 0.936 | 0.296 |
| EfficientNet-B0 | 0.000 | 0.100 | 28421 | 0.011 | 0.050 |
| EfficientNet-B0 | 0.100 | 0.200 | 2014 | 0.147 | 0.111 |
| EfficientNet-B0 | 0.200 | 0.300 | 1571 | 0.244 | 0.117 |
| EfficientNet-B0 | 0.300 | 0.400 | 1609 | 0.348 | 0.149 |
| EfficientNet-B0 | 0.400 | 0.500 | 1928 | 0.440 | 0.125 |
| EfficientNet-B0 | 0.500 | 0.600 | 1805 | 0.532 | 0.179 |
| EfficientNet-B0 | 0.600 | 0.700 | 1403 | 0.648 | 0.182 |
| EfficientNet-B0 | 0.700 | 0.800 | 331 | 0.736 | 0.186 |
| EfficientNet-B0 | 0.800 | 0.900 | 684 | 0.841 | 0.256 |
| EfficientNet-B0 | 0.900 | 1.000 | 180 | 0.936 | 0.142 |

## Entropy: expert target vs prediction, by hard class

| model | class | n | target_entropy | pred_entropy |
| --- | --- | --- | --- | --- |
| MAE d256 mean | Seizure | 596 | 0.832 | 1.167 |
| MAE d256 mean | LPD | 7440 | 0.642 | 1.128 |
| MAE d256 mean | GPD | 10077 | 0.686 | 1.077 |
| MAE d256 mean | LRDA | 6230 | 0.893 | 1.224 |
| MAE d256 mean | GRDA | 5383 | 0.798 | 1.201 |
| MAE d256 mean | Other | 10220 | 0.591 | 0.970 |
| MAE d256 mean | all | 39946 | 0.703 | 1.100 |
| EfficientNet-B0 | Seizure | 596 | 0.832 | 1.198 |
| EfficientNet-B0 | LPD | 7440 | 0.642 | 1.075 |
| EfficientNet-B0 | GPD | 10077 | 0.686 | 1.031 |
| EfficientNet-B0 | LRDA | 6230 | 0.893 | 1.192 |
| EfficientNet-B0 | GRDA | 5383 | 0.798 | 1.145 |
| EfficientNet-B0 | Other | 10220 | 0.591 | 0.916 |
| EfficientNet-B0 | all | 39946 | 0.703 | 1.053 |
| MAE-only ensemble | Seizure | 596 | 0.832 | 1.193 |
| MAE-only ensemble | LPD | 7440 | 0.642 | 1.136 |
| MAE-only ensemble | GPD | 10077 | 0.686 | 1.102 |
| MAE-only ensemble | LRDA | 6230 | 0.893 | 1.260 |
| MAE-only ensemble | GRDA | 5383 | 0.798 | 1.196 |
| MAE-only ensemble | Other | 10220 | 0.591 | 0.972 |
| MAE-only ensemble | all | 39946 | 0.703 | 1.114 |
| 7-model ensemble | Seizure | 596 | 0.832 | 1.276 |
| 7-model ensemble | LPD | 7440 | 0.642 | 1.182 |
| 7-model ensemble | GPD | 10077 | 0.686 | 1.134 |
| 7-model ensemble | LRDA | 6230 | 0.893 | 1.290 |
| 7-model ensemble | GRDA | 5383 | 0.798 | 1.228 |
| 7-model ensemble | Other | 10220 | 0.591 | 0.994 |
| 7-model ensemble | all | 39946 | 0.703 | 1.146 |

## KL by vote count

| model | subset | bin_lo | bin_hi | n | kl |
| --- | --- | --- | --- | --- | --- |
| MAE d256 mean | all | 10.000 | 13.000 | 8104 | 0.709 |
| MAE d256 mean | all | 13.000 | 16.000 | 22077 | 0.662 |
| MAE d256 mean | all | 16.000 | 20.000 | 8820 | 0.622 |
| MAE d256 mean | all | 20.000 | 31.000 | 945 | 0.403 |
| MAE d256 mean | LRDA | 10.000 | 13.000 | 2200 | 0.805 |
| MAE d256 mean | LRDA | 13.000 | 16.000 | 2791 | 0.794 |
| MAE d256 mean | LRDA | 16.000 | 20.000 | 1239 | 0.742 |
| MAE d256 mean | LRDA | 20.000 | 31.000 | 0 |  |
| EfficientNet-B0 | all | 10.000 | 13.000 | 8104 | 0.740 |
| EfficientNet-B0 | all | 13.000 | 16.000 | 22077 | 0.650 |
| EfficientNet-B0 | all | 16.000 | 20.000 | 8820 | 0.574 |
| EfficientNet-B0 | all | 20.000 | 31.000 | 945 | 0.316 |
| EfficientNet-B0 | LRDA | 10.000 | 13.000 | 2200 | 0.917 |
| EfficientNet-B0 | LRDA | 13.000 | 16.000 | 2791 | 1.029 |
| EfficientNet-B0 | LRDA | 16.000 | 20.000 | 1239 | 0.920 |
| EfficientNet-B0 | LRDA | 20.000 | 31.000 | 0 |  |
| MAE-only ensemble | all | 10.000 | 13.000 | 8104 | 0.620 |
| MAE-only ensemble | all | 13.000 | 16.000 | 22077 | 0.607 |
| MAE-only ensemble | all | 16.000 | 20.000 | 8820 | 0.574 |
| MAE-only ensemble | all | 20.000 | 31.000 | 945 | 0.342 |
| MAE-only ensemble | LRDA | 10.000 | 13.000 | 2200 | 0.700 |
| MAE-only ensemble | LRDA | 13.000 | 16.000 | 2791 | 0.784 |
| MAE-only ensemble | LRDA | 16.000 | 20.000 | 1239 | 0.734 |
| MAE-only ensemble | LRDA | 20.000 | 31.000 | 0 |  |
| 7-model ensemble | all | 10.000 | 13.000 | 8104 | 0.598 |
| 7-model ensemble | all | 13.000 | 16.000 | 22077 | 0.545 |
| 7-model ensemble | all | 16.000 | 20.000 | 8820 | 0.506 |
| 7-model ensemble | all | 20.000 | 31.000 | 945 | 0.291 |
| 7-model ensemble | LRDA | 10.000 | 13.000 | 2200 | 0.719 |
| 7-model ensemble | LRDA | 13.000 | 16.000 | 2791 | 0.767 |
| 7-model ensemble | LRDA | 16.000 | 20.000 | 1239 | 0.752 |
| 7-model ensemble | LRDA | 20.000 | 31.000 | 0 |  |

## KL by expert agreement (max vote fraction)

| model | subset | bin_lo | bin_hi | n | kl |
| --- | --- | --- | --- | --- | --- |
| MAE d256 mean | all | 0.000 | 0.500 | 6436 | 0.658 |
| MAE d256 mean | all | 0.500 | 0.660 | 11349 | 0.643 |
| MAE d256 mean | all | 0.660 | 0.850 | 11658 | 0.733 |
| MAE d256 mean | all | 0.850 | 1.000 | 10503 | 0.584 |
| MAE d256 mean | LRDA | 0.000 | 0.500 | 1832 | 0.705 |
| MAE d256 mean | LRDA | 0.500 | 0.660 | 2509 | 0.791 |
| MAE d256 mean | LRDA | 0.660 | 0.850 | 1321 | 0.787 |
| MAE d256 mean | LRDA | 0.850 | 1.000 | 568 | 1.042 |
| EfficientNet-B0 | all | 0.000 | 0.500 | 6436 | 0.727 |
| EfficientNet-B0 | all | 0.500 | 0.660 | 11349 | 0.638 |
| EfficientNet-B0 | all | 0.660 | 0.850 | 11658 | 0.680 |
| EfficientNet-B0 | all | 0.850 | 1.000 | 10503 | 0.559 |
| EfficientNet-B0 | LRDA | 0.000 | 0.500 | 1832 | 0.881 |
| EfficientNet-B0 | LRDA | 0.500 | 0.660 | 2509 | 0.891 |
| EfficientNet-B0 | LRDA | 0.660 | 0.850 | 1321 | 0.993 |
| EfficientNet-B0 | LRDA | 0.850 | 1.000 | 568 | 1.532 |
| MAE-only ensemble | all | 0.000 | 0.500 | 6436 | 0.564 |
| MAE-only ensemble | all | 0.500 | 0.660 | 11349 | 0.574 |
| MAE-only ensemble | all | 0.660 | 0.850 | 11658 | 0.688 |
| MAE-only ensemble | all | 0.850 | 1.000 | 10503 | 0.537 |
| MAE-only ensemble | LRDA | 0.000 | 0.500 | 1832 | 0.605 |
| MAE-only ensemble | LRDA | 0.500 | 0.660 | 2509 | 0.714 |
| MAE-only ensemble | LRDA | 0.660 | 0.850 | 1321 | 0.822 |
| MAE-only ensemble | LRDA | 0.850 | 1.000 | 568 | 1.150 |
| 7-model ensemble | all | 0.000 | 0.500 | 6436 | 0.503 |
| 7-model ensemble | all | 0.500 | 0.660 | 11349 | 0.513 |
| 7-model ensemble | all | 0.660 | 0.850 | 11658 | 0.612 |
| 7-model ensemble | all | 0.850 | 1.000 | 10503 | 0.516 |
| 7-model ensemble | LRDA | 0.000 | 0.500 | 1832 | 0.583 |
| 7-model ensemble | LRDA | 0.500 | 0.660 | 2509 | 0.683 |
| 7-model ensemble | LRDA | 0.660 | 0.850 | 1321 | 0.873 |
| 7-model ensemble | LRDA | 0.850 | 1.000 | 568 | 1.268 |

## Latent map: 15-NN label agreement vs prevalence (9,550-window high-agreement probe set)

| embedding | class | n | prevalence | knn_purity | lift | k |
| --- | --- | --- | --- | --- | --- | --- |
| umap | Seizure | 1971 | 0.206 | 0.344 | 1.666 | 15 |
| umap | LPD | 985 | 0.103 | 0.338 | 3.274 | 15 |
| umap | GPD | 792 | 0.083 | 0.447 | 5.391 | 15 |
| umap | LRDA | 486 | 0.051 | 0.124 | 2.439 | 15 |
| umap | GRDA | 1126 | 0.118 | 0.204 | 1.730 | 15 |
| umap | Other | 4190 | 0.439 | 0.543 | 1.239 | 15 |
| tsne | Seizure | 1971 | 0.206 | 0.380 | 1.843 | 15 |
| tsne | LPD | 985 | 0.103 | 0.422 | 4.095 | 15 |
| tsne | GPD | 792 | 0.083 | 0.499 | 6.014 | 15 |
| tsne | LRDA | 486 | 0.051 | 0.178 | 3.504 | 15 |
| tsne | GRDA | 1126 | 0.118 | 0.253 | 2.144 | 15 |
| tsne | Other | 4190 | 0.439 | 0.568 | 1.296 | 15 |

## Example windows

| key | row | spectrogram_id | patient_id | hard | total_votes | kl_mae | kl_cnn | expert_LRDA | expert_Seizure | expert_Other | mae_LRDA | mae_GRDA | mae_Other | cnn_LRDA | cnn_GRDA | cnn_Other | mae_Seizure | cnn_Seizure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mae_win_lrda | 27158 | 1462412252 | 345 | LRDA | 16 | 0.372 | 1.830 | 0.938 | 0.000 | 0.062 | 0.584 | 0.043 | 0.197 | 0.118 | 0.490 | 0.368 | 0.107 | 0.007 |
| cnn_win_seizure | 15445 | 814955625 | 3567 | Seizure | 15 | 2.012 | 0.163 | 0.000 | 1.000 | 0.000 | 0.367 | 0.063 | 0.332 | 0.016 | 0.003 | 0.100 | 0.134 | 0.849 |
| lrda_other_dump | 15205 | 804904703 | 3325 | LRDA | 16 | 3.286 | 2.703 | 0.875 | 0.062 | 0.000 | 0.022 | 0.069 | 0.761 | 0.037 | 0.025 | 0.683 | 0.021 | 0.103 |

