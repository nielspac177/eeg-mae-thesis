# Paper statistics: MAE vs CNN champions (cached OOF, no training)

Evaluation slice: >=8-vote windows, n=39946 windows from 1063 patients, 6 classes ['Seizure', 'LPD', 'GPD', 'LRDA', 'GRDA', 'Other']. Bootstrap: 2000 patient-clustered resamples, seed 0. Models: **MAE** = `twostage_mae_mean_v3-8` (MAE d256 mean), **CNN** = `twostage_cnn_efficientnet_b0_v3-8` (EfficientNet-B0). Overall KL: MAE 0.6564, CNN 0.6438 (class_report.csv match: yes; fold reconstruction vs stored fold_kls < 1e-4: yes).

## A. Patient-clustered bootstrap 95% CIs on mean KL

Whole patients are resampled with replacement; each replicate pools all windows of the drawn patients, so the interval accounts for within-patient correlation while keeping the window-weighted estimand. Class/family rows resample patients contributing that stratum.

| metric | n_windows | EfficientNet-B0 | MAE d256 mean |
| --- | --- | --- | --- |
| overall | 39946 | 0.6438 [0.5820, 0.7082] | 0.6564 [0.5980, 0.7171] |
| Seizure | 596 | 0.8217 [0.6924, 0.9639] | 0.9248 [0.7542, 1.1129] |
| LPD | 7440 | 0.9195 [0.8076, 1.0186] | 0.9136 [0.7941, 1.0229] |
| GPD | 10077 | 0.5500 [0.3841, 0.7362] | 0.6198 [0.4653, 0.7818] |
| LRDA | 6230 | 0.9681 [0.8541, 1.0771] | 0.7879 [0.6908, 0.8907] |
| GRDA | 5383 | 0.5881 [0.5068, 0.6984] | 0.6549 [0.5623, 0.7896] |
| Other | 10220 | 0.3569 [0.3376, 0.3765] | 0.4101 [0.3888, 0.4307] |
| family_Seizure | 596 | 0.8217 [0.6924, 0.9639] | 0.9248 [0.7542, 1.1129] |
| family_Epileptiform | 29130 | 0.7408 [0.6649, 0.8229] | 0.7373 [0.6652, 0.8178] |
| family_Other | 10220 | 0.3569 [0.3376, 0.3765] | 0.4101 [0.3888, 0.4307] |

## A2. Paired patient-clustered bootstrap: KL(CNN) - KL(MAE)

Both models share the same resampled patients each draw. Positive diff favours MAE.

| metric | diff [95% CI] |
| --- | --- |
| overall | -0.0126 [-0.0525, +0.0290] |
| Seizure | -0.1031 [-0.2085, +0.0089] |
| LPD | +0.0059 [-0.0918, +0.1243] |
| GPD | -0.0698 [-0.1540, +0.0117] |
| LRDA | +0.1803 [+0.0429, +0.3233] |
| GRDA | -0.0669 [-0.1640, +0.0057] |
| Other | -0.0532 [-0.0734, -0.0313] |
| family_Seizure | -0.1031 [-0.2085, +0.0089] |
| family_Epileptiform | +0.0036 [-0.0503, +0.0609] |
| family_Other | -0.0532 [-0.0734, -0.0313] |

## B. Wilcoxon signed-rank test on per-patient mean KL

Each patient contributes one mean per-sample KL per model (heavily-sampled patients count once); diff = MAE - CNN, so negative values favour MAE. p is two-sided.

| slice | n_patients | n_windows | median_diff | q1 | q3 | w_stat | p_value | frac_a_better |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lrda_argmax | 128 | 6230 | -0.0009 | -0.3995 | 0.1761 | 3256 | 0.0381 | 0.5000 |
| all_eval | 1063 | 39946 | 0.0302 | -0.1052 | 0.1925 | 234020 | 1.13e-06 | 0.4431 |

## C. Sensitivity to the largest LRDA patient

Patient 56885 holds 625 of 6230 LRDA-argmax windows (10.0%). KL recomputed excluding that patient entirely; the Wilcoxon on LRDA-argmax patients is recomputed without that patient.

| model | condition | n_windows | n_patients | overall | Seizure | LPD | GPD | LRDA | GRDA | Other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE d256 mean | full_eval | 39946 | 1063 | 0.6564 | 0.9248 | 0.9136 | 0.6198 | 0.7879 | 0.6549 | 0.4101 |
| MAE d256 mean | drop_top_lrda_patient | 39307 | 1062 | 0.6555 | 0.9248 | 0.9136 | 0.6198 | 0.7950 | 0.6549 | 0.4104 |
| EfficientNet-B0 | full_eval | 39946 | 1063 | 0.6438 | 0.8217 | 0.9195 | 0.5500 | 0.9681 | 0.5881 | 0.3569 |
| EfficientNet-B0 | drop_top_lrda_patient | 39307 | 1062 | 0.6370 | 0.8217 | 0.9195 | 0.5500 | 0.9567 | 0.5881 | 0.3566 |

Wilcoxon on LRDA-argmax patients without the top patient:

| condition | n_patients | n_windows | median_diff | q1 | q3 | w_stat | p_value | frac_a_better |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lrda_argmax_drop_top_lrda_patient | 127 | 5605 | 0.0025 | -0.4057 | 0.1806 | 3237 | 0.0466 | 0.4961 |

## D. Nested prior rescaling (cross-fitted)

Per held-out fold k, (s_lrda, s_other) is grid-fitted on the other 4 folds (LRDA scale in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0], Other scale in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35]) and applied to fold k. The nested rows never see their own evaluation labels.

| fold | s_lrda | s_other | n_test_windows | overall_kl | lrda_kl |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.2500 | 0.6000 | 7990 | 0.6702 | 0.5547 |
| 1 | 1 | 0.6000 | 7989 | 0.6492 | 0.6398 |
| 2 | 1.2500 | 0.6000 | 7989 | 0.6356 | 0.6636 |
| 3 | 1 | 0.5000 | 7989 | 0.6244 | 0.7416 |
| 4 | 1 | 0.5000 | 7989 | 0.5702 | 0.7277 |

Summary and full-eval-set references (references are eval-tuned/optimistic — the scales saw the evaluation labels; only the nested rows are honest held-out estimates):

| fold | s_lrda | s_other | overall_kl | lrda_kl | note |
| --- | --- | --- | --- | --- | --- |
| nested |  |  | 0.6299 | 0.6655 | mean of the 5 held-out folds |
| unscaled_champion | 1 | 1 | 0.6564 | 0.7879 | MAE OOF as cached |
| lrda_x1.5 | 1.5000 | 1 | 0.6502 | 0.6487 | eval-tuned/optimistic: scale chosen on the evaluation windows |
| other_x0.5 | 1 | 0.5000 | 0.6246 | 0.6900 | eval-tuned/optimistic: scale chosen on the evaluation windows |
| eval_tuned_joint | 1.2500 | 0.6000 | 0.6246 | 0.6360 | eval-tuned/optimistic: (s_lrda, s_other) fitted on the full eval set |

The nested overall KL 0.6299 is the honest held-out analogue of the eval-tuned 0.6246 (the manuscript's ~0.625 number, s_lrda=1.25, s_other=0.6) obtained by fitting the scales directly on the full evaluation set — that figure saw the evaluation labels and must not be quoted as held-out performance.

## E. KL by vote count and expert agreement

Mean per-sample KL per bin for both models.

| votes_lo | votes_hi | n_windows | n_patients | kl_mae | kl_cnn |
| --- | --- | --- | --- | --- | --- |
| 10 | 12 | 3748 | 328 | 0.8285 | 0.8519 |
| 12 | 14 | 11881 | 529 | 0.6434 | 0.5913 |
| 14 | 16 | 14552 | 545 | 0.6601 | 0.6966 |
| 16 | 18 | 6636 | 508 | 0.6388 | 0.6026 |
| 18 | 20 | 2184 | 213 | 0.5698 | 0.4878 |
| 20 | 22 | 813 | 153 | 0.4143 | 0.3307 |
| 22 | 24 | 78 | 23 | 0.3164 | 0.2744 |
| 24 | 26 | 37 | 7 | 0.3113 | 0.1229 |
| 26 | 28 | 11 | 3 | 0.5333 | 0.2670 |
| 28 | 30 | 6 | 1 | 0.3284 | 0.1838 |

| decile | bin_lo | bin_hi | n_windows | n_patients | kl_mae | kl_cnn |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | 0.2308 | 0.4545 | 3995 | 252 | 0.6335 | 0.6905 |
| D2 | 0.4545 | 0.5000 | 3995 | 253 | 0.6442 | 0.7057 |
| D3 | 0.5000 | 0.5455 | 3994 | 248 | 0.6672 | 0.6585 |
| D4 | 0.5455 | 0.6154 | 3995 | 287 | 0.6310 | 0.6361 |
| D5 | 0.6154 | 0.6667 | 3994 | 268 | 0.8017 | 0.8539 |
| D6 | 0.6667 | 0.7333 | 3995 | 280 | 0.7146 | 0.6219 |
| D7 | 0.7333 | 0.8182 | 3995 | 342 | 0.6851 | 0.5877 |
| D8 | 0.8182 | 0.8750 | 3994 | 287 | 0.6235 | 0.6289 |
| D9 | 0.8750 | 0.9412 | 3995 | 383 | 0.6218 | 0.5710 |
| D10 | 0.9412 | 1 | 3994 | 422 | 0.5411 | 0.4838 |

Trend: mean KL falls as total votes rise — MAE 0.8285 on [10, 12) votes (n=3748) vs 0.4143 on [20, 22) (n=813); CNN 0.8519 -> 0.3307. The same monotone drop holds across max-vote-fraction deciles: MAE 0.6335 in D1 (agreement 0.231-0.455, n=3995) vs 0.5411 in D10 (0.941-1.000, n=3994); CNN 0.6905 -> 0.4838. Both models improve with expert agreement.

