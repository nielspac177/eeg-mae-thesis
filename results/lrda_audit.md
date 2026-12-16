# LRDA audit

Eval: ≥8-vote windows, n=39946. LRDA-argmax n=6230 (15.6%), 128 patients (top patient 10.0% of LRDA windows).

## Target softness (mean vote mass among LRDA-argmax windows)

If experts already put substantial mass on LPD, a model that 'leaks' toward LPD may be matching the continuum rather than making a hard error.

| slice | Seizure | LPD | GPD | LRDA | GRDA | Other | entropy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seizure | 0.588 | 0.096 | 0.101 | 0.069 | 0.023 | 0.123 | 0.832 |
| LPD | 0.032 | 0.716 | 0.032 | 0.086 | 0.014 | 0.119 | 0.642 |
| GPD | 0.111 | 0.046 | 0.706 | 0.006 | 0.034 | 0.098 | 0.686 |
| LRDA | 0.026 | 0.088 | 0.013 | 0.582 | 0.062 | 0.228 | 0.893 |
| GRDA | 0.007 | 0.024 | 0.047 | 0.048 | 0.635 | 0.239 | 0.798 |
| Other | 0.017 | 0.055 | 0.035 | 0.060 | 0.085 | 0.748 | 0.591 |

LRDA-argmax mean max-vote-fraction = 0.582 (high-agreement ≥0.66: 30.3%).

## Model mass on LRDA-argmax windows

| model | overall | KL_LRDA | p_LRDA | p_LPD | p_GRDA | p_Other | recall | leak_LRDA->LPD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAE d256 mean | 0.6564 | 0.7879 | 0.207 | 0.155 | 0.131 | 0.441 | 0.147 | 0.155 |
| EfficientNet-B0 | 0.6438 | 0.9681 | 0.165 | 0.112 | 0.221 | 0.435 | 0.102 | 0.112 |
| MAE-only ensemble | 0.5959 | 0.7444 | 0.203 | 0.151 | 0.149 | 0.436 | 0.122 | 0.151 |
| 7-model ensemble | 0.5411 | 0.7469 | 0.182 | 0.139 | 0.152 | 0.460 | 0.056 | 0.139 |

Expert mean on the same windows: LRDA=0.582, LPD=0.088, GRDA=0.062, Other=0.228. The dominant error is Other over-prediction, not LPD leak.

## LRDA KL by expert agreement

| model | n_high | KL_high | n_mixed | KL_mixed |
| --- | --- | --- | --- | --- |
| MAE d256 mean | 1889 | 0.8635 | 4341 | 0.7550 |
| EfficientNet-B0 | 1889 | 1.1549 | 4341 | 0.8869 |
| MAE-only ensemble | 1889 | 0.9205 | 4341 | 0.6678 |
| 7-model ensemble | 1889 | 0.9915 | 4341 | 0.6405 |

## Two-model routers (no new training)

The last row peeks at the hard label and is an upper bound, not a deployable system.

| method | overall | LRDA |
| --- | --- | --- |
| MAE d256 mean | 0.6564 | 0.7879 |
| EfficientNet-B0 | 0.6438 | 0.9681 |
| MAE+CNN arithmetic | 0.5720 | 0.7769 |
| MAE+CNN weighted (w_mae=0.46) | 0.5718 | 0.7826 |
| router: higher p_LRDA | 0.6453 | 0.6620 |
| oracle: MAE on LRDA-argmax else CNN | 0.6157 | 0.7879 |

MAE is better than CNN on 62.2% of LRDA-argmax windows (median ΔKL=0.151).

## Post-hoc probability surgery on the MAE (no training)

If under-prediction of LRDA (and over-prediction of Other) is mostly a prior, rescaling cached OOF should move KL. If it does not, the representation is the bottleneck.

Inflate LRDA:

| LRDA_scale | overall | LRDA | Other | p_LRDA |
| --- | --- | --- | --- | --- |
| 1.0 | 0.6564 | 0.7879 | 0.4101 | 0.207 |
| 1.5 | 0.6502 | 0.6487 | 0.4259 | 0.273 |
| 2.0 | 0.6553 | 0.5671 | 0.4456 | 0.325 |
| 2.5 | 0.6656 | 0.5145 | 0.4668 | 0.368 |
| 3.0 | 0.6784 | 0.4789 | 0.4883 | 0.405 |
| 4.0 | 0.7075 | 0.4364 | 0.5309 | 0.464 |

Deflate Other:

| Other_scale | overall | LRDA | Other | p_Other_on_LRDA |
| --- | --- | --- | --- | --- |
| 1.00 | 0.6564 | 0.7879 | 0.4101 | 0.441 |
| 0.75 | 0.6329 | 0.7354 | 0.4600 | 0.381 |
| 0.50 | 0.6246 | 0.6900 | 0.5575 | 0.301 |
| 0.35 | 0.6394 | 0.6753 | 0.6697 | 0.239 |

## Spectrogram laterality (delta-band left vs right)

| class | n | mean | std |
| --- | --- | --- | --- |
| LRDA | 1500 | 0.1184 | 0.1196 |
| LPD | 1500 | 0.1337 | 0.1474 |
| GRDA | 1500 | 0.0574 | 0.0933 |

LRDA should be more lateralized than GRDA. If that gap is large, a 4-region ViT can pick it up; a next MAE lever is to *not* z-score away hemispheric energy, or to add an explicit laterality token.

## What this implies for the MAE

The 7-model blend **keeps** the LRDA win (LRDA KL 0.7469 vs MAE 0.7879).

- **The MAE does not miss LRDA toward LPD first.** It dumps LRDA into **Other** (predicted 0.441 vs expert 0.228).
- **High-agreement LRDA is harder, not easier**, because targets are peaked (~0.77 LRDA) while models still predict ~0.21. The bottleneck is refusal to commit, not expert disagreement.
- **Turn mixup off (or family-restrict it) in stage 2.** Mixup with the majority Other class is the obvious mechanism for the Other dump. This is the cheapest GPU experiment.
- **Class-weighted sampling / KL** on LRDA in stage 2, or a logit bias, to restore LRDA mass. Score LRDA KL and Other KL, not only overall.
- **Add an explicit laterality token** (LL−RL, LP−RP delta-band energy) to the pooled MAE vector. LPD and LRDA are both lateralized; GRDA is not. That is the CNN's extra failure mode.
- **Do not chase encoder width.** d384 is worse alone; recon has plateaued.
- **MAE-only ensemble is the LRDA specialist** (best LRDA KL). The 7-model blend is for overall KL (seizures/GPD/Other). Keep both in the paper.
- **Untried champion fine-tunes:** encoder_lr_s2 {3e-6, 3e-5}, LLRD, epochs_s2 {6,12}, two-stage TTA.
- **LPD vs LRDA** is not solved by laterality (LPD is as lateral as LRDA). That pair still wants 18-channel Superlet / BrainBERT, not a wider ViT.

- MAE **under-predicts** LRDA mass (0.207 vs expert 0.582). A bias/prior term or rare-class oversampling in stage 2 is justified.
- MAE LRDA→LPD leak 0.155 vs expert LPD mass 0.088 (difference +0.067).

