# MAE next levers (after LRDA audit)

Ranked from the ≥8-vote OOF audit in `results/lrda_audit.md`. Do **not** start another
width/pooling pretrain. Reconstruction has plateaued; d384 is worse alone.

## What is actually broken

On 6,230 LRDA-argmax windows (15.6% of the eval set, 128 patients):

- Experts put **0.58** mass on LRDA and **0.23** on Other.
- The d256 mean MAE puts **0.21** on LRDA and **0.44** on Other.
- EfficientNet matches the Other dump and also dumps into GRDA (0.22 vs expert 0.06).
- LPD leak (0.15 vs expert 0.09) is real but secondary.
- High-agreement LRDA is *harder* (MAE KL 0.86 vs 0.76 mixed) because models will not
  commit to a peaked target.
- Delta-band laterality: LRDA 0.12, LPD 0.13, GRDA 0.06. Laterality separates GRDA, not
  LPD vs LRDA.

Post-hoc surgery on cached MAE OOF (eval-tuned, so slightly optimistic):

| tweak | overall KL | LRDA KL |
|---|---|---|
| none | 0.656 | 0.788 |
| ×1.5 LRDA | **0.650** | 0.649 |
| ×0.5 Other | **0.625** | 0.690 |

The representation already contains LRDA. The head/prior will not use it. That is the
MAE paper's next experiment, not BrainBERT and not a bigger ViT.

## Queue (running)

`scripts/run_mae_levers.sh` on the one MPS GPU (~2.5 h per two-stage; cached/resumable).

1. Stage-2 mixup α=0
2. Class-weighted KL (`inv_sqrt`) + mixup-off
3. Laterality token + mixup-off
4. encoder_lr_s2 ∈ {3e-6, 3e-5}, epochs_s2=12, LLRD 0.8 (all mixup-off)
5. TTA on nomix and laterality

Results append to `results/mae_levers.csv` with overall, LRDA, Other, p_LRDA.

## Do not do

- Wider encoder / attn / concat pooling — already negative.
- More pretrain epochs — recon plateau, KL does not follow.
- Hard-label CE — wrong metric.
- 7-model blend as an LRDA model — overall 0.541 but LRDA recall 0.056.
- BrainBERT until mixup/prior is tried — LPD↔LRDA is the residual after laterality, not the first error.

## How to score

Every run must report **overall, LRDA, Other, p_LRDA on LRDA-argmax**, not just `METRIC kl=`.
A run that lowers overall by dumping more mass on Other has failed the paper claim.
