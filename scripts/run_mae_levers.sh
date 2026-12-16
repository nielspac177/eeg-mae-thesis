#!/usr/bin/env bash
# Serialized MAE levers on the champion d256 mean (one MPS GPU).
# Order matches eeg_mae/docs/mae_next_levers.md. Each step is cached/resumable.
# Usage: bash scripts/run_mae_levers.sh
set -u
if [ -z "${CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -i env CAFFEINATED=1 bash "$0" "$@"
fi
cd "$(dirname "$0")/.."
PY="$HOME/venvs/hms/bin/python"
export PYTHONUNBUFFERED=1 PYTHONPATH=src MPLCONFIGDIR=/tmp/mpl
LOGDIR="$HOME/.cache/eeg_mae/runs"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/mae_levers.log"

D256="runs/pretrain/mae_d256_h8/snapshots/encoder_ep90.pt"
COMMON=(--enc-dim 256 --enc-heads 8 --pretrained "$D256" --pooling mean
        --min-votes-s1 3 --epochs-s1 3 --no-progress)

step () {
  local label="$1"; shift
  echo "==== [$(date '+%F %T')] START: $label ====" | tee -a "$LOG"
  if "$@" >>"$LOG" 2>&1; then echo "==== [$(date '+%F %T')] DONE:  $label ====" | tee -a "$LOG"
  else echo "==== [$(date '+%F %T')] FAIL ($?): $label ====" | tee -a "$LOG"; return 1; fi
}

echo "######## MAE levers started $(date '+%F %T') ########" | tee -a "$LOG"

# 1. Stage-2 mixup off (the Other-dump test).
step "nomix s2" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 8 --mixup-s2 0

# 2. Class-weighted KL on stage 2, still mixup-off.
step "class-weight inv_sqrt + nomix s2" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_cw_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 8 --mixup-s2 0 \
  --class-weight inv_sqrt

# 3. Laterality token, mixup-off, no new pretrain.
step "laterality + nomix s2" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_lat_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 8 --mixup-s2 0 \
  --laterality

# 4. Champion fine-tune sweep (mixup-off, no laterality).
step "encoder_lr_s2=3e-6 + nomix" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_elr3e6_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 8 --mixup-s2 0 \
  --encoder-lr-s2 3e-6
step "encoder_lr_s2=3e-5 + nomix" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_elr3e5_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 8 --mixup-s2 0 \
  --encoder-lr-s2 3e-5
step "epochs_s2=12 + nomix" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_ep12_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 12 --mixup-s2 0
step "llrd=0.8 + nomix" "$PY" -m eeg_mae.cli.twostage_push \
  --name twostage_mae_mean_llrd08_nomixs2_v3-8 "${COMMON[@]}" --epochs-s2 8 --mixup-s2 0 \
  --llrd 0.8

# 5. TTA on mixup-off (and laterality, whose head shape differs).
step "TTA nomix s2" "$PY" -m eeg_mae.cli.tta_twostage --name twostage_mae_mean_nomixs2_v3-8
step "TTA laterality" "$PY" -m eeg_mae.cli.tta_twostage --name twostage_mae_mean_lat_nomixs2_v3-8 --laterality

echo "######## MAE levers finished $(date '+%F %T') ########" | tee -a "$LOG"
echo "See $LOG and eeg_mae/results/mae_levers.csv"
