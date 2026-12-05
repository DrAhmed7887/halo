#!/usr/bin/env bash
# PDCA round after round 5: Step 0 (recover the exact round-4 rows from the Modal volume), then either the
# self-Step-7 (retrain the recipe from the recovered rows and evaluate) or R6-fix (gold-free routing, new rollouts).
# Run it from Ahmed's terminal: Modal's gRPC does not connect from the agent sandbox. Everything is round-tagged and
# refuses to overwrite; DrZayed/labelguard-gemma4-26b-a4b-r4 on the Hub is frozen and is only ever read.
#
#   bash competition/run_pdca_modal.sh                 # auto: recover-r4, then self-Step-7 if recovered else R6-fix
#   PDCA_PATH=r6fix bash competition/run_pdca_modal.sh # skip recovery, run R6-fix
#   PDCA_PATH=r6rep bash competition/run_pdca_modal.sh # skip recovery, run R6-rep (R4 routing, fresh rollouts)
#   DRY_RUN=1 bash competition/run_pdca_modal.sh       # print the commands, call nothing
# Env: MODAL (modal binary), GPU (default H200, the hardware every number was measured on), PDCA_PATH=auto|r4|r6fix|r6rep, PUSH=1 (push the retrained checkpoint to a *new private* repo;
# merged checkpoints are ~52 GB and HF private storage is nearly full), DRY_RUN=1. Needs `modal setup` done and, for
# R6-fix scoring, WHITECIRCLE_API_KEY (read from .env when present; never printed).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODAL="${MODAL:-modal}"
PDCA_PATH="${PDCA_PATH:-auto}"
PUSH="${PUSH:-0}"
GPU="${GPU:-H200}"
DRY_RUN="${DRY_RUN:-0}"
FROZEN_R4_REPO="DrZayed/labelguard-gemma4-26b-a4b-r4"
SELF_REPO="${SELF_REPO:-DrZayed/labelguard-gemma4-26b-a4b-r4-selfretrain}"
R6_REPO="${R6_REPO:-DrZayed/labelguard-gemma4-26b-a4b-r6-fix}"
R6_REP_REPO="${R6_REP_REPO:-DrZayed/labelguard-gemma4-26b-a4b-r6-rep}"
EVAL_DATASET="competition/data/eval_triplets.jsonl"
TRAIN_PROMPTS="competition/data/train_triplets.jsonl"
VERIFICATION="competition/results/r4_recovery_verification.json"
LOG="competition/results/pdca_modal.log"

mkdir -p competition/results
exec > >(tee -a "$LOG") 2>&1
echo "== run_pdca_modal.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) PDCA_PATH=$PDCA_PATH PUSH=$PUSH DRY_RUN=$DRY_RUN"

case "$PDCA_PATH" in auto | r4 | r6fix | r6rep) ;; *) echo "PDCA_PATH must be auto, r4, r6fix or r6rep" >&2; exit 2 ;; esac
for repo in "$SELF_REPO" "$R6_REPO" "$R6_REP_REPO"; do
  if [ "$repo" = "$FROZEN_R4_REPO" ]; then
    echo "refusing to push to the frozen round-4 repository $repo" >&2
    exit 2
  fi
done

run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}

push_args() { # $1 = repo; prints the push flags only when PUSH=1
  if [ "$PUSH" = "1" ]; then echo "--push-to-hub --hub-model-id $1"; fi
}

recovered() {
  [ "$DRY_RUN" != "1" ] && [ -f "$VERIFICATION" ] && grep -q '"recovered": true' "$VERIFICATION"
}

self_step7() {
  # Judge Step 7, run by us: the a9ae1fc3 recipe on the recovered rows, evaluated against base in one job.
  run "$MODAL" run competition/modal_run.py --mode train --round-tag r4 --ep 2 --gpu "$GPU" $(push_args "$SELF_REPO")
  run "$MODAL" run competition/modal_run.py --mode eval --round-tag r4 --gpu "$GPU" --eval-dataset "$EVAL_DATASET"
  # The judges' default backend, on base and on the frozen r4 checkpoint (read only), seed 42 only: the parity check.
  # Seeds 43 and 44 follow with HF_SEEDS=42,43,44 once seed 42 agrees with the vLLM numbers.
  run "$MODAL" run competition/modal_run.py --mode hf-eval --round-tag r4 --gpu "$GPU" --hf-seeds "${HF_SEEDS:-42}" \
    --eval-dataset "$EVAL_DATASET" --hub-model-id "$FROZEN_R4_REPO"
}

r6_arm() { # $1 = routing (gold_free | scr_hold), $2 = round tag, $3 = push repo
  # One variable changed against R4. gold_free: turn 1 on every row, error tool responses fed back, as eval.py runs it
  # (R6-fix). scr_hold: the R4 routing with fresh rollouts, the honest reproducibility proxy (R6-rep). R4 prompt and
  # config unchanged; nothing is pushed to the r4 repository.
  run "$MODAL" run competition/modal_run.py --mode rollouts --routing "$1" --round-tag "$2" --gpu "$GPU" \
    --prompts "$TRAIN_PROMPTS"
  if [ "$DRY_RUN" != "1" ] && [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
  fi
  run "$MODAL" run competition/modal_run.py --mode score --round-tag "$2"
  run "$MODAL" run competition/modal_run.py --mode train --round-tag "$2" --ep 2 --gpu "$GPU" $(push_args "$3")
  run "$MODAL" run competition/modal_run.py --mode eval --round-tag "$2" --gpu "$GPU" --eval-dataset "$EVAL_DATASET"
}

r6_fix() { r6_arm gold_free r6_fix "$R6_REPO"; }
r6_rep() { r6_arm scr_hold r6_rep "$R6_REP_REPO"; }

if [ "$PDCA_PATH" = "auto" ] || [ "$PDCA_PATH" = "r4" ]; then
  echo "== Step 0: recover the round-4 rows (CPU only) and list the adapter and merged_ckpt directories"
  run "$MODAL" run competition/modal_run.py --mode recover-r4
fi

case "$PDCA_PATH" in
  r4)
    self_step7
    ;;
  r6fix)
    r6_fix
    ;;
  r6rep)
    r6_rep
    ;;
  auto)
    if recovered; then
      echo "== round-4 rows recovered: self-Step-7"
      self_step7
    else
      echo "== round-4 rows not recovered (or DRY_RUN): R6-fix"
      r6_fix
    fi
    ;;
esac
echo "== done; verification: $VERIFICATION; log: $LOG"
