#!/usr/bin/env bash
# Round 6 (r6_fix): high-signal GRPO with gold-free Turn-1+Turn-2 rollouts, teacher-anchored 0/k rescue,
# White Circle view:full scoring, 2-epoch GRPO (grad_accum=8, lr=2e-5), same-job vLLM 3-seed eval, and
# deterministic Judge Step 1 (--backend hf seed 42 + retention) on H200. Leaves DrZayed/labelguard-gemma4-26b-a4b-r4
# frozen on Hub. If an earlier --mode hf-eval is still running locally, waits for it to finish before starting.
#
#   bash competition/run_round6_modal.sh
#   DRY_RUN=1 bash competition/run_round6_modal.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODAL="${MODAL:-modal}"
GPU="${GPU:-H200}"
PUSH="${PUSH:-0}"
DRY_RUN="${DRY_RUN:-0}"
ROUND_TAG="r6_fix"
R6_REPO="${R6_REPO:-DrZayed/labelguard-gemma4-26b-a4b-r6-fix}"
FROZEN_R4_REPO="DrZayed/labelguard-gemma4-26b-a4b-r4"
TRAIN_PROMPTS="competition/data/train_triplets.jsonl"
EVAL_DATASET="competition/data/eval_triplets.jsonl"
LOG="competition/results/round6_modal.log"

if [ "$R6_REPO" = "$FROZEN_R4_REPO" ]; then
  echo "refusing to push to frozen round-4 repository $R6_REPO" >&2
  exit 2
fi

mkdir -p competition/results
exec > >(tee -a "$LOG") 2>&1
echo "== run_round6_modal.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) GPU=$GPU PUSH=$PUSH DRY_RUN=$DRY_RUN"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}

if [ "$DRY_RUN" != "1" ]; then
  while pgrep -f "competition/modal_run\.py --mode hf-eval" >/dev/null 2>&1; do
    echo "waiting 20s for active hf-eval run to finish..."
    sleep 20
  done
  if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
  fi
fi

PUSH_FLAGS=""
if [ "$PUSH" = "1" ]; then
  PUSH_FLAGS="--push-to-hub --hub-model-id $R6_REPO"
fi

if [ "$DRY_RUN" != "1" ] && [ -s "competition/results/rollouts_${ROUND_TAG}.jsonl" ] && [ -s "competition/results/rollouts_turn1_${ROUND_TAG}.jsonl" ]; then
  echo "== reusing existing rollouts_${ROUND_TAG}.jsonl + rollouts_turn1_${ROUND_TAG}.jsonl"
else
  run "$MODAL" run competition/modal_run.py --mode rollouts --routing gold_free --include-turn1-routing \
    --round-tag "$ROUND_TAG" --gpu "$GPU" --prompts "$TRAIN_PROMPTS"
fi
if [ "$DRY_RUN" != "1" ] && [ -s "competition/data/offline_grpo_${ROUND_TAG}.jsonl" ]; then
  echo "== reusing existing competition/data/offline_grpo_${ROUND_TAG}.jsonl"
else
  run "$MODAL" run competition/modal_run.py --mode score --round-tag "$ROUND_TAG" \
    --rescue-all-fail --max-pass-rate 0.88 --max-per-group 5
fi
# shellcheck disable=SC2086
run "$MODAL" run competition/modal_run.py --mode train --round-tag "$ROUND_TAG" --ep 2 --grad-accum 8 \
  --gpu "$GPU" $PUSH_FLAGS
if [ "$DRY_RUN" != "1" ] && [ -s "competition/results/eval_tuned_${ROUND_TAG}_seed44.json" ]; then
  echo "== reusing existing eval_*_${ROUND_TAG}_seed*.json"
else
  run "$MODAL" run competition/modal_run.py --mode eval --round-tag "$ROUND_TAG" --gpu "$GPU" \
    --eval-dataset "$EVAL_DATASET"
fi
run "$MODAL" run competition/modal_run.py --mode hf-eval --round-tag "$ROUND_TAG" --gpu "$GPU" \
  --hf-seeds 42 --skip-base --local-merged-tag "$ROUND_TAG" --eval-dataset "$EVAL_DATASET"
echo "== done; log: $LOG"
