#!/usr/bin/env bash
# Round 9 (r9_dpo): Halo DistributedDPOTrainer (dpo_gemma4_r9.yaml on dpo_r9.jsonl, 2 epochs on 2x H200), CPU merge,
# same-job vLLM 3-seed eval, and deterministic Judge Step 1 (--backend hf seed 42 + retention) on H200.
# Leaves DrZayed/labelguard-gemma4-26b-a4b-r4 frozen on Hub.
#
#   bash competition/run_round9_modal.sh
#   DRY_RUN=1 bash competition/run_round9_modal.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODAL="${MODAL:-modal}"
GPU="${GPU:-H200}"
PUSH="${PUSH:-0}"
DRY_RUN="${DRY_RUN:-0}"
ROUND_TAG="r9_dpo"
R9_REPO="${R9_REPO:-DrZayed/labelguard-gemma4-26b-a4b-r9-dpo}"
FROZEN_R4_REPO="DrZayed/labelguard-gemma4-26b-a4b-r4"
EVAL_DATASET="competition/data/eval_triplets.jsonl"
LOG="competition/results/round9_modal.log"

if [ "$R9_REPO" = "$FROZEN_R4_REPO" ]; then
  echo "refusing to push to frozen round-4 repository $R9_REPO" >&2
  exit 2
fi

mkdir -p competition/results
exec > >(tee -a "$LOG") 2>&1
echo "== run_round9_modal.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) GPU=$GPU PUSH=$PUSH DRY_RUN=$DRY_RUN"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}

if [ "$DRY_RUN" != "1" ] && [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

PUSH_FLAGS=""
if [ "$PUSH" = "1" ]; then
  PUSH_FLAGS="--push-to-hub --hub-model-id $R9_REPO"
fi

if [ "$DRY_RUN" != "1" ] && [ -s "competition/results/eval_tuned_${ROUND_TAG}_seed44.json" ]; then
  echo "== reusing existing eval_*_${ROUND_TAG}_seed*.json (skipping train-dpo and eval)"
else
  # shellcheck disable=SC2086
  run "$MODAL" run competition/modal_run.py --mode train-dpo --round-tag "$ROUND_TAG" --ep 2 --gpu "$GPU" \
    $PUSH_FLAGS
  run "$MODAL" run competition/modal_run.py --mode eval --round-tag "$ROUND_TAG" --gpu "$GPU" \
    --eval-dataset "$EVAL_DATASET"
fi
run "$MODAL" run competition/modal_run.py --mode hf-eval --round-tag "$ROUND_TAG" --gpu "$GPU" \
  --hf-seeds 42 --skip-base --local-merged-tag "$ROUND_TAG" --eval-dataset "$EVAL_DATASET"
echo "== done; log: $LOG"
