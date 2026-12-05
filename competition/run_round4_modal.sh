#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p competition/results
exec > >(tee -a competition/results/round4_modal.log) 2>&1

set -a
# shellcheck source=/dev/null
source .env
set +a

if [[ "${1:-}" != "--from-score" ]]; then
  modal run competition/modal_run.py --mode rollouts --gpu H200 --prompts competition/data/train_triplets.jsonl
fi
modal run competition/modal_run.py --mode score
modal run competition/modal_run.py --mode train --gpu H200 --ep 2 --push-to-hub --hub-model-id DrZayed/labelguard-gemma4-26b-a4b-r4
modal run competition/modal_run.py --mode eval --gpu H200 --eval-dataset competition/data/eval_triplets.jsonl
