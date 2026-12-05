#!/usr/bin/env bash
# Medication-gate eval over seeds 42, 43 and 44. Defaults run offline (mock backend, gold policy: a pipeline check
# that needs no model, key or network). Score a real model with BACKEND=hf (or vllm) and MODEL=<hub id>.
# Reports go outside the repository, to $OUT_DIR.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ -z "${PYTHON:-}" ]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PYTHON=python3
  elif [ -x /opt/homebrew/bin/python3 ]; then
    PYTHON=/opt/homebrew/bin/python3
  else
    PYTHON=python3
  fi
fi
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
BACKEND="${BACKEND:-mock}"
MOCK_POLICY="${MOCK_POLICY:-gold}"
DATASET="${DATASET:-competition/data/eval_triplets.jsonl}"
OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/halo-medgate-eval}"

mkdir -p "$OUT_DIR"
if [ "$BACKEND" = "mock" ]; then
  echo "[run_eval.sh] NOTE: BACKEND=mock runs the offline gold-policy pipeline check; 1.0000 is synthetic, NOT a model score." >&2
fi
for seed in 42 43 44; do
  "$PYTHON" competition/eval.py \
    --model "$MODEL" --seed "$seed" --dataset "$DATASET" \
    --backend "$BACKEND" --mock-policy "$MOCK_POLICY" --report_to none \
    --out-json "$OUT_DIR/eval_${BACKEND}_seed${seed}.json"
done
