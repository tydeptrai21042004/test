#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEEDS="${SEEDS:-0,1,2}"
DATA_PATH="${DATA_PATH:-$ROOT/data}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/outputs/ablations/reviewer_requested}"
exec python "$ROOT/tools/run_cnn_paper.py" \
  --manifest "$ROOT/configs/ablations/reviewer_requested_ablation.yaml" \
  --target all --methods target --seeds "$SEEDS" \
  --data-path "$DATA_PATH" --device "$DEVICE" --output-root "$OUTPUT_ROOT" "$@"
