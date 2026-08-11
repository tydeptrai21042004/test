#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SEEDS="${SEEDS:-0,1,2}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/outputs/ablations/core_table_02}"
python "$ROOT/tools/run_cnn_paper.py" \
  --manifest "$ROOT/configs/ablations/core_ablation.yaml" \
  --target ablation_core_resnet18_dtd --methods target --seeds "$SEEDS" \
  --data-path "$DATA_DIR" --device "$DEVICE" --output-root "$OUTPUT_ROOT" --skip-if-complete
python "$ROOT/tools/aggregate_cnn_paper.py" \
  --root "$OUTPUT_ROOT" --target ablation_core_resnet18_dtd --require-seeds "$SEEDS"
