#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
python tools/run_cnn_paper.py \
  --manifest configs/ablations/whc_p2_reviewer_ablation.yaml \
  --target all \
  --seeds 0,1,2 \
  --methods target \
  --data-path "${DATA_PATH:-data}" \
  --device "${DEVICE:-cuda}" \
  --output-root "${OUTPUT_ROOT:-outputs/whc_p2_reviewer_3seed_all}"
