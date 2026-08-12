#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
python tools/run_cnn_paper.py \
  --manifest configs/ablations/whc_compact_ablation.yaml \
  --target "${TARGET:-whc_ablation_dtd_r18,whc_ablation_flowers_b0}" \
  --seeds 0,1,2 \
  --methods target \
  --data-path "${DATA_PATH:-data}" \
  --device "${DEVICE:-cuda}" \
  --output-root "${OUTPUT_ROOT:-outputs/whc_ablation_3seed}" \
  --skip-if-complete
