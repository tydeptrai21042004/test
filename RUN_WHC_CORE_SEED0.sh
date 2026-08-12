#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
# First five ordered variants: canonical DT1D, previous Compact-NoProj,
# Compact-L1 without weighting, final WHC p=1, WHC without projection.
python tools/run_cnn_paper.py \
  --manifest configs/ablations/whc_compact_ablation.yaml \
  --target "${TARGET:-whc_ablation_dtd_r18}" \
  --seeds 0 \
  --methods target \
  --max-runs 5 \
  --data-path "${DATA_PATH:-data}" \
  --device "${DEVICE:-cuda}" \
  --output-root "${OUTPUT_ROOT:-outputs/whc_core_seed0}" \
  --skip-if-complete
