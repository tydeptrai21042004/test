#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="${OUTPUT_ROOT:-outputs/whc_p2_efficiency_reviewer}"
mkdir -p "$OUT"
for BS in 1 16 64; do
  python tools/benchmark_reviewer_efficiency.py \
    --methods whc_p2,compact_l1,dt1d,previous_style_routed_dt1d,plain_axial \
    --backbone resnet18 \
    --num-classes 47 \
    --input-size 224 \
    --batch-size "$BS" \
    --warmup 100 \
    --iterations 500 \
    --device cuda \
    --cache-dt1d \
    --output "$OUT/batch_${BS}"
done
