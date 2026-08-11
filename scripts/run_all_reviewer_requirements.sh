#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS="${SEEDS:-0,1,2}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
DEVICE="${DEVICE:-cuda}"
PLAN_ONLY="${PLAN_ONLY:-0}"
RUN_ABLATIONS="${RUN_ABLATIONS:-1}"
RUN_DENSE="${RUN_DENSE:-1}"
RUN_EFFICIENCY="${RUN_EFFICIENCY:-1}"

python "$ROOT/tools/validate_all_configs.py"
extra=()
if [[ "$PLAN_ONLY" == "1" ]]; then extra+=(--plan-only); else extra+=(--skip-if-complete); fi

if [[ "$RUN_ABLATIONS" == "1" ]]; then
  SEEDS="$SEEDS" DATA_PATH="$DATA_ROOT" DEVICE="$DEVICE" \
    BASE_OUTPUT="$ROOT/outputs/reviewer_ablations" \
    bash "$ROOT/RUN_ALL_ABLATIONS.sh" "${extra[@]}"
fi

if [[ "$RUN_DENSE" == "1" ]]; then
  python "$ROOT/tools/run_dense_paper.py" --target all --methods target --seeds "$SEEDS" \
    --data-root "$DATA_ROOT" --device "$DEVICE" \
    --output-root "$ROOT/outputs/dense_prediction" "${extra[@]}"
fi

if [[ "$RUN_EFFICIENCY" == "1" && "$PLAN_ONLY" != "1" ]]; then
  python "$ROOT/tools/benchmark_reviewer_efficiency.py" \
    --methods dt1d,previous_style_routed_dt1d,plain_axial,full,linear,conv,residual,bam,ssf,lora_conv,bitfit \
    --device "$DEVICE" --input-size 224 --batch-size 1 \
    --warmup 20 --iterations 100 \
    --output "$ROOT/outputs/reviewer_efficiency"
fi
