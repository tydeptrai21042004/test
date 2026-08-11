#!/usr/bin/env bash
set -euo pipefail

# Side-by-side old DT1D vs new AAI-DT1D.
# Override these through environment variables when needed.
DATASET="${DATASET:-flowers102}"
BACKBONE="${BACKBONE:-resnet18}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SEEDS="${SEEDS:-0 1 2}"
LR="${LR:-0.005}"
DATA_PATH="${DATA_PATH:-./data}"
OUT_ROOT="${OUT_ROOT:-./outputs/dt1d_vs_aai}"

COMMON=(
  --dataset "$DATASET"
  --backbone "$BACKBONE"
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --lr "$LR"
  --data_path "$DATA_PATH"
  --dt_alpha_group 16
  --dt_active_offsets 1,2,4,8
  --dt_detail_basis orth
  --dt_detail_components offset4
  --dt_project_l1 true
  --dt_use_pointwise false
  --final_test true
)

for seed in $SEEDS; do
  echo "=== OLD DT1D | seed=$seed ==="
  python main.py \
    "${COMMON[@]}" \
    --seed "$seed" \
    --tuning_method dt \
    --dt_axis hw \
    --dt_gate_init 0.01 \
    --dt_cache_kernel false \
    --output_dir "$OUT_ROOT/old_dt1d/seed_${seed}"

  echo "=== NEW AAI-DT1D | seed=$seed ==="
  python main.py \
    "${COMMON[@]}" \
    --seed "$seed" \
    --tuning_method aai_dt \
    --aai_start_axis h \
    --aai_gate_init 1.0 \
    --aai_cache_kernel true \
    --output_dir "$OUT_ROOT/aai_dt1d/seed_${seed}"
done
