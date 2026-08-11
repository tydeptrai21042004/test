#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MANIFEST="${MANIFEST:-configs/ablations/fast_paper_ablation.yaml}"
SEEDS="${SEEDS:-0,1,2}"
DATA_PATH="${DATA_PATH:-/kaggle/working/dt1d_data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/kaggle/working/dt1d_paper_ablation_144}"
RESULT_ZIP="${RESULT_ZIP:-/kaggle/working/dt1d_paper_ablation_144.zip}"
PLAN_ROOT="${PLAN_ROOT:-/kaggle/working/dt1d_plan_check}"
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-0}"

mkdir -p "$DATA_PATH" "$OUTPUT_ROOT"
rm -rf "$PLAN_ROOT"

python tools/run_cnn_paper.py \
  --manifest "$MANIFEST" --target all --methods target --seeds "$SEEDS" \
  --data-path "$DATA_PATH" --device cuda --output-root "$PLAN_ROOT" --plan-only \
  > "$OUTPUT_ROOT/plan_stdout.txt"

python - "$PLAN_ROOT/execution_plan.json" <<'PYPLAN'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
plan = json.loads(p.read_text())
if plan['run_count'] != 144:
    raise SystemExit(f"Expected 144 unique runs, got {plan['run_count']}")
print('PLAN VERIFIED: 144 = 24 unique variants x 2 settings x 3 seeds')
PYPLAN
rm -rf "$PLAN_ROOT"

GPU_COUNT=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
fi

TARGET_A="paper_dtd_resnet18"
TARGET_B="paper_flowers102_efficientnetb0"

run_target() {
  local gpu="$1" target="$2" worker_root="$3" log="$4"
  CUDA_VISIBLE_DEVICES="$gpu" python tools/run_cnn_paper.py \
    --manifest "$MANIFEST" --target "$target" --methods target --seeds "$SEEDS" \
    --data-path "$DATA_PATH" --device cuda --output-root "$worker_root" \
    --skip-if-complete >"$log" 2>&1
}

if [[ "$GPU_COUNT" -ge 2 ]]; then
  echo "Using two GPUs in parallel: GPU0=$TARGET_A, GPU1=$TARGET_B"
  run_target 0 "$TARGET_A" "$OUTPUT_ROOT/gpu0" "$OUTPUT_ROOT/gpu0.log" & PID_A=$!
  run_target 1 "$TARGET_B" "$OUTPUT_ROOT/gpu1" "$OUTPUT_ROOT/gpu1.log" & PID_B=$!
  while kill -0 "$PID_A" 2>/dev/null || kill -0 "$PID_B" 2>/dev/null; do
    sleep 60
    DONE=$(find "$OUTPUT_ROOT" -type f -name run_status.json -print0 2>/dev/null | xargs -0 -r grep -l '"return_code": 0' | wc -l | tr -d ' ')
    echo "[heartbeat] completed unique runs: ${DONE}/144"
  done
  STATUS=0
  wait "$PID_A" || STATUS=$?
  wait "$PID_B" || STATUS=$?
  if [[ "$STATUS" -ne 0 ]]; then
    echo "At least one worker failed. Inspect $OUTPUT_ROOT/gpu0.log and gpu1.log." >&2
    exit "$STATUS"
  fi
else
  echo "One GPU detected; running the two targets sequentially."
  python tools/run_cnn_paper.py \
    --manifest "$MANIFEST" --target "$TARGET_A" --methods target --seeds "$SEEDS" \
    --data-path "$DATA_PATH" --device cuda --output-root "$OUTPUT_ROOT/gpu0" --skip-if-complete \
    | tee "$OUTPUT_ROOT/gpu0.log"
  python tools/run_cnn_paper.py \
    --manifest "$MANIFEST" --target "$TARGET_B" --methods target --seeds "$SEEDS" \
    --data-path "$DATA_PATH" --device cuda --output-root "$OUTPUT_ROOT/gpu1" --skip-if-complete \
    | tee "$OUTPUT_ROOT/gpu1.log"
fi

python tools/aggregate_cnn_paper.py \
  --root "$OUTPUT_ROOT" --output-dir "$OUTPUT_ROOT/aggregated" --require-seeds "$SEEDS"

python tools/add_final_reference_alias.py --aggregated-dir "$OUTPUT_ROOT/aggregated"

python - "$OUTPUT_ROOT/aggregated/aggregation_summary.json" <<'PYDONE'
import json, sys
from pathlib import Path
summary = json.loads(Path(sys.argv[1]).read_text())
if summary['successful_run_count'] != 144:
    raise SystemExit(f"Expected 144 successful unique runs, got {summary['successful_run_count']}")
if not summary['all_groups_complete']:
    raise SystemExit('At least one 3-seed group is incomplete.')
print('ALL COMPLETE: 144/144 unique runs. Final reference alias added for paper tables.')
PYDONE

if [[ "$KEEP_CHECKPOINTS" != "1" ]]; then
  find "$OUTPUT_ROOT" -type f -name 'checkpoint*.pth' -delete
fi

python - "$OUTPUT_ROOT" "$RESULT_ZIP" <<'PYZIP'
import shutil, sys
from pathlib import Path
root, destination = map(Path, sys.argv[1:3])
if destination.exists(): destination.unlink()
created = Path(shutil.make_archive(str(destination.with_suffix('')), 'zip', root_dir=root.parent, base_dir=root.name))
if created != destination: created.replace(destination)
print(f'RESULT ZIP: {destination} ({destination.stat().st_size/1024**2:.2f} MB)')
PYZIP
