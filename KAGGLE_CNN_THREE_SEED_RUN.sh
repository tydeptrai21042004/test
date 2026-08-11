#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
SEEDS="${SEEDS:-0,1,2}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/outputs/kaggle_dt1d_revision}"
RUN_COMPARISON="${RUN_COMPARISON:-1}"
RUN_ABLATION="${RUN_ABLATION:-1}"
[[ "$SEEDS" == "0,1,2" ]] || { echo "Publication runs require SEEDS=0,1,2" >&2; exit 2; }
mkdir -p "$OUTPUT_ROOT"
python -m pip install -q --upgrade-strategy only-if-needed -r "$ROOT/requirements-kaggle.txt"
python -m pytest -q | tee "$OUTPUT_ROOT/pytest.txt"
python "$ROOT/tools/validate_dt1d.py"
python "$ROOT/tools/benchmark_reviewer_efficiency.py" --device "$DEVICE" \
  --methods dt1d,plain_axial,direct_symmetric,reduced_symmetric,group_shared_coarse \
  --warmup 10 --iterations 50 --output "$OUTPUT_ROOT/efficiency"
if [[ "$RUN_COMPARISON" == "1" ]]; then
  python "$ROOT/tools/run_cnn_paper.py" --target table_14_15 --seeds "$SEEDS" \
    --data-path "$DATA_DIR" --device "$DEVICE" --skip-if-complete \
    --output-root "$OUTPUT_ROOT/comparison"
fi
if [[ "$RUN_ABLATION" == "1" ]]; then
  SEEDS="$SEEDS" DATA_PATH="$DATA_DIR" DEVICE="$DEVICE" \
    BASE_OUTPUT="$OUTPUT_ROOT/ablation" bash "$ROOT/RUN_ALL_ABLATIONS.sh" --skip-if-complete
fi
python - "$OUTPUT_ROOT" <<'PY'
import shutil, sys
from pathlib import Path
root=Path(sys.argv[1])
if root.exists():
    print(shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name))
PY
