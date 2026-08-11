#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Keep CPU validation deterministic and prevent BLAS/OpenMP oversubscription.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

python tools/verify_reproducibility_package.py
python tools/validate_all_configs.py --output "$TMP/all_config_validation.json"
python -m compileall -q main.py dense_main.py engine.py datasets dense_prediction models tools tests
pytest -q
python tools/validate_dt1d.py --output "$TMP/dt1d_validation.json"

# Preflight the three explicitly separated ablation categories.
for manifest in \
  configs/ablations/core_ablation.yaml \
  configs/ablations/needed_ablation.yaml \
  configs/ablations/reviewer_requested_ablation.yaml
do
  python tools/preflight_cnn_matrix.py \
    --manifest "$manifest" --target all --forward-check --backward-check \
    --input-size 16 --batch-size 2 --fixed-num-classes 47 \
    --output "$TMP/$(basename "$manifest" .yaml)_preflight.json"
done

# Matched uncached profiler: final proposal, previous-style routed control,
# and earlier plain axial baseline.  Optional DT1D caching is deployment-only.
python tools/benchmark_reviewer_efficiency.py \
  --methods dt1d,previous_style_routed_dt1d,plain_axial \
  --device cpu --input-size 32 --batch-size 2 \
  --warmup 0 --iterations 1 \
  --output "$TMP/efficiency"

# Exercise manifest-driven dense tasks only when the optional dense manifest is present.
if [[ -f configs/dense/dense_prediction_manifest.yaml ]]; then
  for target in \
    binary_deeplab_pennfudan \
    binary_deeplab_drive \
    binary_vit_pennfudan \
    binary_vit_drive \
    semantic_pet_deeplab \
    detection_pet_fasterrcnn
  do
    python tools/run_dense_paper.py \
      --target "$target" --methods dt --seeds 0 --smoke \
      --device cpu --num-workers 0 \
      --output-root "$TMP/dense_smoke"
  done
fi

while IFS= read -r -d '' file; do
  bash -n "$file"
done < <(find . -maxdepth 5 -type f -name '*.sh' -print0)

printf 'Release validation passed. Temporary reports: %s\n' "$TMP"
