# Kaggle cell — final fast paper ablation

Use a Kaggle notebook with **Internet ON** and **GPU accelerator ON**. If Kaggle exposes two GPUs, the launcher uses both automatically.

```bash
%%bash
set -Eeuo pipefail

REPO_URL="https://github.com/tydeptrai21042004/DT1D-Adapter-Lightweight-Axial-Filtering-for-Parameter-Efficient-Fine-Tuning-of-Visual-Backbones.git"
BRANCH="main"
# For the final paper, replace this with the exact frozen commit hash after you push this corrected package.
REPO_COMMIT="${REPO_COMMIT:-}"

WORKDIR="/kaggle/working"
REPO_DIR="$WORKDIR/DT1D-Adapter"

rm -rf "$REPO_DIR"
git clone --depth 1 --single-branch --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
cd "$REPO_DIR"

if [[ -n "$REPO_COMMIT" ]]; then
  git fetch --depth 1 origin "$REPO_COMMIT"
  git checkout --detach "$REPO_COMMIT"
fi

git rev-parse HEAD

# Keep Kaggle's CUDA-enabled torch/torchvision. Install only add-ons used by the repo.
python -m pip install -q --upgrade-strategy only-if-needed \
  "timm==1.0.15" \
  "thop==0.1.1.post2209072238" \
  "fvcore==0.1.5.post20221221" \
  "PyYAML>=6,<7" \
  "pandas>=2"

# Fast fail before spending GPU hours.
python -m pytest -q \
  tests/test_fast_paper_ablation.py \
  tests/test_hook_adapter_connectivity.py \
  tests/test_canonical_o4_default.py

export DATA_PATH="$WORKDIR/dt1d_data"
export OUTPUT_ROOT="$WORKDIR/dt1d_paper_ablation_144"
export RESULT_ZIP="$WORKDIR/dt1d_paper_ablation_144.zip"
export KEEP_CHECKPOINTS=0

bash RUN_FAST_PAPER_ABLATIONS.sh

echo
ls -lh "$RESULT_ZIP"
echo "Finished: $RESULT_ZIP"
```

The permanent manifest contains 24 unique configurations × 2 settings × 3 seeds = 144 real trainings. `final_o4_orth_reference` is generated as an alias of the already-measured `final_o4_orth` row, so the reviewer table can contain the logical reference row without six redundant retrainings.
