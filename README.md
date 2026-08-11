# DT1D-Adapter — HOSQ-Lite-C1-O4-Orth

This repository is the cleaned reproducibility package for the manuscript:

> **DT1D-Adapter: Lightweight Axial Filtering for Parameter-Efficient Fine-Tuning of Visual Backbones**

The manuscript has been **submitted to _The Visual Computer_**. Submission does not imply acceptance.

### Fastest-to-slowest Kaggle experiment reruns

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --list
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --rank 1 --skip-if-complete
```

Ablations are separate:

```bash
./RUN_ABLATION_CORE.sh --skip-if-complete
./RUN_ABLATION_NEEDED.sh --skip-if-complete
./RUN_ABLATION_REVIEWER.sh --skip-if-complete
```


## Canonical proposal

`DT1D-Adapter` now refers only to the revised **HOSQ-Lite-C1-O4-Orth** implementation in:

```text
models/dt1d_adapter.py::DT1DAdapter
```

The proposal uses a single fused 17-tap depthwise convolution per enabled axis. Its kernel contains:

- group-shared symmetric coarse coefficients at offsets `0, ±1, ±2, ±4, ±8`;
- a zero-group-mean channel contrast;
- an orthogonal zero-DC detail basis with offset-4 and offset-8 coordinates available for ablation;
- a joint height/width L1 projection;
- a residual scalar gate;
- no multi-branch axis–scale router in the final implementation;
- one orthogonal offset-4 zero-DC detail component in the final configuration;
- no pointwise block in the final configuration.

Legacy DT1D, HCC, SCDQ, MLQ, closed-form-development, and alternative proposal files have been removed from the release.

## Reviewer comparison baseline

The earlier architectural family is represented separately by:

```text
models/plain_axial_depthwise_adapter.py::PlainAxialDepthwiseAdapter
```

It supports three reviewer baselines:

| Mode | Kernel coordinates per channel and axis | Purpose |
|---|---:|---|
| `unrestricted` | 17 | Plain axial depthwise 1D convolution |
| `direct_symmetric` | 9 | Effect of direct symmetry |
| `reduced_symmetric` | 5 | Effect of reduced dyadic support |

These are reviewer baselines and ablations, not alternative DT1D proposals.

## Installation

```bash
python -m pip install -r requirements.txt
```

Recommended environment:

```bash
conda env create -f environment.yml
conda activate dt1d-adapter-1.6.0
```

## Validate the source

```bash
python tools/validate_dt1d.py --output /tmp/dt1d_validation.json
pytest -q
bash scripts/validate_release.sh
```

This release uses a compact manifest-only `configs/` tree with fewer than 99 committed files. Per-run three-seed YAMLs are materialized under each output directory at runtime rather than stored in `configs/`. The non-ablation experiment rerun order is provided in `KAGGLE_EXPERIMENT_ORDER.md` and `configs/run_order/experiments_fastest_to_slowest.yaml`. Ablations are separated into core, needed, and reviewer-requested manifests.

Run a direct FakeData smoke test without `configs/`:

```bash
python main.py \
  --dataset fake --backbone resnet18 --weights none --pretrained false \
  --tuning_method dt --device cpu --use_amp false --input_size 64 \
  --epochs 1 --batch_size 4 --fake_train_size 8 --fake_val_size 4 \
  --fake_test_size 4 --fake_num_classes 5 --num_workers 0 \
  --save_ckpt false --profile_efficiency false --measure_eval_latency false
```

FakeData smoke runs verify execution only and must not be reported in the paper.

The compact `configs/` tree is included in this release.

## Run the ablations

Ablations are deliberately separated by scientific purpose rather than runtime:

```bash
SEEDS=0,1,2 DATA_PATH=/path/to/data DEVICE=cuda ./RUN_ABLATION_CORE.sh --skip-if-complete
SEEDS=0,1,2 DATA_PATH=/path/to/data DEVICE=cuda ./RUN_ABLATION_NEEDED.sh --skip-if-complete
SEEDS=0,1,2 DATA_PATH=/path/to/data DEVICE=cuda ./RUN_ABLATION_REVIEWER.sh --skip-if-complete
```

- **Core (6 variants):** coarse-only, raw detail, canonical O4-Orth, O8, O4+O8, and without joint L1 projection.
- **Needed (9 variants):** axis, group size, gate, pointwise mixing, and active-offset sensitivity.
- **Reviewer requested (9 variants):** plain/direct/reduced axial controls and direct/shifted/shared/routing controls.

Each category includes DTD/ResNet-18 and Flowers102/ResNet-50 targets with seeds `0,1,2`. Use `RUN_ALL_ABLATIONS.sh` to run all three categories.

## Run the complete CNN paper matrix

```bash
python tools/run_cnn_paper.py \
  --target all \
  --seeds 0,1,2 \
  --data-path /path/to/data \
  --device cuda \
  --skip-if-complete
```

The authoritative manifest is:

```text
configs/paper/cnn_three_seed_manifest.yaml
```

Each test result is evaluated at the best validation checkpoint. The aggregation utilities require complete seed groups before reporting mean ± sample standard deviation.

## Direct commands

Final DT1D proposal:

```bash
python main.py \
  --dataset dtd --data_path /path/to/data \
  --backbone resnet18 --weights DEFAULT \
  --tuning_method dt --freeze_backbone true \
  --dt_axis hw --dt_alpha_group 16 \
  --dt_active_offsets 1,2,4,8 \
  --dt_detail_basis orth --dt_detail_components offset4 \
  --dt_contrast_split 8 --dt_project_l1 true \
  --dt_gate_mode learned --dt_use_pointwise false \
  --dt_padding replicate --device cuda
```

Earlier plain axial depthwise baseline:

```bash
python main.py \
  --dataset dtd --data_path /path/to/data \
  --backbone resnet18 --weights DEFAULT \
  --tuning_method plain_axial --freeze_backbone true \
  --axial_kernel_mode unrestricted --axial_project_l1 false \
  --dt_axis hw --dt_gate_mode learned \
  --dt_use_pointwise false --dt_padding replicate \
  --device cuda
```

## Matched efficiency benchmark

```bash
python tools/benchmark_reviewer_efficiency.py \
  --device cuda \
  --backbone resnet18 \
  --batch-size 1 \
  --warmup 20 \
  --iterations 100 \
  --cache-dt1d
```

The benchmark exports:

- trainable and total parameters;
- adapter and head parameters;
- theoretical FP32/FP16 storage;
- serialized adapter and head storage;
- FLOPs when `fvcore` is installed;
- median and p95 latency;
- throughput;
- peak inference memory.

## Figures

```bash
python tools/plot_figure_03_architecture.py
python tools/plot_figure_04_tradeoff.py
```

Figure 3 represents the actual fused HOSQ-Lite-C1-O4-Orth implementation with the orthogonal offset-4 detail enabled by default. Figure 4 uses a directly labelled logarithmic trainable-parameter axis.

## Main source layout

```text
models/dt1d_adapter.py                 final DT1D proposal
models/plain_axial_depthwise_adapter.py reviewer baseline and staged axial ablations
main.py                                training CLI and insertion logic
configs/ablations/reviewer_requested_ablation.yaml
configs/paper/cnn_three_seed_manifest.yaml
tools/run_cnn_paper.py                 manifest runner
tools/aggregate_cnn_paper.py           three-seed aggregation
tools/benchmark_reviewer_efficiency.py matched efficiency profiler
tools/validate_dt1d.py                 mathematical and execution validation
tests/                                 regression and reproducibility tests
```


## Complete reviewer command

Run the complete classification-ablation, dense-prediction, detection, and matched-efficiency plan with the official three seeds:

```bash
SEEDS=0,1,2 DATA_ROOT=/path/to/data DEVICE=cuda \
  bash scripts/run_all_reviewer_requirements.sh
```

Create and validate every execution plan without training:

```bash
PLAN_ONLY=1 bash scripts/run_all_reviewer_requirements.sh
```

See [REVIEWER_RUNBOOK.md](REVIEWER_RUNBOOK.md). The release commits compact manifests only; runtime materialization produces complete seed groups `0,1,2` without expanding the committed `configs/` tree.

## Reproducibility policy

Official experiments use independent seeds `0,1,2`, deterministic splits where supported, matched pretrained weights, identical schedules per target, and test evaluation at the best validation checkpoint. Hardware-sensitive measurements must be collected on the same device, software stack, precision, input resolution, and batch size.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [MANUSCRIPT_TO_CODE.md](MANUSCRIPT_TO_CODE.md).

## Dense prediction and detection support

The release also contains the dense-prediction experiments described in the manuscript:

| Task | Dataset | Pipeline | Metrics |
|---|---|---|---|
| Binary mask segmentation | PennFudan | DeepLabV3-MobileNetV3-Large | IoU, Dice, pixel accuracy |
| Binary mask segmentation | DRIVE | DeepLabV3-MobileNetV3-Large | IoU, Dice, pixel accuracy |
| Binary mask segmentation | PennFudan | ViT-B/16 + 1x1 dense decoder | IoU, Dice, pixel accuracy |
| Binary mask segmentation | DRIVE | ViT-B/16 + 1x1 dense decoder | IoU, Dice, pixel accuracy |
| Semantic segmentation | Oxford-IIIT Pet | DeepLabV3-MobileNetV3-Large | mIoU, macro Dice, pixel accuracy |
| Object detection | Oxford-IIIT Pet | Faster R-CNN MobileNetV3-FPN | AP50 and Recall50 |

The detection manifest uses a deterministic 80-image test subset, matching the 80 ground-truth objects in the manuscript sanity-check table. Remove `max_test_samples: 80` to evaluate the full official test split.

The implementation is located in:

```text
dense_main.py
dense_prediction/datasets.py
dense_prediction/models.py
dense_prediction/engine.py
dense_prediction/metrics.py
configs/dense/dense_prediction_manifest.yaml
tools/run_dense_paper.py
tools/aggregate_dense_results.py
```

DT1D is inserted after MobileNetV3 stages `4,7,13,16`. In the ViT pipeline, patch tokens are reshaped into a spatial map and DT1D is applied immediately before the `1x1` dense decoder.

Run every manuscript dense-prediction target with seeds 0, 1, and 2:

```bash
DATA_ROOT=/path/to/data DEVICE=cuda \
  bash scripts/dense/run_dense_prediction_three_seed.sh
```

Run only the proposal on all six pipelines:

```bash
python tools/run_dense_paper.py \
  --target all --methods dt --seeds 0,1,2 \
  --data-root /path/to/data --device cuda \
  --skip-if-complete
```

Run a complete execution-only smoke matrix without downloading datasets:

```bash
python tools/run_dense_paper.py \
  --target all --methods dt --seeds 0 \
  --smoke --device cpu --num-workers 0
```

Fake dense-prediction data is provided only for tests and smoke validation. It must not be reported as experimental evidence.


## Fastest-first experiment scheduling

Experiment scheduling and ablation organization are intentionally separate. Non-ablation manuscript experiments are ranked fastest-to-slowest for Kaggle reruns in `KAGGLE_EXPERIMENT_ORDER.md`. Ablations are grouped scientifically into `core`, `needed`, and `reviewer_requested` manifests and are not ordered by wall-clock speed.

The fastest-to-slowest ordering is at the **experiment-target level**, not the ablation-variant level. It is a scheduling estimate rather than a universal measured timing because wall time changes with GPU, caching, dataset download state, and implementation details.
