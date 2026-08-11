# Validation summary — v1.6.0

## Canonical proposal

- Proposal: `DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)`
- Detail basis: orthogonal
- Active detail: offset-4 only
- Axes: height + width
- Group size: 16
- Active offsets: `1,2,4,8`
- Joint L1 projection: enabled
- Pointwise mixing: disabled

## Compact configuration tree

- Files committed under `configs/`: **11**
- YAML manifests under `configs/`: **7**
- Committed `generated/` config directories: **0**
- Requested limit: fewer than **99** files
- Per-run YAMLs are materialized under each output directory at runtime.

Runtime materialization validated without committing those files:

- Non-ablation classification: **381** run configs / **127** three-seed groups
- Dense prediction/detection: **108** run configs / **36** three-seed groups
- Reviewer/category ablations: **150** logical run configs across the three separated categories
- Fast paper ablation: **144** unique real trainings (24 unique variants × 2 settings × 3 seeds); the final reviewer reference reuses the canonical final measurements

## Ablation separation

- **Core:** 6 unique variants
- **Needed/sensitivity:** 9 unique variants
- **Reviewer requested:** 10 unique variants (including an explicit canonical final reference)
- Union: **25 uniquely named variants**, no name overlap
- Each category covers DTD/ResNet-18 and Flowers102/ResNet-50 with seeds `0,1,2`.

Structural preflight results:

- Core: **12** model configurations, **0** failures
- Needed: **18** model configurations, **0** failures
- Reviewer requested: **20** model configurations, **0** failures
- Forward and backward checks cover all **50** configurations, including adapter-specific gradient connectivity checks.

## Experiment rerun order

`configs/run_order/experiments_fastest_to_slowest.yaml` contains **21 non-ablation experiment targets** in target-level Kaggle scheduling order.

- First: `binary_vit_drive`
- Last: `table_10` (Food101 / ResNet-18 / batch size 32)
- The order is an explicit workload-based scheduling estimate, not a measured wall-clock claim.
- Ablations are not included in this fastest-to-slowest experiment ordering.

A full `--plan-only` traversal of all 21 targets produced **489** runtime experiment YAMLs with no failures while the committed `configs/` tree remained compact.

## Fast paper matrix validation

`configs/ablations/fast_paper_ablation.yaml` was validated as:

- **24** unique configurations (the canonical final row is not retrained as a duplicate reviewer reference)
- **2** full settings: DTD/ResNet-18 and Flowers102/EfficientNet-B0
- **3** independent seeds: `0,1,2`
- **144** real training runs in the execution plan
- Structural forward/backward preflight: **48/48** model configurations passed
- Fixed non-learned gate uses `gamma=0.01` and completed a full smoke train/validation/test cycle without non-finite loss
- Two-GPU launcher runs the two dataset/backbone settings concurrently when Kaggle exposes two GPUs

## Test suite

```text
96 passed
1 skipped
11 subtests passed
```

`tools/validate_all_configs.py`, `tools/verify_reproducibility_package.py`, DT1D mathematical validation, and Bash syntax checks all passed.
