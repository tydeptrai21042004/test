# Compact configuration package

This release intentionally keeps the committed `configs/` tree below 99 files. Individual seed/run YAML files are **not committed**; the runners materialize them under each output directory in `_generated_configs/`.

## Committed manifests

- `paper/cnn_three_seed_manifest.yaml` — non-ablation classification experiments only.
- `dense/dense_prediction_manifest.yaml` — dense prediction/detection experiments.
- `ablations/core_ablation.yaml` — 6 core design ablations.
- `ablations/needed_ablation.yaml` — 9 necessary sensitivity/efficiency ablations.
- `ablations/reviewer_requested_ablation.yaml` — 9 reviewer-requested architectural controls.
- `run_order/experiments_fastest_to_slowest.{yaml,csv,json}` — target-level Kaggle rerun order for the **experiments**, not the ablations.

## Canonical proposal

`DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)` uses orthogonal offset-4 detail only, two-axis filtering, group size 16, active offsets `{1,2,4,8}`, joint L1 projection, learned residual gate, and no pointwise mixer.

## Experiment rerun order

List the global fastest-to-slowest target schedule:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --list
```

Run one Kaggle-sized target by rank:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --rank 1 --skip-if-complete
```

Run a range:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --start-rank 1 --end-rank 5 --skip-if-complete
```

The ordering uses a documented relative-cost heuristic. It is intended for scheduling and is not presented as measured wall-clock timing.

## Ablations are deliberately separate

```bash
./RUN_ABLATION_CORE.sh --skip-if-complete
./RUN_ABLATION_NEEDED.sh --skip-if-complete
./RUN_ABLATION_REVIEWER.sh --skip-if-complete
```

Run all three categories:

```bash
./RUN_ALL_ABLATIONS.sh --skip-if-complete
```

The ablation manifests use logical scientific order, not the fastest-to-slowest experiment scheduler.
