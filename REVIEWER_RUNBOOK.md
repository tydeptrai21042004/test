# Reviewer / rerun runbook

## Canonical proposal

The default proposal is `DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)`: orthogonal offset-4 detail only, `hw` axes, group size 16, active offsets `1,2,4,8`, joint L1 projection, learned residual gate, no pointwise mixer.

## Compact config policy

The committed `configs/` tree stays below 99 files. Runners materialize seed-specific YAML files under `OUTPUT_ROOT/_generated_configs/`.

## Main experiment reruns (not ablations)

Use the global Kaggle order:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --list
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --rank 1 --skip-if-complete
```

See `KAGGLE_EXPERIMENT_ORDER.md` for all 21 targets from fastest to slowest.

## Ablations

Ablations are separated by scientific purpose, not runtime:

```bash
./RUN_ABLATION_CORE.sh --skip-if-complete
./RUN_ABLATION_NEEDED.sh --skip-if-complete
./RUN_ABLATION_REVIEWER.sh --skip-if-complete
```

- **Core (6):** coarse-only, raw detail, O4 final, O8, O4+O8, without joint L1 projection.
- **Needed (9):** axis, group size, gate, pointwise, and support-offset sensitivity.
- **Reviewer requested (9):** plain/direct/reduced axial controls and routing/shift/share controls.

All three categories cover DTD/ResNet-18 and Flowers102/ResNet-50 with seeds `0,1,2`.

## Validation

```bash
python tools/validate_all_configs.py
bash scripts/validate_release.sh
```
