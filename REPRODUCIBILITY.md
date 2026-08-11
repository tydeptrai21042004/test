# Reproducibility

Official seeds are `0,1,2`. The canonical proposal is `HOSQ-Lite-C1-O4-Orth`.

Committed config manifests:

- `configs/paper/cnn_three_seed_manifest.yaml`
- `configs/dense/dense_prediction_manifest.yaml`
- `configs/ablations/core_ablation.yaml`
- `configs/ablations/needed_ablation.yaml`
- `configs/ablations/reviewer_requested_ablation.yaml`
- `configs/run_order/experiments_fastest_to_slowest.yaml`

Per-run YAMLs are generated under the selected output root and are not committed. This preserves a compact `configs/` tree while retaining exact run metadata.

For Kaggle reruns, list target order with:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --list
```
