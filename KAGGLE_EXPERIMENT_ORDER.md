# Kaggle experiment rerun order: fastest → slowest

This list is for **non-ablation experiments**. Ablations are kept in separate core / needed / reviewer-requested manifests. The ordering is a scheduling estimate based on workload size and model/task cost, not a claim of measured wall-clock time.

| Rank | Target | Family | Dataset | Backbone / pipeline | Epochs | Runs |
|---:|---|---|---|---|---:|---:|
| 1 | `binary_vit_drive` | dense | drive | vit_b16_dense | 100 | 12 |
| 2 | `table_05` | classification | flowers102 | resnet18 | 10 | 27 |
| 3 | `binary_deeplab_drive` | dense | drive | deeplab_mobilenet_v3 | 100 | 27 |
| 4 | `table_09` | classification | oxford_iiit_pet | resnet50 | 10 | 27 |
| 5 | `table_12` | classification | oxford_iiit_pet | efficientnet_b0 | 10 | 27 |
| 6 | `figure_04` | classification | fgvc_aircraft | resnet18 | 10 | 30 |
| 7 | `table_14_15` | classification | caltech101 | resnet18 | 10 | 30 |
| 8 | `figure_01` | classification | caltech101 | resnet18 | 100 | 3 |
| 9 | `semantic_pet_deeplab` | dense | oxford_pet_segmentation | deeplab_mobilenet_v3 | 5 | 15 |
| 10 | `binary_vit_pennfudan` | dense | pennfudan | vit_b16_dense | 100 | 12 |
| 11 | `table_06` | classification | flowers102 | resnet18 | 100 | 27 |
| 12 | `binary_deeplab_pennfudan` | dense | pennfudan | deeplab_mobilenet_v3 | 100 | 27 |
| 13 | `table_03` | classification | dtd | resnet50 | 100 | 30 |
| 14 | `table_04` | classification | flowers102 | resnet50 | 100 | 30 |
| 15 | `table_18_19` | classification | eurosat | mobilenet_v3_small | 25 | 15 |
| 16 | `table_07` | classification | flowers102 | resnet18 | 100 | 27 |
| 17 | `detection_pet_fasterrcnn` | dense | oxford_pet_detection | fasterrcnn_mobilenet_v3_fpn | 1 | 15 |
| 18 | `table_13` | classification | oxford_iiit_pet | efficientnet_b0 | 100 | 27 |
| 19 | `table_08` | classification | svhn | resnet50 | 10 | 27 |
| 20 | `table_11` | classification | food101 | efficientnet_b0 | 10 | 27 |
| 21 | `table_10` | classification | food101 | resnet18 | 10 | 27 |

## Kaggle usage

Show the list:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --list
```

Run the fastest target first:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --rank 1 --skip-if-complete
```

Then continue one rank per Kaggle session (`--rank 2`, `--rank 3`, ...). The slowest target is rank 21.

To generate plans without training:

```bash
./RUN_EXPERIMENTS_FASTEST_FIRST.sh --start-rank 1 --end-rank 21 --plan-only
```
