# Dataset and split instructions — CNN package

Set one writable dataset root for every script:

```bash
export DATA_DIR=/absolute/path/to/data
```

The torchvision datasets download automatically when their licenses and upstream URLs permit it. Every run stores the exact split information in `split_manifest_used.json` or records the official split name in its resolved configuration and log.

## Official train/validation/test partitions

- **DTD**: official `train`, `val`, and `test` partitions.
- **Flowers102**: official `train`, `val`, and `test` partitions.

No generated index split is used for these datasets.

## Official test partition with seed-specific validation split

- **SVHN**: the official training partition is divided into train/validation; the official test partition remains untouched.
- **Food-101**: the official training partition is divided into train/validation; the official test partition remains untouched.
- **Oxford-IIIT Pet**: `trainval` is divided into train/validation; the official `test` partition remains untouched.
- **FGVC-Aircraft**: `trainval` is divided into train/validation; the official `test` partition remains untouched.

For these datasets, `--seed` controls the deterministic `torch.randperm` partition of the training data. The exact generated indices are written to each run directory.

## Datasets without an official torchvision test partition

### Caltech101

The package commits a disjoint **80% train / 10% validation / 10% test** partition for each seed:

```text
splits/caltech101/seed0_holdout20.json
splits/caltech101/seed1_holdout20.json
splits/caltech101/seed2_holdout20.json
```

For each seed the split contains 6,942 training images, 868 validation images, and 867 test images. The loader rejects the split if the loaded dataset length is not 8,677 or if indices are missing, duplicated, overlapping, or out of range.

### EuroSAT

EuroSAT is partitioned at runtime into disjoint 80% train / 10% validation / 10% test subsets for each seed. The generated manifest is stored with the run output. This prevents validation and test evaluation from reusing the same images.

## Run examples

```bash
DATA_DIR=/absolute/path/to/data bash scripts/tables/table_14_15_three_seed.sh
DATA_DIR=/absolute/path/to/data bash scripts/tables/table_18_19_three_seed.sh
```

To generate an index manifest manually:

```bash
python tools/generate_split.py \
  --dataset caltech101 \
  --length 8677 \
  --seed 0 \
  --val-ratio 0.1 \
  --test-ratio 0.1 \
  --output /tmp/caltech101_seed0.json
```

# Dense-prediction datasets

## PennFudan binary segmentation

Expected directory layout:

```text
DATA_ROOT/PennFudanPed/
├── PNGImages/
└── PedMasks/
```

The loader converts every non-zero instance ID in `PedMasks` to one foreground class. A deterministic seed-specific 60/20/20 train/validation/test partition is created because PennFudan does not provide the three-way protocol required by the runner.

## DRIVE binary retinal-vessel segmentation

Supported official layouts include:

```text
DATA_ROOT/DRIVE/
├── training/
│   ├── images/
│   └── 1st_manual/
└── test/
    ├── images/
    └── 1st_manual/
```

The official test partition remains untouched. The official training images are divided deterministically into train and validation subsets for each seed.

## Oxford-IIIT Pet semantic segmentation

`torchvision.datasets.OxfordIIITPet` is used with `target_types="segmentation"`. The trimap labels are mapped from `1,2,3` to class indices `0,1,2`. The official `trainval` split is divided into train/validation and the official `test` split remains untouched.

Use `--download true` or `tools/run_dense_paper.py --download` when the environment is permitted to download the dataset.

## Oxford-IIIT Pet detection

The detection loader uses the same official Oxford-IIIT Pet trimaps. It deterministically derives one pet bounding box from pet and border pixels (`trimap != 2`) and assigns class label `1`; class `0` is reserved for Faster R-CNN background. This produces a reproducible one-class detection protocol without an external annotation conversion file. The manuscript manifest sets `max_test_samples: 80`, producing 80 ground-truth boxes for the reported sanity-check protocol; set it to `0` for the full official test split.

## Dense dataset smoke tests

The synthetic datasets `fake_binary`, `fake_semantic`, and `fake_detection` validate execution only. They do not represent the real benchmark data and must not be cited as results.
