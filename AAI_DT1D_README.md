# AAI-DT1D side-by-side implementation

This package keeps the canonical proposal unchanged:

```bash
--tuning_method dt
```

and adds the new variant:

```bash
--tuning_method aai_dt
```

## What changes in AAI-DT1D

The structured kernel is unchanged:

\[
k_{u,c}=b_{u,g(c)}+\eta_{u,g(c)}a_c\psi_4.
\]

The AAI variant changes only:

1. **axis placement:** adapters use `H,W,H,W,...` through attachment depth;
2. **initialization:** `beta=0`, `eta=0`, learned `gamma=1.0`, hence the initial adapter output is exactly `x`;
3. **inference execution:** fused one-axis kernels are cached by default during evaluation.

All canonical DT1D options such as group size, radii, radius-4 correction, L1 projection, padding, and pointwise ablations remain available through the existing `--dt_*` flags.

## Old proposal

```bash
python main.py \
  --dataset flowers102 --backbone resnet18 \
  --tuning_method dt --dt_axis hw --dt_gate_init 0.01 \
  --dt_alpha_group 16 --dt_active_offsets 1,2,4,8 \
  --dt_detail_basis orth --dt_detail_components offset4 \
  --dt_project_l1 true --dt_use_pointwise false \
  --epochs 10 --batch_size 64 --lr 0.005 --seed 0
```

## New AAI-DT1D

```bash
python main.py \
  --dataset flowers102 --backbone resnet18 \
  --tuning_method aai_dt --aai_start_axis h --aai_gate_init 1.0 \
  --dt_alpha_group 16 --dt_active_offsets 1,2,4,8 \
  --dt_detail_basis orth --dt_detail_components offset4 \
  --dt_project_l1 true --dt_use_pointwise false \
  --epochs 10 --batch_size 64 --lr 0.005 --seed 0
```

For a controlled architecture comparison, keep the same `--lr` for both methods. After that, tune LR independently only using validation data.

## Three-seed comparison

```bash
DATA_PATH=/path/to/data LR=0.005 bash RUN_DT1D_VS_AAI_DT1D.sh
```

The script defaults to seeds `0 1 2`.
