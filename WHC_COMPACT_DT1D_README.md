# WHC-Compact-DT1D

This repository keeps the original `dt` and `compact_dt` methods and adds the final experimental proposal:

```bash
--tuning_method whc_dt
```

## Final proposal

For each enabled axis `u in {h,w}`, the compact DT1D kernel uses support `{1,2,4}` and the normalized radius-4 channel correction.  A normalized weighted Hartley-cosine shift pair is fused into the kernel:

\[
k^W_{u,c}=(1-\lambda_\ell)k_{u,c}+\frac{\lambda_\ell}{2}\left(S_{-p}k_{u,c}+S_{+p}k_{u,c}\right),
\]

with final defaults

- `p=2`,
- one learned `lambda` scalar per adapter block,
- `lambda = 0.5 tanh(theta)`, `theta(0)=0`,
- H+W filtering,
- support `{1,2,4}`,
- normalized radius-4 correction,
- learned residual gate initialized to `0.01`,
- joint H/W L1 projection **after** weighted fusion,
- no pointwise mixing,
- inference kernel caching supported.

The spectral multiplier of the normalized weight is

\[
(1-\lambda_\ell)+\lambda_\ell\cos(p\omega).
\]

At initialization `lambda=0`, so WHC-Compact-DT1D has exactly the same mapping as Compact-L1 DT1D.  The learned weighted direction has a nonzero gradient at the first update.

## ResNet-18 structural check

The committed validator reports:

- canonical DT1D adapter params: `1,448`,
- WHC-Compact-DT1D adapter params: `1,216`,
- adapter parameter reduction: `16.02%`,
- canonical axial functional MACs at 224x224: `25,589,760`,
- WHC axial functional MACs: `16,558,080`,
- adapter MAC reduction: `35.29%`,
- canonical kernel: K17,
- final WHC kernel: K13.

Run:

```bash
python tools/validate_whc_compact.py \
  --output reproducibility/whc_compact_validation.json
```

## Main one-seed test

The quickest decision experiment is:

```bash
bash RUN_WHC_CORE_SEED0.sh
```

By default this runs DTD / ResNet-18 / 10 epochs / batch 64 / seed 0 at LR `5e-3` for the first five ordered variants:

1. `canonical_dt1d_reference`
2. `previous_compact_no_projection`
3. `compact_l1_no_weight`
4. `final_whc_p2`
5. `without_l1_projection`

This isolates whether the accuracy recovery comes from restoring L1 projection and whether the WHC term adds value beyond Compact-L1.

## Full ablation

```bash
bash RUN_WHC_ABLATION_SEED0.sh
```

The manifest is:

```text
configs/ablations/whc_compact_ablation.yaml
```

It contains these variants:

| Variant | Purpose |
|---|---|
| `canonical_dt1d_reference` | Original K17 DT1D reference |
| `previous_compact_no_projection` | Reproduce K9 Compact-NoProj |
| `compact_l1_no_weight` | Radius-8 removal only + restored L1 |
| `final_whc_p2` | Final proposal |
| `without_l1_projection` | Test the final L1 constraint |
| `fixed_lambda_025` | Learned vs fixed WHC strength |
| `axiswise_lambda` | One block scalar vs one scalar per axis |
| `p2_weight` | Shift/frequency sensitivity, p=2 |
| `p4_weight` | Shift/frequency sensitivity, p=4 |
| `base_only_no_psi4` | Test radius-4 channel correction |
| `paper_shift_sum` | Normalized shift average vs unscaled paper shift sum |

For the full three-seed DTD + Flowers102 experiment:

```bash
bash RUN_WHC_ABLATION_3SEED.sh
```

## Important flags

```text
--whc_p 2
--whc_lambda_mode learned|fixed|off
--whc_lambda_scope block|axis
--whc_lambda_init 0.0
--whc_lambda_max 0.5
--whc_shift_normalization mean|paper
--whc_active_offsets 1,2,4
--whc_detail_components offset4|none
--whc_project_l1 True|False
```

The final method is the default `whc_dt` configuration.  Ablation flags do not change the canonical `dt` implementation.
