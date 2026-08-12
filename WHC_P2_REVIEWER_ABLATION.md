# WHC-Compact-DT1D p=2: reviewer-driven ablation plan

The final proposal uses `whc_p=2` because the seed-0 DTD/ResNet-18 screening run
obtained the highest tested accuracy among the WHC p values available at that time.
This is a model-selection hypothesis until the three-seed/two-dataset proof set is
completed; the manuscript should report the final mean ± standard deviation rather
than the seed-0 value alone.

## Final proposal

- H+W axial filtering.
- Group-shared coefficients, group size 16.
- Shared support `{1,2,4}` plus normalized radius-4 channel correction.
- Learned blockwise WHC interpolation with `p=2`.
- `lambda = 0.5*tanh(theta)`, initialized at zero.
- Joint H/W L1 projection after WHC fusion.
- Learned residual gate initialized at 0.01.
- No pointwise channel mixing.
- Fused K13 axial kernels and inference-time kernel caching.

## Main proof set (3 seeds, 2 datasets/backbones)

`configs/ablations/whc_p2_core_proof.yaml` contains the compact main-paper table:

1. previous DT1D reference;
2. direct compact symmetric kernel without WHC shift;
3. final WHC p=2;
4. p=1;
5. p=3;
6. p=4;
7. without joint L1 projection;
8. fixed equal-average weighting (`lambda=0.5`);
9. unshared coefficients (`group=1`);
10. H-only;
11. W-only;
12. single radius 4 versus multi-radius `{1,2,4}`;
13. fixed residual gate versus learned gate;
14. with pointwise channel mixing.

Targets are DTD/ResNet-18 and Flowers102/EfficientNet-B0, 10 epochs, batch 64,
seeds 0/1/2, with final test accuracy taken from the checkpoint having the highest
validation accuracy.

## Extended reviewer set

`configs/ablations/whc_p2_reviewer_ablation.yaml` additionally includes:

- earlier plain axial depthwise version;
- direct symmetric axial control;
- base-only/no-psi4;
- normalized mean shift versus the unnormalized paper shift-sum;
- learned blockwise versus axiswise WHC weight;
- fixed `lambda=0.25`;
- previous-style learned-softmax routing;
- previous-style fixed-average routing;
- previous-style single-dilation routing.

This directly addresses the requests for side-by-side comparison with the previous
version, direct versus shifted filtering, shared versus unshared coefficients, one
versus two axes, fixed versus learned routing/weighting, one versus multiple spatial
scales, learned versus fixed gating, and pointwise mixing.

## Efficiency protocol

Run `RUN_WHC_P2_EFFICIENCY_REVIEWER.sh`. It benchmarks old DT1D, Compact-L1,
WHC p=2, the previous routed version, and the earlier plain axial implementation at
batch sizes 1, 16, and 64 with 100 warm-up iterations and 500 timed iterations.
Report median latency, p95 latency, throughput, trainable parameters, adapter storage,
FLOPs when available, and peak inference memory. Keep parameter/storage efficiency
separate from runtime efficiency in the manuscript.
