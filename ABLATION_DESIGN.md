# Ablation design for the final DT1D-Adapter

## Canonical final proposal

`DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)` uses two axes (`h,w`), group size 16,
coarse offsets `{0, ±1, ±2, ±4, ±8}`, orthogonal/normalized offset-4 detail only,
joint L1 projection, a learned residual gate, no pointwise mixing, no runtime
multi-dilation branches, and no axis-scale softmax router.

The paper should frame selection as an **accuracy–trainable-parameter–latency Pareto
trade-off**, with storage/memory/training time reported as secondary efficiency metrics.
The final configuration is not claimed to maximize accuracy alone.

## Table A — core mechanism ablation

Use `configs/ablations/core_ablation.yaml`. The six rows isolate the final kernel
mechanism: coarse-only, raw O4 detail, final O4-Orth, O8-Orth, O4+O8-Orth, and
removal of joint L1 projection. This table justifies the selected detail component,
basis/conditioning choice, and stability constraint.

## Table B — hyperparameter and efficiency sensitivity

Use `configs/ablations/needed_ablation.yaml`. The nine rows vary one final-design
choice at a time: height/width axis, group size 8/32 around the final 16, removal of
the residual gate (`gamma=1`), addition of pointwise mixing, and reduced **coarse**
support sets. O4 detail remains active in the coarse-support rows.

## Table C — reviewer-requested architectural controls

Use `configs/ablations/reviewer_requested_ablation.yaml`. It includes an explicit
canonical final reference and controls for: plain axial depthwise filtering, direct
symmetry, reduced dyadic symmetry, L1 projection, direct-vs-shifted filtering,
shared-vs-unshared coefficients, fixed-vs-learned routing, and single-vs-multiple
dilation branches. `previous_style_routed_dt1d` reconstructs the previous manuscript
style (shifted + group-shared + learned softmax routing + dilations 1,2,4) for the
side-by-side revision comparison.

All three manifests use DTD/ResNet-18 and Flowers102/ResNet-50 with seeds 0,1,2,
and enable parameter, latency/FPS, training-time, and memory profiling. Report test
accuracy only from the checkpoint selected by validation performance.

## Required interpretation

Do not claim that every retained component improves raw accuracy on every dataset.
Select the final method from the Pareto evidence: competitive accuracy under a much
smaller task-specific parameter budget and a simpler two-convolution fused runtime
than the previous multi-branch routed design.
