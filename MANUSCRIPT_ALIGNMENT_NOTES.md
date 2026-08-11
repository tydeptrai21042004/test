# Manuscript alignment notes

1. **Method naming:** every reference to the revised proposal should use `DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)`. HOSQ-Lite-C1-O4-Orth is not presented as a second proposal.
2. **Architecture description:** remove descriptions of runtime multi-dilation branches and global axis–scale softmax routing. The final implementation fuses the observable coefficients into one 17-tap kernel per enabled axis.
3. **Earlier-version comparison:** use `PlainAxialDepthwiseAdapter(kernel_mode=unrestricted)` for the direct plain axial depthwise 1D comparison.
4. **Ablation logic:** report the staged chain plain axial → direct symmetric → reduced symmetric → reduced symmetric with L1 projection → group-shared coarse → raw detail → orthogonal offset-4 detail. Keep offset-8-only and two-detail variants as ablations rather than the canonical proposal.
5. **Runtime claims:** distinguish trainable-parameter/storage efficiency from measured runtime efficiency. Use the matched benchmark output rather than parameter count as a latency proxy.
6. **Figures:** regenerate Figure 3 from the fused operator diagram and Figure 4 with a direct log-scale trainable-parameter axis.
7. **Tables:** consolidate results through the aggregation utilities and report mean ± standard deviation for seeds 0, 1, and 2.
8. **Dense prediction:** this cleaned package is CNN classification only. Dense-prediction claims must be described as exploratory unless a separate standard training package is supplied.

## Dense-prediction scope

The repository now supports every dense pipeline named in the manuscript: PennFudan and DRIVE binary segmentation with DeepLabV3-MobileNetV3-Large and ViT-B/16, Oxford-IIIT Pet semantic segmentation, and Oxford-IIIT Pet Faster R-CNN detection. The one-epoch detection target remains a feasibility/sanity-check configuration and should not be described as a definitive detection benchmark. Real claims must be based on real-dataset runs, not the included synthetic smoke tests.
