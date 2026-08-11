# Fast paper ablation (reviewer-safe)

The permanent manifest is `configs/ablations/fast_paper_ablation.yaml`.
It contains 24 unique configurations on two full dataset/backbone settings and three seeds:

- DTD + ResNet-18
- Flowers102 + EfficientNet-B0
- seeds 0,1,2

This is 144 real trainings. The paper/reviewer row `final_o4_orth_reference` is an alias of the already-trained `final_o4_orth` row, so no duplicate training is performed.

Run on Kaggle with Internet and GPU enabled:

```bash
bash RUN_FAST_PAPER_ABLATIONS.sh
```

If Kaggle provides two GPUs, the two settings are run concurrently on separate GPUs. If only one GPU is available, they run sequentially. Completed runs are skipped on rerun.

The fixed-gate ablation now means a non-learnable residual scale held at gamma=0.01; it no longer silently changes gamma to 1. This isolates learned-vs-fixed gating without the numerical divergence observed for gamma=1.
