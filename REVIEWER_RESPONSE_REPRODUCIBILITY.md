# Reviewer-response execution support

The release directly supports the reviewer requests for:

- side-by-side comparison with the earlier plain axial depthwise 1D architecture;
- staged symmetry, support reduction, group sharing, and orthogonal-detail ablations;
- single-axis and two-axis comparisons;
- residual-gate and pointwise-block comparisons;
- two datasets and two CNN backbones;
- three independent seeds and test-at-best-validation reporting;
- trainable parameters, storage, FLOPs, latency, throughput, memory, and training-time logging;
- consolidated result aggregation and revised figure generation.

Run `bash RUN_DT1D_REVIEWER_ABLATION.sh` and `python tools/benchmark_reviewer_efficiency.py` to generate the reviewer-facing evidence.
