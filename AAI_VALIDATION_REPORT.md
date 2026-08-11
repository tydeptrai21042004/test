# AAI-DT1D implementation validation

## Scope

The canonical DT1D core file `models/dt1d_adapter.py` is preserved byte-for-byte. The new proposal is added separately as `models/aai_dt1d_adapter.py` and selected with `--tuning_method aai_dt`.

## Structural checks on ResNet-18

| Check | Old DT1D | AAI-DT1D |
|---|---:|---:|
| Adapter insertion sites | 8 | 8 |
| Axis schedule | HW at every site | H,W,H,W,H,W,H,W |
| Adapter-only parameters | 1,448 | 728 |
| Axial convolution calls / forward | 16 | 8 |
| Initial full-network deviation from same backbone | non-zero by design | exactly 0.0 |

AAI-DT1D therefore reduces adapter-only parameters by 49.7% and axial convolution calls by 50% while retaining the same group-shared symmetric DT1D kernel family, radius-4 correction, L1 projection, and learned gate.

## Local CPU latency sanity check

Environment-specific sanity benchmark, ResNet-18, batch 2, 224x224, fused kernel caching enabled for both methods:

- old DT1D: median 27.4016 ms/image
- AAI-DT1D: median 21.3469 ms/image
- observed reduction: 22.1%

This is only a local CPU implementation check and must not be reported as the manuscript GPU result. Re-profile on the same Tesla T4 protocol used by the paper.

## Automated tests

- Repository suite excluding the end-to-end fake-data file: `100 passed, 1 skipped, 11 subtests passed`.
- End-to-end fake-data training/validation/test for old DT1D, AAI-DT1D, and plain axial: `3 passed`.
- Focused AAI tests verify exact identity, non-zero spatial gradients, one-axis parameter reduction, inference cache equivalence, deterministic alternating placement, and exact ResNet-18 adapter counts.

Combined executed test coverage: 103 passing tests, 1 skipped test, plus 11 passing subtests.

## Accuracy validation still required

No synthetic/local result should replace the paper dataset results. For the actual claim, run old DT1D and AAI-DT1D with the same dataset/backbone/split/seed/checkpoint-selection protocol. The included `RUN_DT1D_VS_AAI_DT1D.sh` runs seeds 0/1/2 side by side and defaults to the same LR for both methods to isolate the architecture/initialization change.
