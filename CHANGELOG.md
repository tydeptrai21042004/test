# Changelog

## 1.6.0
- Replaced hundreds of committed per-run YAMLs with compact manifest-only configuration; `configs/` now contains 10 files.
- Runtime run YAMLs are generated under each output directory, so running plans does not grow `configs/`.
- Added target-level non-ablation Kaggle experiment order from fastest to slowest (`RUN_EXPERIMENTS_FASTEST_FIRST.sh`).
- Separated 25 named ablation rows into 6 core, 9 needed/sensitivity, and 10 reviewer-requested controls, including an explicit final-method reference.
- Preserved canonical `HOSQ-Lite-C1-O4-Orth` defaults (offset-4 orthogonal detail, joint L1 projection, no pointwise mixing).
- Fixed hook execution for plain/direct/reduced axial and reviewer-routing controls; added end-to-end gradient/perturbation regression tests.
- Fixed partial channel-group contrast construction so common remainder groups retain a valid zero-mean O4 detail direction.
- Re-centered core and sensitivity ablations on the final O4-Orth architecture and added a previous-style routed DT1D control for direct reviewer comparison.
- Added `.zenodo.json` release metadata and matched uncached efficiency profiling for final-versus-previous-style comparisons.


## 1.5.0 — 2026-08-07

- Restored and committed the complete configuration tree.
- Added 525 classification/paper configs, 108 dense-prediction configs, and 144 reviewer-ablation configs.
- All canonical DT1D configs now use the selected O4-Orth realization: orthogonal offset-4 detail, group size 16, two-axis filtering, active offsets `1,2,4,8`, joint L1 projection, learned gate, and no pointwise mixing.
- Added measured fastest-to-slowest ordering for the 24 reviewer variants using the completed three-seed DTD/ResNet-18 timing results.
- Added explicit `variant_order` support to the CNN runner so execution order is reproducible.
- Reordered paper and dense method lists with an estimated fast-to-slow scheduling hint while clearly separating this estimate from measured reviewer timing.
- Added configuration inventory, per-run three-seed reviewer queues, and regression tests for config completeness and execution ordering.


## 1.4.0 — 2026-08-07

- Changed the canonical DT1D proposal to the three-seed-selected orthogonal offset-4 detail configuration.
- The default DT1D configuration now uses `dt_detail_components=offset4`, group size 16, two-axis filtering, active offsets `1,2,4,8`, joint L1 projection, a learned residual gate, and no pointwise mixing.
- Renamed the explicit proposal label to `HOSQ-Lite-C1-O4-Orth` while retaining `DT1D-Adapter` as the public method/class name.
- Kept offset-8, two-detail, raw-detail, no-projection, and pointwise variants as ablations.
- Added source-only validation behavior for the public GitHub package when the optional `configs/` tree is intentionally omitted.

## 1.3.0 — 2026-08-06

- Added 108 committed direct-run dense configurations with official seeds 0, 1, and 2.
- Added `run_dense_from_config.py`, execution plans, dry-run validation, and strict method/target selection.
- Added reviewer-only routing controls for fixed versus learned routing, one versus multiple dilations, direct versus shifted symmetry, and shared versus unshared coefficients.
- Added a single complete reviewer run script and reviewer runbook.
- Added parser-level validation for all 525 classification and 108 dense configurations.
- Added tiny execution-only detection model for fast deterministic smoke tests while retaining Faster R-CNN MobileNetV3-FPN for real experiments.
- Expanded regression tests and release validation.

## 1.2.0 — 2026-08-06

- Added PennFudan and DRIVE binary-segmentation loaders with paired transforms.
- Added Oxford-IIIT Pet three-class semantic-segmentation and reproducible one-class detection targets.
- Added DeepLabV3-MobileNetV3-Large, ViT-B/16 dense-decoder, and Faster R-CNN MobileNetV3-FPN pipelines.
- Added DT1D, Full, Linear/Head-only, BitFit, Conv-Adapter, Residual Adapter, SSF, BAM, and LoRA-Conv dense-prediction policies where used by the manuscript.
- Added IoU, Dice, pixel accuracy, AP50, Recall50, best-validation checkpointing, latency, memory, storage, and training-time exports.
- Added a six-target three-seed dense manifest, runner, aggregator, dataset tests, model tests, and three end-to-end FakeData pipeline tests.

## 1.1.0 — 2026-08-06

- Re-audited the cleaned release and removed stale version labels and an accidental `turtle` import.
- Added an explicit L1-projection ablation and removed duplicate training variants.
- Added cache invalidation after checkpoint loading.
- Added manifest-wide forward/backward smoke validation and end-to-end FakeData training tests.
- Strengthened release verification, metadata consistency checks, and archive cleanliness.
- Added a quick matched CPU efficiency smoke test to the release validator.

## 1.0.0 — 2026-08-06

- Made HOSQ-Lite-C1-O4-Orth the only canonical `DT1DAdapter` implementation.
- Removed legacy DT1D/HCC, SCDQ, MLQ, closed-form-development, and stale compatibility files.
- Added a separately named plain axial depthwise 1D reviewer baseline.
- Added direct-symmetric and reduced-symmetric staged ablations.
- Added group, axis, detail, support, gate, pointwise, and inference-cache ablations.
- Added two-dataset/two-backbone reviewer manifests with seeds 0, 1, and 2.
- Repaired the full paper manifest and generated configuration path.
- Added a matched efficiency/storage profiler and clean validation utility.
- Updated Figure 3 to the fused operator and Figure 4 to a direct logarithmic parameter axis.
- Updated README and metadata for the manuscript submitted to *The Visual Computer*.