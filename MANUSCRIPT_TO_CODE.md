# Manuscript-to-code map

| Manuscript element | Source |
|---|---|
| DT1D-Adapter / HOSQ-Lite-C1-O4-Orth | `models/dt1d_adapter.py::DT1DAdapter` (canonical `dt_detail_components=offset4`) |
| Earlier plain axial depthwise 1D baseline | `models/plain_axial_depthwise_adapter.py::PlainAxialDepthwiseAdapter` with `kernel_mode=unrestricted` |
| Direct symmetric axial ablation | same class with `kernel_mode=direct_symmetric` |
| Reduced symmetric axial ablation | same class with `kernel_mode=reduced_symmetric` |
| Group-shared coarse ablation | `DT1DAdapter` with `dt_detail_components=none` |
| Raw versus orthogonal detail | `dt_detail_basis=raw/orth` |
| Detail-component ablation | `dt_detail_components=none/offset4/offset8/both` |
| Axis ablation | `dt_axis=h/w/hw` |
| Group-sharing ablation | `dt_alpha_group=8/16/32` |
| Coarse-support ablation | `dt_active_offsets=1`, `1,2`, `1,2,4`, or `1,2,4,8` while the final O4 detail remains active |
| Residual-gate ablation | `dt_gate_mode=learned` versus `fixed` (`gamma=1`, i.e. no learned attenuation gate) |
| Pointwise ablation | `dt_use_pointwise=false/true` |
| Previous-style routed DT1D reviewer control | `ReviewerAxialRoutingAdapter` with shifted/group-shared kernels, dilations `1,2,4`, and learned softmax routing |
| Reviewer ablation manifest | `configs/ablations/reviewer_requested_ablation.yaml` |
| Paper ablation design/interpretation | `ABLATION_DESIGN.md` |
| Full paper matrix | `configs/paper/cnn_three_seed_manifest.yaml` |
| Three-seed runner | `tools/run_cnn_paper.py` |
| Aggregation | `tools/aggregate_cnn_paper.py` |
| Efficiency benchmark | `tools/benchmark_reviewer_efficiency.py` |
| Mathematical validation | `tools/validate_dt1d.py` |
| Architecture figure | `tools/plot_figure_03_architecture.py` |
| Accuracy–parameter figure | `tools/plot_figure_04_tradeoff.py` |

DT1D has one proposal implementation only. There is no legacy DT1D/HCC implementation in this release.

## Dense prediction and detection

| Manuscript element | Source |
|---|---|
| PennFudan binary masks | `dense_prediction/datasets.py::PennFudanBinaryDataset` |
| DRIVE vessel masks | `dense_prediction/datasets.py::DriveBinaryDataset` |
| Oxford-IIIT Pet trimap segmentation | `dense_prediction/datasets.py::OxfordPetSegmentationDataset` |
| Oxford-IIIT Pet bounding-box conversion | `dense_prediction/datasets.py::OxfordPetDetectionDataset` |
| DeepLabV3-MobileNetV3-Large | `dense_prediction/models.py::build_dense_model` with `pipeline=deeplab_mobilenet_v3` |
| ViT-B/16 dense decoder | `dense_prediction/models.py::ViTDenseDecoder` |
| Faster R-CNN MobileNetV3-FPN | `dense_prediction/models.py::build_dense_model` with `pipeline=fasterrcnn_mobilenet_v3_fpn` |
| IoU, Dice, pixel accuracy | `dense_prediction/metrics.py::SegmentationMeter` |
| AP50 and Recall50 | `dense_prediction/metrics.py::DetectionAP50Meter` |
| Dense training/test-at-best-validation | `dense_main.py` and `dense_prediction/engine.py` |
| Dense manuscript matrix | `configs/dense/dense_prediction_manifest.yaml` |
| Three-seed dense runner | `tools/run_dense_paper.py` |
| Dense mean ± standard deviation export | `tools/aggregate_dense_results.py` |
