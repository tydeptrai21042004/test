from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_whc_ablation_manifest_has_p2_final_and_key_controls():
    p = ROOT / "configs" / "ablations" / "whc_compact_ablation.yaml"
    data = yaml.safe_load(p.read_text())
    assert data["default_seeds"] == [0, 1, 2]
    preset = data["method_presets"]["whc_dt1d"]["args"]
    assert preset["tuning_method"] == "whc_dt"
    assert str(preset["whc_active_offsets"]) == "1,2,4"
    assert preset["whc_project_l1"] is True
    assert preset["whc_p"] == 2
    assert preset["whc_lambda_mode"] == "learned"
    assert preset["whc_lambda_scope"] == "block"
    assert float(preset["whc_lambda_init"]) == 0.0
    assert float(preset["whc_lambda_max"]) == 0.5
    variants = data["targets"]["whc_ablation_dtd_r18"]["variants"]
    for name in (
        "compact_l1_no_weight",
        "final_whc_p2",
        "without_l1_projection",
        "fixed_lambda_025",
        "axiswise_lambda",
        "p1_weight",
        "p3_weight",
        "p4_weight",
        "base_only_no_psi4",
        "paper_shift_sum",
    ):
        assert name in variants


def test_whc_p2_reviewer_manifest_covers_requested_ablation_axes():
    p = ROOT / "configs" / "ablations" / "whc_p2_reviewer_ablation.yaml"
    data = yaml.safe_load(p.read_text())
    assert data["default_seeds"] == [0, 1, 2]
    for target_name in ("whc_p2_reviewer_dtd_r18", "whc_p2_reviewer_flowers_b0"):
        variants = data["targets"][target_name]["variants"]
        required = {
            "earlier_plain_axial_depthwise",
            "previous_dt1d_reference",
            "direct_compact_symmetric_no_whc_shift",
            "final_whc_p2",
            "whc_p1",
            "whc_p3",
            "whc_p4",
            "without_l1_projection",
            "fixed_equal_average_lambda050",
            "axiswise_lambda",
            "unshared_coefficients_group1",
            "height_axis_only",
            "width_axis_only",
            "single_radius4",
            "fixed_residual_gate001",
            "with_pointwise_channel_mixing",
            "base_only_no_psi4",
            "previous_style_learned_softmax_routing",
            "previous_style_fixed_average_routing",
            "previous_style_single_dilation",
        }
        assert required.issubset(variants)
