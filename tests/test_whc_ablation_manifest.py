from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_whc_ablation_manifest_has_final_and_key_controls():
    p = ROOT / "configs" / "ablations" / "whc_compact_ablation.yaml"
    data = yaml.safe_load(p.read_text())
    assert data["default_seeds"] == [0, 1, 2]
    preset = data["method_presets"]["whc_dt1d"]["args"]
    assert preset["tuning_method"] == "whc_dt"
    assert str(preset["whc_active_offsets"]) == "1,2,4"
    assert preset["whc_project_l1"] is True
    assert preset["whc_p"] == 1
    assert preset["whc_lambda_mode"] == "learned"
    assert preset["whc_lambda_scope"] == "block"
    assert float(preset["whc_lambda_init"]) == 0.0
    assert float(preset["whc_lambda_max"]) == 0.5
    variants = data["targets"]["whc_ablation_dtd_r18"]["variants"]
    for name in (
        "compact_l1_no_weight",
        "final_whc_p1",
        "without_l1_projection",
        "fixed_lambda_025",
        "axiswise_lambda",
        "p2_weight",
        "p4_weight",
        "base_only_no_psi4",
        "paper_shift_sum",
    ):
        assert name in variants
