from __future__ import annotations

from pathlib import Path

import torch
import pytest
import yaml

from models.dt1d_adapter import DT1DAdapter
from models.plain_axial_depthwise_adapter import PlainAxialDepthwiseAdapter
from models.reviewer_axial_routing_adapter import ReviewerAxialRoutingAdapter

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = [
    ROOT / "configs/ablations/core_ablation.yaml",
    ROOT / "configs/ablations/needed_ablation.yaml",
    ROOT / "configs/ablations/reviewer_requested_ablation.yaml",
]


def _merged_variants():
    for path in MANIFESTS:
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        target_name = next(iter(manifest["targets"]))
        target = manifest["targets"][target_name]
        for name in target["variant_order"]:
            spec = target["variants"][name]
            method = spec["method_preset"]
            args = dict(manifest["method_presets"][method]["args"])
            args.update(spec.get("args", {}))
            yield path.stem, name, method, args


def _build(method: str, args: dict):
    common = dict(
        C=16,
        axis=args.get("dt_axis", "hw"),
        residual_scale=float(args.get("adapt_scale", 1.0)),
        gate_init=float(args.get("dt_gate_init", 0.01)),
        gate_mode=args.get("dt_gate_mode", "learned"),
        padding_mode=args.get("dt_padding", "replicate"),
        use_pointwise=bool(args.get("dt_use_pointwise", False)),
        pointwise_ratio=int(args.get("dt_pw_ratio", 32)),
        pointwise_groups=int(args.get("dt_pw_groups", 4)),
        use_bn=bool(args.get("dt_use_bn", False)),
    )
    if method == "dt1d":
        return DT1DAdapter(
            **common,
            alpha_group=int(args.get("dt_alpha_group", 16)),
            contrast_split=int(args.get("dt_contrast_split", 8)),
            detail_basis=args.get("dt_detail_basis", "orth"),
            detail_components=args.get("dt_detail_components", "offset4"),
            active_offsets=args.get("dt_active_offsets", "1,2,4,8"),
            cache_kernel=bool(args.get("dt_cache_kernel", False)),
            project_l1=bool(args.get("dt_project_l1", True)),
        )
    if method == "reviewer_routing":
        return ReviewerAxialRoutingAdapter(
            C=16,
            axis=args.get("dt_axis", "hw"),
            order=int(args.get("reviewer_order", 2)),
            dilations=args.get("reviewer_dilations", "1,2,4"),
            group_size=int(args.get("reviewer_group_size", 16)),
            shifted=bool(args.get("reviewer_shifted", True)),
            routing=args.get("reviewer_routing", "learned_softmax"),
            temperature=float(args.get("reviewer_temperature", 1.0)),
            residual_scale=float(args.get("adapt_scale", 1.0)),
            gate_init=float(args.get("dt_gate_init", 0.01)),
            gate_mode=args.get("dt_gate_mode", "learned"),
            padding_mode=args.get("dt_padding", "replicate"),
            normalize_l1=bool(args.get("reviewer_normalize_l1", True)),
            use_pointwise=bool(args.get("dt_use_pointwise", False)),
            pointwise_ratio=int(args.get("dt_pw_ratio", 32)),
            pointwise_groups=int(args.get("dt_pw_groups", 4)),
            use_bn=bool(args.get("dt_use_bn", False)),
        )
    return PlainAxialDepthwiseAdapter(
        **common,
        kernel_mode=args.get("axial_kernel_mode", "unrestricted"),
        project_l1=bool(args.get("axial_project_l1", False)),
    )


def test_all_25_ablation_variants_are_named_cleanly_and_run_forward_backward():
    if not all(path.is_file() for path in MANIFESTS):
        pytest.skip("configs/ omitted")
    signatures = {}
    names = []
    categories = set()
    for category, name, method, args in _merged_variants():
        signature = (method, tuple(sorted((key, str(value)) for key, value in args.items())))
        if signature in signatures:
            # The reviewer table intentionally repeats the canonical final row so
            # the previous-style architecture comparison is side-by-side.
            assert {signatures[signature], name} == {"final_o4_orth", "final_o4_orth_reference"}
        else:
            signatures[signature] = name
        names.append(name)
        categories.add(category)

        model = _build(method, args).train()
        x = torch.randn(2, 16, 19, 23, requires_grad=True)
        output = model(x)
        assert output.shape == x.shape
        assert torch.isfinite(output).all()
        output.float().square().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)

    assert len(names) == 25
    assert len(set(names)) == 25
    assert categories == {"core_ablation", "needed_ablation", "reviewer_requested_ablation"}
    for required in [
        "final_o4_orth", "detail_offset4_raw", "without_l1_projection",
        "without_learned_gate_fixed_001", "with_pointwise", "coarse_offsets_1_2_4",
        "final_o4_orth_reference", "plain_axial_depthwise",
        "reduced_symmetric_l1_projected", "routing_direct_symmetric_fixed_multi",
        "previous_style_routed_dt1d",
    ]:
        assert required in names
