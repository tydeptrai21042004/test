#!/usr/bin/env python3
"""Validate the canonical DT1D-Adapter and reviewer axial baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from models.dt1d_adapter import DT1DAdapter
from models.plain_axial_depthwise_adapter import PlainAxialDepthwiseAdapter



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "validation" / "dt1d_validation.json",
    )
    ns = parser.parse_args()

    torch.manual_seed(20260806)
    x = torch.randn(2, 16, 19, 23, requires_grad=True)
    dt1d = DT1DAdapter(C=16, axis="hw", alpha_group=16, padding_mode="replicate")
    y = dt1d(x)
    y.square().mean().backward()
    kernels = dt1d.build_kernels(torch.device("cpu"), torch.float32)
    joint_l1 = kernels.squeeze(2).abs().sum(-1).sum(0)
    atoms = dt1d.spectral_atoms.double()

    unprojected = DT1DAdapter(
        C=16,
        axis="hw",
        alpha_group=16,
        padding_mode="replicate",
        project_l1=False,
    )
    with torch.no_grad():
        unprojected.quotient_beta.fill_(2.0)
        unprojected.detail_eta.fill_(1.0)
    unprojected_l1 = (
        unprojected.build_kernels(torch.device("cpu"), torch.float32)
        .squeeze(2)
        .abs()
        .sum(-1)
        .sum(0)
    )

    cached = DT1DAdapter(C=16, cache_kernel=True).eval()
    cached.prepare_for_inference()
    cache_populated_before_load = cached._cached_kernels.numel() > 0
    cached.load_state_dict(cached.state_dict())
    cache_cleared_after_load = cached._cached_kernels.numel() == 0

    baselines = {}
    for mode in ("unrestricted", "direct_symmetric", "reduced_symmetric"):
        module = PlainAxialDepthwiseAdapter(C=16, kernel_mode=mode)
        baselines[mode] = {
            "output_shape": list(module(torch.randn(1, 16, 13, 17)).shape),
            "parameters": module.parameter_count_breakdown(),
            "convolution_calls": module.convolution_calls_per_forward,
        }

    report = {
        "proposal": "DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)",
        "active_detail_components": ["offset4"],
        "pointwise": False,
        "shape_ok": list(y.shape) == list(x.shape),
        "finite_forward": bool(torch.isfinite(y).all()),
        "finite_input_gradient": bool(x.grad is not None and torch.isfinite(x.grad).all()),
        "joint_l1_max": float(joint_l1.detach().max()),
        "joint_l1_projection_ok": bool(torch.all(joint_l1 <= 1.000001)),
        "projection_ablation_can_exceed_one": bool(torch.any(unprojected_l1 > 1.000001)),
        "cache_populated_before_load": bool(cache_populated_before_load),
        "cache_cleared_after_load": bool(cache_cleared_after_load),
        "detail_zero_dc": [float(v) for v in atoms.sum(1)],
        "detail_gram": atoms.matmul(atoms.T).tolist(),
        "parameter_breakdown": dt1d.parameter_count_breakdown(),
        "convolution_calls": dt1d.convolution_calls_per_forward,
        "reviewer_baselines": baselines,
    }
    output = ns.output if ns.output.is_absolute() else ROOT / ns.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
