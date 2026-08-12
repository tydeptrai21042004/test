#!/usr/bin/env python3
"""Deterministic structural/math validation for WHC-Compact-DT1D."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torchvision.models import resnet18

from main import _add_adapters, canonicalize_args, get_args_parser
from models.dt1d_adapter import DT1DAdapter
from models.whc_compact_dt1d_adapter import WHCCompactDT1DAdapter
from tools.profile_efficiency import _functional_adapter_macs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=None)
    ns = ap.parse_args()

    torch.manual_seed(123)
    x = torch.randn(2, 64, 13, 15)
    compact_l1 = DT1DAdapter(
        64,
        axis="hw",
        alpha_group=16,
        active_offsets="1,2,4",
        detail_components="offset4",
        gate_init=0.01,
        project_l1=True,
    )
    whc = WHCCompactDT1DAdapter(64)
    init_error = float((compact_l1(x) - whc(x)).abs().max().detach())

    k = whc.build_kernels(torch.device("cpu"), torch.float32)
    joint_l1_max = float(k.abs().sum(-1).sum(0).max().detach())

    target = torch.randn_like(x)
    loss = ((whc(x) - target) ** 2).mean()
    loss.backward()
    lambda_grad = float(whc.whc_theta.grad.abs().sum())

    counts = {}
    for method in ("dt", "whc_dt"):
        args = get_args_parser().parse_args([
            "--tuning_method", method,
            "--backbone", "resnet18",
            "--weights", "none",
        ])
        args = canonicalize_args(args)
        model = resnet18(weights=None)
        _add_adapters(model, args)
        adapters = [m for m in model.modules() if getattr(m, "is_dt1d_adapter", False)]
        counts[method] = {
            "adapter_count": len(adapters),
            "adapter_params": int(sum(sum(p.numel() for p in a.parameters()) for a in adapters)),
            "functional_adapter_macs_224": int(_functional_adapter_macs(model, torch.randn(1, 3, 224, 224))),
            "kernel_sizes": [int(getattr(a, "effective_kernel_size", 17)) for a in adapters],
        }

    result = {
        "proposal": whc.proposal_name,
        "base_support": [1, 2, 4],
        "base_kernel_size": 9,
        "whc_p": 2,
        "effective_kernel_size": int(whc.effective_kernel_size),
        "lambda_mode": "learned",
        "lambda_scope": "block",
        "lambda_init": 0.0,
        "lambda_max": 0.5,
        "joint_l1_projection": True,
        "initial_mapping_max_abs_error_vs_compact_l1": init_error,
        "joint_l1_max_at_init": joint_l1_max,
        "lambda_gradient_abs_sum": lambda_grad,
        "resnet18": counts,
        "adapter_param_reduction_pct_vs_dt": 100.0 * (
            counts["dt"]["adapter_params"] - counts["whc_dt"]["adapter_params"]
        ) / counts["dt"]["adapter_params"],
        "adapter_mac_reduction_pct_vs_dt": 100.0 * (
            counts["dt"]["functional_adapter_macs_224"] - counts["whc_dt"]["functional_adapter_macs_224"]
        ) / counts["dt"]["functional_adapter_macs_224"],
    }

    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if ns.output is not None:
        ns.output.parent.mkdir(parents=True, exist_ok=True)
        ns.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
