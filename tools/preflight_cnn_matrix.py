#!/usr/bin/env python3
"""Instantiate the CNN experiment matrix and verify trainability policies.

This is a no-dataset, no-pretrained-download preflight. It validates that every
selected target/method can construct its CNN model and that Full fine-tuning,
Linear probing, and PEFT trainability policies are internally consistent.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASS_COUNTS = {
    "dtd": 47,
    "flowers102": 102,
    "svhn": 10,
    "oxford_iiit_pet": 37,
    "food101": 101,
    "caltech101": 101,
    "eurosat": 10,
    "fgvc_aircraft": 100,
}



def deep_merge(*maps: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mapping in maps:
        for key, value in mapping.items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
    return result


def target_names(requested: str, targets: dict[str, Any]) -> list[str]:
    if requested == "all":
        return list(targets)
    names = [item.strip() for item in requested.split(",") if item.strip()]
    unknown = sorted(set(names) - set(targets))
    if unknown:
        raise SystemExit(f"Unknown target(s): {unknown}")
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/paper/cnn_three_seed_manifest.yaml")
    parser.add_argument("--target", default="all", help="Target name, comma-separated targets, or all.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--forward-check", action="store_true", help="Run a finite forward pass on each configuration.")
    parser.add_argument("--backward-check", action="store_true", help="Run backward and validate trainable gradients.")
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-configs", type=int, default=None)
    parser.add_argument(
        "--deduplicate-builds",
        action="store_true",
        help="Build each unique backbone/method/adapter structure once across targets.",
    )
    parser.add_argument(
        "--fixed-num-classes",
        type=int,
        default=None,
        help="Use one head size for structural preflight; useful with --deduplicate-builds.",
    )
    ns = parser.parse_args()
    if ns.backward_check:
        ns.forward_check = True
    if ns.input_size < 32:
        raise SystemExit("--input-size must be at least 32 for the supported CNN backbones.")
    if ns.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")

    import main as training

    manifest_path = ns.manifest if ns.manifest.is_absolute() else ROOT / ns.manifest
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    names = target_names(ns.target, manifest["targets"])
    base_parser = training.get_args_parser()
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    seen: set[str] = set()
    checked = 0

    for target_name in names:
        target = manifest["targets"][target_name]
        variants = target.get("variants") if target.get("kind") == "ablation" else None
        units = []
        if variants:
            for variant_name, variant_spec in variants.items():
                if isinstance(variant_spec, dict) and "method_preset" in variant_spec:
                    method_name = str(variant_spec["method_preset"])
                    variant_args = dict(variant_spec.get("args", {}))
                else:
                    method_name = str(target.get("base_method", "dt1d"))
                    variant_args = dict(variant_spec or {})
                units.append((method_name, variant_name, variant_args))
        else:
            units = [(method, None, {}) for method in target.get("methods", [])]

        for method_name, variant_name, variant_args in units:
            if ns.max_configs is not None and checked >= ns.max_configs:
                break
            preset = manifest["method_presets"][method_name]
            merged = deep_merge(
                manifest["common_args"],
                {
                    "dataset": target["dataset"],
                    "backbone": target["backbone"],
                    "epochs": target["epochs"],
                    "batch_size": target["batch_size"],
                },
                target.get("args", {}),
                preset.get("args", {}),
                variant_args,
            )
            signature_payload = {
                "method": method_name,
                "backbone": merged["backbone"],
                "args": preset.get("args", {}),
                "variant_args": variant_args,
            }
            if not ns.deduplicate_builds:
                signature_payload.update({
                    "target": target_name,
                    "variant": variant_name,
                    "dataset": merged["dataset"],
                })
            signature = json.dumps(signature_payload, sort_keys=True)
            if signature in seen:
                continue
            seen.add(signature)
            checked += 1

            args = base_parser.parse_args([])
            for key, value in merged.items():
                if hasattr(args, key):
                    setattr(args, key, value)
            args.weights = "none"
            args.clip_model = None
            args.nb_classes = (
                int(ns.fixed_num_classes)
                if ns.fixed_num_classes is not None
                else CLASS_COUNTS[str(target["dataset"])]
            )
            args = training.canonicalize_args(args)

            try:
                model, adapter_ids = training.build_model_for_experiment(args)
                model = training.set_trainability_policy(model, args, adapter_ids)
                total = sum(parameter.numel() for parameter in model.parameters())
                trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
                trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]

                if method_name == "full" and trainable != total:
                    raise AssertionError(f"Full fine-tuning has {trainable}/{total} trainable parameters")
                if method_name == "linear":
                    if trainable <= 0 or trainable >= total:
                        raise AssertionError(f"Linear probing has invalid count {trainable}/{total}")
                    if any(not training._is_head_param(name) for name in trainable_names):
                        raise AssertionError("Linear probing exposed non-head parameters")
                if method_name == "bitfit":
                    non_head_biases = [
                        name for name in trainable_names
                        if name.endswith(".bias") and not training._is_head_param(name)
                    ]
                    if not non_head_biases:
                        raise AssertionError(
                            "BitFit exposed no backbone bias parameters and collapsed to Linear probing"
                        )
                if method_name not in {"full", "linear"} and not (0 < trainable < total):
                    raise AssertionError(f"PEFT method has invalid count {trainable}/{total}")

                forward_shape = None
                finite_forward = None
                finite_gradients = None
                trainable_gradients = None
                if ns.forward_check:
                    import torch

                    model = model.cpu().train(mode=ns.backward_check)
                    model.zero_grad(set_to_none=True)
                    sample = torch.randn(ns.batch_size, 3, ns.input_size, ns.input_size)
                    logits = model(sample)
                    expected_shape = (ns.batch_size, int(args.nb_classes))
                    if tuple(logits.shape) != expected_shape:
                        raise AssertionError(
                            f"Forward shape mismatch: got={tuple(logits.shape)}, expected={expected_shape}"
                        )
                    if not torch.isfinite(logits).all():
                        raise AssertionError("Forward pass produced non-finite values")
                    forward_shape = list(logits.shape)
                    finite_forward = True

                    if ns.backward_check:
                        logits.float().square().mean().backward()
                        gradients = [
                            parameter.grad
                            for parameter in model.parameters()
                            if parameter.requires_grad and parameter.grad is not None
                        ]
                        if not gradients:
                            raise AssertionError("No trainable parameter received a gradient")
                        if not all(torch.isfinite(gradient).all() for gradient in gradients):
                            raise AssertionError("Backward pass produced non-finite gradients")

                        # Hook-based adapter controls can be marked trainable while being
                        # accidentally disconnected from the backbone output.  Require every
                        # trainable pet_adapter tensor to participate in autograd and require
                        # at least one adapter tensor to receive a non-zero gradient.
                        adapter_named = [
                            (name, parameter) for name, parameter in model.named_parameters()
                            if "pet_adapter" in name and parameter.requires_grad and parameter.numel() > 0
                        ]
                        if method_name in {"dt1d", "plain_axial", "direct_symmetric", "reduced_symmetric", "reviewer_routing"}:
                            if not adapter_named:
                                raise AssertionError("Adapter method exposed no trainable pet_adapter parameters")
                            missing = [name for name, parameter in adapter_named if parameter.grad is None]
                            if missing:
                                raise AssertionError(f"Disconnected adapter parameters (no gradient): {missing[:8]}")
                            if not all(torch.isfinite(parameter.grad).all() for _, parameter in adapter_named):
                                raise AssertionError("Adapter backward pass produced non-finite gradients")
                            if not any(parameter.grad.abs().sum().item() > 0.0 for _, parameter in adapter_named):
                                raise AssertionError("Adapter is connected but all adapter gradients are exactly zero")

                        trainable_gradients = len(gradients)
                        finite_gradients = True
                record = {
                    "target": target_name,
                    "dataset": target["dataset"],
                    "backbone": target["backbone"],
                    "method": method_name,
                    "variant": variant_name,
                    "total_parameters": total,
                    "trainable_parameters": trainable,
                    "forward_shape": forward_shape,
                    "finite_forward": finite_forward,
                    "finite_gradients": finite_gradients,
                    "trainable_gradient_tensors": trainable_gradients,
                    "status": "ok",
                }
                records.append(record)
            except Exception as exc:
                records.append({
                    "target": target_name,
                    "dataset": target["dataset"],
                    "backbone": target["backbone"],
                    "method": method_name,
                    "variant": variant_name,
                    "status": "failed",
                    "error": repr(exc),
                })
                failures.append(f"{target_name}/{method_name}/{variant_name}: {exc!r}")
            finally:
                if "model" in locals():
                    del model
                gc.collect()

    report = {
        "status": "ok" if not failures else "failed",
        "scope": "cnn_classification_only",
        "targets": names,
        "checked_model_configurations": len(records),
        "forward_check": bool(ns.forward_check),
        "backward_check": bool(ns.backward_check),
        "failures": failures,
        "records": records,
        "note": "The cleaned manifest is authoritative for all new reviewer reruns.",
    }
    text = json.dumps(report, indent=2)
    print(text)
    if ns.output is not None:
        output = ns.output if ns.output.is_absolute() else ROOT / ns.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
