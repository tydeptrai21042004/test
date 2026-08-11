#!/usr/bin/env python3
"""Materialize and run all manuscript dense-prediction experiments."""
from __future__ import annotations

import argparse
import copy
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "dense" / "dense_prediction_manifest.yaml"


def parse_csv_ints(text: str) -> list[int]:
    values = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not values:
        raise argparse.ArgumentTypeError("At least one seed is required")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("Seeds must be unique independent runs")
    return values


def parse_csv_strings(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]


def cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def load_manifest(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf8"))
    for key in ("official_seeds", "methods", "targets"):
        if not isinstance(payload, dict) or key not in payload:
            raise SystemExit(f"Dense manifest missing {key!r}: {path}")
    return payload


def select_targets(requested: str, manifest: dict[str, Any]) -> list[str]:
    if requested == "all":
        declared_order = manifest.get("target_order")
        if declared_order is not None:
            names = list(declared_order)
            if set(names) != set(manifest["targets"]):
                raise SystemExit("Dense manifest target_order must contain every target exactly once.")
        else:
            names = list(manifest["targets"])
    else:
        names = parse_csv_strings(requested)
    unknown = [name for name in names if name not in manifest["targets"]]
    if unknown:
        raise SystemExit(f"Unknown dense target(s): {unknown}. Available: {list(manifest['targets'])}")
    return names


def select_methods(target: dict[str, Any], requested: str) -> list[str]:
    available = list(target["methods"])
    if not requested or requested == "target":
        return available
    names = parse_csv_strings(requested)
    unknown = [name for name in names if name not in available]
    if unknown:
        raise SystemExit(f"Method(s) {unknown} are not enabled for this target; available: {available}")
    return names


def build_args(target: dict[str, Any], method_spec: dict[str, Any], seed: int, *, smoke: bool, options) -> dict[str, Any]:
    merged = {
        "task": target["task"], "pipeline": target["pipeline"], "dataset": target["dataset"],
        "num_classes": target["num_classes"], "input_size": target["input_size"],
        "epochs": target["epochs"], "batch_size": target["batch_size"], "seed": seed,
        "data_path": "data", "device": options.device, "num_workers": options.num_workers,
        "pretrained": not options.no_pretrained, "download": options.download,
        "profile_latency": options.profile_latency,
        "max_train_samples": target.get("max_train_samples", 0),
        "max_val_samples": target.get("max_val_samples", 0),
        "max_test_samples": target.get("max_test_samples", 0),
    }
    merged.update(copy.deepcopy(method_spec.get("args", {})))
    if smoke:
        merged.update({
            "dataset": {"binary_segmentation": "fake_binary", "semantic_segmentation": "fake_semantic", "detection": "fake_detection"}[target["task"]],
            "pretrained": False, "epochs": 1, "input_size": 64,
            "batch_size": 1 if target["task"] == "detection" else 2,
            "fake_train_size": 2 if target["task"] == "detection" else 4,
            "fake_val_size": 1 if target["task"] == "detection" else 2,
            "fake_test_size": 1 if target["task"] == "detection" else 2,
            "max_train_samples": 0, "max_val_samples": 0, "max_test_samples": 0,
            "profile_latency": False, "save_checkpoint": False, "use_amp": False,
            "pin_mem": False, "vit_variant": "tiny" if target["pipeline"] == "vit_b16_dense" else "vit_b16",
            "detector_variant": "tiny" if target["task"] == "detection" else "mobilenet_v3_fpn",
        })
    return merged


def materialize_config(*, manifest: dict[str, Any], target_name: str, method: str, seed: int, args: dict[str, Any], generated_root: Path) -> Path:
    generated_dir = generated_root / target_name
    generated_dir.mkdir(parents=True, exist_ok=True)
    path = generated_dir / f"{method}_seed{seed}.yaml"
    payload = {
        "schema_version": 1,
        "experiment_id": f"{target_name}_{method}_seed{seed}",
        "target": target_name,
        "method_preset": method,
        "method_label": manifest["methods"][method].get("label", method),
        "independent_seed": seed,
        "proposal_realization": manifest.get("proposal", {}).get("realization"),
        "args": args,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--target", default="all", help="all or comma-separated target names")
    parser.add_argument("--methods", default="target", help="target or comma-separated methods")
    parser.add_argument("--seeds", type=parse_csv_ints, default=None)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "dense_prediction")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--profile-latency", type=lambda v: str(v).lower() in {"1", "true", "yes", "on"}, default=True)
    parser.add_argument("--skip-if-complete", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--max-runs", type=int, default=0)
    options = parser.parse_args(argv)

    manifest_path = options.manifest if options.manifest.is_absolute() else ROOT / options.manifest
    manifest = load_manifest(manifest_path)
    seeds = options.seeds if options.seeds is not None else [int(seed) for seed in manifest["official_seeds"]]
    target_names = select_targets(options.target, manifest)
    output_root = options.output_root if options.output_root.is_absolute() else ROOT / options.output_root
    data_root = options.data_root if options.data_root.is_absolute() else ROOT / options.data_root
    # Dense per-run YAMLs are generated at runtime under outputs instead of
    # being committed into configs/. This keeps the config package compact.
    generated_root = output_root / "_generated_configs"

    runs = []
    for target_name in target_names:
        target = manifest["targets"][target_name]
        for method in select_methods(target, options.methods):
            method_spec = manifest["methods"][method]
            for seed in seeds:
                run_args = build_args(target, method_spec, seed, smoke=options.smoke, options=options)
                config = materialize_config(
                    manifest=manifest, target_name=target_name, method=method, seed=seed,
                    args=run_args, generated_root=generated_root,
                )
                output = output_root / target_name / method / f"seed{seed}"
                data_path = data_root / target.get("data_subdir", "")
                runs.append((config, output, data_path, target_name, method, seed))
    if options.max_runs:
        runs = runs[: options.max_runs]
    if not runs:
        raise SystemExit("No dense runs selected")

    plan = {
        "manifest": str(manifest_path), "targets": target_names, "seeds": seeds,
        "method_request": options.methods, "run_count": len(runs), "smoke": options.smoke,
        "runs": [{"config": str(c), "output_dir": str(o), "target": t, "method": m, "seed": s} for c,o,_d,t,m,s in runs],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "execution_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf8")
    print(json.dumps(plan, indent=2))
    if options.plan_only:
        return 0

    failures = []
    for index, (config, output, data_path, target, method, seed) in enumerate(runs, start=1):
        command = [
            sys.executable, str(ROOT / "tools" / "run_dense_from_config.py"), str(config),
            "--data-path", str(data_path.resolve()), "--output-dir", str(output.resolve()),
            "--device", "cpu" if options.smoke else options.device,
        ]
        if options.dry_run:
            command.append("--dry-run")
        if options.skip_if_complete:
            command.append("--skip-if-complete")
        print(f"[{index}/{len(runs)}] {shlex.join(command)}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            failures.append({"target": target, "method": method, "seed": seed, "returncode": result.returncode})
            if not options.continue_on_error:
                break
    report = {"runs_selected": len(runs), "failures": failures}
    (output_root / "execution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
