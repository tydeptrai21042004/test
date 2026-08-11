#!/usr/bin/env python3
"""Validate the compact manifest-only experiment configuration package.

Committed configs/ intentionally contains fewer than 99 files. Individual seed/run
YAMLs are materialized at runtime under each output directory and are validated here
in a temporary directory rather than being committed to the repository.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OFFICIAL_SEEDS = {0, 1, 2}
PAPER_MANIFEST = ROOT / "configs/paper/cnn_three_seed_manifest.yaml"
DENSE_MANIFEST = ROOT / "configs/dense/dense_prediction_manifest.yaml"
ABLATION_MANIFESTS = {
    "core": ROOT / "configs/ablations/core_ablation.yaml",
    "needed": ROOT / "configs/ablations/needed_ablation.yaml",
    "reviewer_requested": ROOT / "configs/ablations/reviewer_requested_ablation.yaml",
}
ORDER_MANIFEST = ROOT / "configs/run_order/experiments_fastest_to_slowest.yaml"
CANONICAL = {
    "dt_detail_basis": "orth", "dt_detail_components": "offset4",
    "dt_alpha_group": 16, "dt_active_offsets": "1,2,4,8",
    "dt_gate_mode": "learned", "dt_use_pointwise": False,
    "dt_padding": "replicate", "dt_project_l1": True,
}
EXPECTED_ABLATION_COUNTS = {"core": 6, "needed": 9, "reviewer_requested": 10}


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"YAML root must be a mapping: {path}")
    return payload


def validate_config_tree() -> dict[str, Any]:
    root = ROOT / "configs"
    files = sorted(path for path in root.rglob("*") if path.is_file())
    yaml_files = [path for path in files if path.suffix.lower() in {".yaml", ".yml"}]
    generated_dirs = [path for path in root.rglob("generated") if path.is_dir()]
    if len(files) >= 99:
        raise AssertionError(f"configs/ must contain fewer than 99 files; found {len(files)}")
    if generated_dirs:
        raise AssertionError(f"Committed runtime-generated config directories are forbidden: {generated_dirs}")
    return {
        "file_count": len(files), "yaml_count": len(yaml_files),
        "limit": 98, "generated_dirs": 0,
    }


def _assert_canonical(args: dict[str, Any], where: str) -> None:
    if args.get("tuning_method") != "dt":
        raise AssertionError(f"Canonical proposal must use tuning_method=dt: {where}")
    for key, expected in CANONICAL.items():
        if args.get(key) != expected:
            raise AssertionError(f"Non-canonical {key} in {where}: {args.get(key)!r}; expected {expected!r}")


def validate_classification() -> dict[str, Any]:
    from main import get_args_parser
    from tools.run_cnn_paper import iter_runs, load_manifest, target_names
    from tools.run_from_config import build_command

    manifest = load_manifest(PAPER_MANIFEST)
    if manifest.get("default_seeds") != [0, 1, 2]:
        raise AssertionError("Classification official seeds must be [0,1,2]")
    if any(target.get("kind") == "ablation" for target in manifest["targets"].values()):
        raise AssertionError("Non-ablation experiment manifest must not contain ablation targets")
    _assert_canonical(manifest["method_presets"]["dt1d"]["args"], "paper manifest dt1d preset")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runs = list(iter_runs(
            manifest=manifest,
            names=target_names("all", manifest),
            seeds=[0, 1, 2], requested_methods="target",
            output_root=tmp / "outputs", data_path=ROOT / "data", device="cpu",
            smoke=False, generated_base=tmp / "generated",
        ))
        groups: dict[tuple[str, str], set[int]] = defaultdict(set)
        proposal = 0
        for config_path, _out, config in runs:
            args = config["args"]
            command = build_command(args, tmp / "validation_output")
            get_args_parser().parse_args(command[2:])
            run_key = config_path.stem.rsplit("_seed", 1)[0]
            groups[(str(config["target"]), run_key)].add(int(config["independent_seed"]))
            if config["method_preset"] == "dt1d":
                proposal += 1
                _assert_canonical(args, config["experiment_id"])
        incomplete = {str(k): sorted(v) for k, v in groups.items() if v != OFFICIAL_SEEDS}
        if incomplete:
            raise AssertionError(f"Incomplete classification groups: {incomplete}")
    return {"materialized_run_configs": len(runs), "run_groups": len(groups), "proposal_runs": proposal, "targets": len(manifest["targets"])}


def validate_dense() -> dict[str, Any]:
    from dense_main import build_parser
    from tools.run_dense_from_config import build_command
    from tools.run_dense_paper import build_args, load_manifest, materialize_config, select_targets

    manifest = load_manifest(DENSE_MANIFEST)
    if manifest.get("official_seeds") != [0, 1, 2]:
        raise AssertionError("Dense official seeds must be [0,1,2]")
    _assert_canonical(manifest["methods"]["dt"]["args"], "dense manifest dt preset")

    class Options:
        device = "cpu"; num_workers = 0; no_pretrained = False; download = False; profile_latency = False
    options = Options()
    groups: dict[tuple[str, str], set[int]] = defaultdict(set)
    proposal = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = []
        for target_name in select_targets("all", manifest):
            target = manifest["targets"][target_name]
            for method in target["methods"]:
                for seed in [0, 1, 2]:
                    args = build_args(target, manifest["methods"][method], seed, smoke=False, options=options)
                    path = materialize_config(
                        manifest=manifest, target_name=target_name, method=method, seed=seed,
                        args=args, generated_root=tmp / "generated",
                    )
                    payload = load_yaml(path)
                    command = build_command(payload, data_path=ROOT / "data", output_dir=tmp / "out", device="cpu")
                    build_parser().parse_args(command[2:])
                    groups[(target_name, method)].add(seed)
                    files.append(path)
                    if method == "dt":
                        proposal += 1
                        _assert_canonical(args, payload["experiment_id"])
        incomplete = {str(k): sorted(v) for k, v in groups.items() if v != OFFICIAL_SEEDS}
        if incomplete:
            raise AssertionError(f"Incomplete dense groups: {incomplete}")
    return {"materialized_run_configs": len(files), "run_groups": len(groups), "proposal_runs": proposal, "targets": len(manifest["targets"])}


def validate_ablation_coverage() -> dict[str, Any]:
    categories: dict[str, list[str]] = {}
    target_count = 0
    total_runtime_configs = 0
    all_variants: set[str] = set()
    for category, path in ABLATION_MANIFESTS.items():
        manifest = load_yaml(path)
        if manifest.get("default_seeds") != [0, 1, 2]:
            raise AssertionError(f"{category}: official seeds must be [0,1,2]")
        _assert_canonical(manifest["method_presets"]["dt1d"]["args"], f"{category} dt1d preset")
        if len(manifest["targets"]) != 2:
            raise AssertionError(f"{category}: expected two target settings")
        expected_count = EXPECTED_ABLATION_COUNTS[category]
        reference_names = None
        for target_name, target in manifest["targets"].items():
            names = list(target.get("variant_order", target.get("variants", {})))
            if len(names) != expected_count or set(names) != set(target.get("variants", {})):
                raise AssertionError(f"{category}/{target_name}: expected {expected_count} complete variants")
            if reference_names is None:
                reference_names = names
            elif names != reference_names:
                raise AssertionError(f"{category}: both target settings must use the same logical variant order")
            total_runtime_configs += expected_count * 3
            target_count += 1
        categories[category] = list(reference_names or [])
        overlap = all_variants.intersection(categories[category])
        if overlap:
            raise AssertionError(f"Ablation categories overlap: {sorted(overlap)}")
        all_variants.update(categories[category])
    if len(all_variants) != 25:
        raise AssertionError(f"Ablation category union must contain all 25 variants; found {len(all_variants)}")
    return {"categories": categories, "unique_variants": len(all_variants), "targets": target_count, "runtime_run_configs": total_runtime_configs}


def validate_experiment_order() -> dict[str, Any]:
    schedule = load_yaml(ORDER_MANIFEST)
    experiments = schedule.get("experiments", [])
    if not experiments:
        raise AssertionError("Experiment schedule is empty")
    ranks = [int(item["rank"]) for item in experiments]
    if ranks != list(range(1, len(experiments) + 1)):
        raise AssertionError("Experiment ranks must be contiguous")
    scores = [float(item["relative_cost_score"]) for item in experiments]
    if scores != sorted(scores):
        raise AssertionError("Experiment schedule is not fastest-to-slowest by relative cost score")
    if len({item["target"] for item in experiments}) != len(experiments):
        raise AssertionError("Experiment schedule contains duplicate targets")

    paper = load_yaml(PAPER_MANIFEST)
    dense = load_yaml(DENSE_MANIFEST)
    expected = set(paper["targets"]) | set(dense["targets"])
    observed = {item["target"] for item in experiments}
    if observed != expected:
        raise AssertionError(f"Experiment schedule target mismatch: missing={sorted(expected-observed)}, extra={sorted(observed-expected)}")
    return {"experiment_count": len(experiments), "first": experiments[0]["target"], "last": experiments[-1]["target"], "ordering": schedule.get("ordering")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = {
        "official_seeds": sorted(OFFICIAL_SEEDS),
        "config_tree": validate_config_tree(),
        "classification": validate_classification(),
        "dense": validate_dense(),
        "ablations": validate_ablation_coverage(),
        "experiment_order": validate_experiment_order(),
        "status": "passed",
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
