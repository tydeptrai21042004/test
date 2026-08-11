#!/usr/bin/env python3
"""Validate the public DT1D source package.

The public GitHub tree may intentionally omit the large ``configs/`` directory.
When manifests are present they are validated; otherwise source-level proposal,
metadata, syntax, and canonical-default checks still run.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "configs/paper/cnn_three_seed_manifest.yaml"
DENSE_MANIFEST = ROOT / "configs/dense/dense_prediction_manifest.yaml"
REVIEWER_MANIFEST = ROOT / "configs/ablations/reviewer_requested_ablation.yaml"
REQUIRED = [
    "README.md", "REPRODUCIBILITY.md", "MANUSCRIPT_TO_CODE.md",
    "MANUSCRIPT_ALIGNMENT_NOTES.md", "VERSION", "CHANGELOG.md",
    "requirements.txt", "requirements-kaggle.txt", "environment.yml",
    "CITATION.cff", "codemeta.json", ".zenodo.json", "LICENSE",
    "main.py", "dense_main.py", "models/dt1d_adapter.py",
    "models/plain_axial_depthwise_adapter.py", "models/reviewer_axial_routing_adapter.py",
    "tools/run_from_config.py", "tools/run_cnn_paper.py", "tools/aggregate_cnn_paper.py",
    "tools/benchmark_reviewer_efficiency.py", "tools/validate_dt1d.py",
    "tools/run_dense_paper.py", "tools/aggregate_dense_results.py",
    "RUN_DT1D_REVIEWER_ABLATION.sh", "KAGGLE_CNN_THREE_SEED_RUN.sh",
    "RUN_EXPERIMENTS_FASTEST_FIRST.sh", "RUN_ABLATION_CORE.sh",
    "RUN_ABLATION_NEEDED.sh", "RUN_ABLATION_REVIEWER.sh", "RUN_ALL_ABLATIONS.sh",
    "configs/ablations/core_ablation.yaml", "configs/ablations/needed_ablation.yaml",
    "configs/ablations/reviewer_requested_ablation.yaml",
    "configs/run_order/experiments_fastest_to_slowest.yaml",
    "scripts/dense/run_dense_prediction_three_seed.sh",
]
FORBIDDEN = [
    "models/hcc_adapter.py", "models/hosq_lite_c1_adapter.py",
    "configs/experiments/scdq_three_seed_manifest.yaml",
    "configs/experiments/hosq_three_seed_manifest.yaml",
]
CANONICAL = {
    "dt_detail_basis": "orth",
    "dt_detail_components": "offset4",
    "dt_alpha_group": 16,
    "dt_active_offsets": "1,2,4,8",
    "dt_gate_mode": "learned",
    "dt_use_pointwise": False,
    "dt_padding": "replicate",
    "dt_project_l1": True,
}


def _validate_manifest(manifest: dict) -> int:
    if manifest.get("scope") != "paper_experiments_compact_manifest":
        raise SystemExit("Paper manifest scope must be paper_experiments_compact_manifest")
    if manifest.get("default_seeds") != [0, 1, 2]:
        raise SystemExit("Official seed set must be [0,1,2]")
    proposal = manifest["method_presets"]["dt1d"]["args"]
    if proposal.get("tuning_method") != "dt":
        raise SystemExit("Canonical proposal must use tuning_method=dt")
    for key, expected in CANONICAL.items():
        if proposal.get(key) != expected:
            raise SystemExit(f"Invalid proposal setting {key}: {proposal.get(key)!r}")
    if any(target.get("kind") == "ablation" for target in manifest["targets"].values()):
        raise SystemExit("Paper experiment manifest must not contain ablation targets")
    order = manifest.get("target_order", [])
    if order and set(order) != set(manifest["targets"]):
        raise SystemExit("Paper target_order must contain each experiment target exactly once")
    return 0

def main() -> None:
    missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("Missing files:\n" + "\n".join(missing))
    present_forbidden = [name for name in FORBIDDEN if (ROOT / name).exists()]
    if present_forbidden:
        raise SystemExit("Legacy files remain:\n" + "\n".join(present_forbidden))

    for path in [ROOT / "main.py", ROOT / "dense_main.py", *ROOT.glob("models/**/*.py"), *ROOT.glob("dense_prediction/**/*.py"), *ROOT.glob("tools/**/*.py"), *ROOT.glob("tests/**/*.py")]:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    # Direct source defaults are authoritative in the config-free GitHub tree.
    from main import get_args_parser
    from dense_main import build_parser
    from models.dt1d_adapter import DT1DAdapter

    cls_args = get_args_parser().parse_args([])
    for key, expected in CANONICAL.items():
        if getattr(cls_args, key) != expected:
            raise SystemExit(f"Classification default {key}={getattr(cls_args, key)!r}; expected {expected!r}")
    model = DT1DAdapter(C=16)
    if model.proposal_name != "HOSQ-Lite-C1-O4-Orth" or model.detail_components != "offset4":
        raise SystemExit("DT1DAdapter constructor is not the canonical O4-Orth proposal")
    if model.use_pointwise:
        raise SystemExit("Canonical proposal must not enable pointwise mixing")
    dense_args = build_parser().parse_args([
        "--task", "binary_segmentation", "--pipeline", "deeplab_mobilenet_v3", "--dataset", "fake_binary"
    ])
    for key, expected in CANONICAL.items():
        if getattr(dense_args, key) != expected:
            raise SystemExit(f"Dense default {key}={getattr(dense_args, key)!r}; expected {expected!r}")

    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    environment = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
    for name, value in {
        "CITATION.cff": str(citation.get("version")),
        "codemeta.json": str(codemeta.get("version")),
        ".zenodo.json": str(zenodo.get("version")),
    }.items():
        if value != version:
            raise SystemExit(f"Release metadata version mismatch: VERSION={version}, {name}={value}")
    if not str(environment.get("name", "")).endswith(version):
        raise SystemExit("Conda environment name does not match VERSION")

    generated_configs = 0
    targets = 0
    config_mode = "source-only"
    if MANIFEST.is_file():
        manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
        generated_configs = _validate_manifest(manifest)
        targets = len(manifest["targets"])
        config_mode = "manifest-present"
    if DENSE_MANIFEST.is_file():
        dense_manifest = yaml.safe_load(DENSE_MANIFEST.read_text(encoding="utf-8"))
        if dense_manifest.get("official_seeds") != [0, 1, 2]:
            raise SystemExit("Dense official seed set must be [0,1,2]")

    from tools.validate_all_configs import validate_config_tree, validate_ablation_coverage, validate_experiment_order
    compact_tree = validate_config_tree()
    validate_ablation_coverage()
    validate_experiment_order()

    print(json.dumps({
        "status": "ok",
        "version": version,
        "proposal": "DT1D-Adapter (HOSQ-Lite-C1-O4-Orth)",
        "canonical_detail": "offset4",
        "pointwise": False,
        "config_mode": config_mode,
        "targets": targets,
        "generated_configs_committed": generated_configs,
        "configs_file_count": compact_tree["file_count"],
        "official_seeds": [0, 1, 2],
    }, indent=2))


if __name__ == "__main__":
    main()
