from __future__ import annotations

import json
from pathlib import Path

import yaml
import pytest

import main as training

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    path = ROOT / "configs/paper/cnn_three_seed_manifest.yaml"
    if not path.is_file():
        pytest.skip("public GitHub source package intentionally omits configs/")
    return yaml.safe_load(path.read_text())


def test_required_publication_files_exist():
    required = [
        "requirements.txt", "environment.yml", "CITATION.cff",
        "REPRODUCIBILITY.md", "MANUSCRIPT_TO_CODE.md", "MANUSCRIPT_ALIGNMENT_NOTES.md",
        "tools/run_cnn_paper.py", "tools/aggregate_cnn_paper.py",
        "RUN_DT1D_REVIEWER_ABLATION.sh", "KAGGLE_CNN_THREE_SEED_RUN.sh",
        "RUN_EXPERIMENTS_FASTEST_FIRST.sh", "RUN_ABLATION_CORE.sh",
        "RUN_ABLATION_NEEDED.sh", "RUN_ABLATION_REVIEWER.sh",
        "dense_main.py",
        "tools/run_dense_paper.py", "tools/aggregate_dense_results.py",
        "scripts/dense/run_dense_prediction_three_seed.sh",
    ]
    for relative in required:
        assert (ROOT / relative).is_file(), relative


def test_manifest_is_cnn_only_and_three_seed():
    cfg = manifest()
    assert cfg["scope"] == "paper_experiments_compact_manifest"
    assert cfg["default_seeds"] == [0, 1, 2]
    forbidden = ("vit", "swin", "transformer", "deit", "beit", "clip")
    for target in cfg["targets"].values():
        assert not any(token in target["backbone"].lower() for token in forbidden)


def test_comparison_targets_include_dt_full_and_linear():
    cfg = manifest()
    for name, target in cfg["targets"].items():
        if target["kind"] in {"comparison", "tradeoff_figure"}:
            assert {"dt1d", "full", "linear"}.issubset(target["methods"]), name


def test_dt_preset_is_only_the_revised_proposal():
    args = manifest()["method_presets"]["dt1d"]["args"]
    assert args["tuning_method"] == "dt"
    assert args["dt_detail_basis"] == "orth"
    assert args["dt_detail_components"] == "offset4"
    assert args["dt_alpha_group"] == 16
    assert args["dt_active_offsets"] == "1,2,4,8"
    assert args["dt_project_l1"] is True
    assert not any(k.startswith("hcc_") for k in args)
    assert "dt_variant" not in args


def test_legacy_source_files_are_removed():
    forbidden = [
        "models/hcc_adapter.py",
        "models/hosq_lite_c1_adapter.py",
        "configs/experiments/scdq_three_seed_manifest.yaml",
        "configs/experiments/hosq_three_seed_manifest.yaml",
    ]
    for relative in forbidden:
        assert not (ROOT / relative).exists(), relative


def test_caltech_splits_are_exact_disjoint_partitions():
    for seed in (0, 1, 2):
        split = json.loads((ROOT / f"splits/caltech101/seed{seed}_holdout20.json").read_text())
        train, val, test = split["train_indices"], split["val_indices"], split["test_indices"]
        assert len(train) == 6942 and len(val) == 868 and len(test) == 867
        assert set(train).isdisjoint(val)
        assert set(train).isdisjoint(test)
        assert set(val).isdisjoint(test)
        assert len(set(train + val + test)) == split["dataset_length"] == 8677


def test_publication_configs_are_materialized_at_runtime_and_portable(tmp_path):
    cfg = manifest()
    runs = list(training_runs(cfg, tmp_path))
    assert len(runs) == 381
    supported = {action.dest for action in training.get_args_parser()._actions}
    for config_path, _output_dir, generated in runs:
        args = generated["args"]
        assert args["data_path"] == "data"
        assert args["device"] == "cpu"
        assert args["deterministic"] is True
        assert args["dataset"] != "fake"
        assert str(args["weights"]).lower() != "none"
        unknown = sorted(set(args) - supported)
        assert not unknown, f"{config_path} has unsupported args: {unknown}"
    assert not (ROOT / "configs/paper/generated").exists()


def training_runs(cfg, tmp_path):
    from tools.run_cnn_paper import iter_runs, target_names
    return iter_runs(
        manifest=cfg, names=target_names("all", cfg), seeds=[0, 1, 2],
        requested_methods="target", output_root=tmp_path / "outputs",
        data_path=tmp_path / "data", device="cpu", smoke=False,
        generated_base=tmp_path / "generated",
    )


def test_release_metadata_versions_match():
    version = (ROOT / "VERSION").read_text().strip()
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    codemeta = json.loads((ROOT / "codemeta.json").read_text())
    zenodo = json.loads((ROOT / ".zenodo.json").read_text())
    environment_name = yaml.safe_load((ROOT / "environment.yml").read_text())["name"]
    assert citation["version"] == version
    assert codemeta["version"] == version
    assert zenodo["version"] == version
    assert environment_name.endswith(version)
