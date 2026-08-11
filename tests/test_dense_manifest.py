import pytest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dense_manifest_contains_all_manuscript_pipelines_and_datasets():
    path = ROOT / "configs/dense/dense_prediction_manifest.yaml"
    if not path.is_file():
        pytest.skip("public GitHub source package intentionally omits configs/")
    manifest = yaml.safe_load(path.read_text())
    targets = manifest["targets"]
    assert set(targets) == {
        "binary_deeplab_pennfudan",
        "binary_deeplab_drive",
        "binary_vit_pennfudan",
        "binary_vit_drive",
        "semantic_pet_deeplab",
        "detection_pet_fasterrcnn",
    }
    assert targets["binary_deeplab_pennfudan"]["dataset"] == "pennfudan"
    assert targets["binary_deeplab_drive"]["dataset"] == "drive"
    assert targets["semantic_pet_deeplab"]["dataset"] == "oxford_pet_segmentation"
    assert targets["detection_pet_fasterrcnn"]["dataset"] == "oxford_pet_detection"
    assert targets["detection_pet_fasterrcnn"]["max_test_samples"] == 80
    for target in targets.values():
        assert "dt" in target["methods"]
