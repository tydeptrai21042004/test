from __future__ import annotations

import pytest
import yaml

from tools.run_dense_paper import load_manifest, parse_csv_ints, select_methods, select_targets
from tools.run_dense_paper import DEFAULT_MANIFEST


def test_dense_runner_defaults_and_csv_selection():
    if not DEFAULT_MANIFEST.is_file():
        pytest.skip("public GitHub source package intentionally omits configs/")
    manifest = load_manifest(DEFAULT_MANIFEST)
    assert parse_csv_ints("0,1,2") == [0, 1, 2]
    assert select_targets("binary_deeplab_pennfudan,detection_pet_fasterrcnn", manifest) == [
        "binary_deeplab_pennfudan", "detection_pet_fasterrcnn"
    ]
    target = manifest["targets"]["binary_vit_drive"]
    assert select_methods(target, "dt,linear") == ["dt", "linear"]


def test_dense_runner_rejects_duplicate_seeds_and_invalid_method():
    if not DEFAULT_MANIFEST.is_file():
        pytest.skip("public GitHub source package intentionally omits configs/")
    manifest = load_manifest(DEFAULT_MANIFEST)
    with pytest.raises(Exception):
        parse_csv_ints("0,0,1")
    with pytest.raises(SystemExit):
        select_methods(manifest["targets"]["binary_vit_drive"], "bam")
