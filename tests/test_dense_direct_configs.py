from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import yaml
import pytest

from dense_main import build_parser
from tools.run_dense_from_config import build_command
from tools.run_dense_paper import build_args, materialize_config

ROOT = Path(__file__).resolve().parents[1]


def test_dense_configs_materialize_at_runtime_and_are_three_seed_complete(tmp_path):
    manifest_path = ROOT / "configs/dense/dense_prediction_manifest.yaml"
    if not manifest_path.is_file():
        pytest.skip("configs/ omitted")
    manifest = yaml.safe_load(manifest_path.read_text())
    options = SimpleNamespace(device="cpu", num_workers=0, no_pretrained=False, download=False, profile_latency=False)
    groups = defaultdict(set)
    files = []
    for target_name in manifest["target_order"]:
        target = manifest["targets"][target_name]
        for method in target["methods"]:
            for seed in (0, 1, 2):
                args = build_args(target, manifest["methods"][method], seed, smoke=False, options=options)
                path = materialize_config(
                    manifest=manifest, target_name=target_name, method=method, seed=seed,
                    args=args, generated_root=tmp_path / "generated",
                )
                payload = yaml.safe_load(path.read_text())
                command = build_command(payload, data_path=ROOT / "data", output_dir=tmp_path / "out", device="cpu")
                parsed = build_parser().parse_args(command[2:])
                assert parsed.seed == seed
                groups[(target_name, method)].add(seed)
                files.append(path)
    assert len(files) == 108
    assert len(groups) == 36
    assert all(seeds == {0, 1, 2} for seeds in groups.values())
    assert not (ROOT / "configs/dense/generated").exists()
