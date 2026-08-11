from __future__ import annotations

import csv
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_config_tree_is_compact_and_manifest_only():
    files = [p for p in (ROOT / "configs").rglob("*") if p.is_file()]
    assert len(files) < 99
    assert not list((ROOT / "configs").rglob("generated"))
    inventory = json.loads((ROOT / "configs" / "config_inventory.json").read_text(encoding="utf-8"))
    assert inventory["counts"]["files_under_configs"] == len(files)
    assert inventory["counts"]["files_under_configs"] < 99
    assert inventory["runtime_materialization"]["classification_run_configs"] == 381
    assert inventory["runtime_materialization"]["dense_run_configs"] == 108
    assert inventory["runtime_materialization"]["ablation_run_configs"] == 150


def test_experiment_schedule_is_fastest_to_slowest_and_excludes_ablations():
    schedule = yaml.safe_load((ROOT / "configs/run_order/experiments_fastest_to_slowest.yaml").read_text())
    rows = schedule["experiments"]
    assert len(rows) == 21
    assert [r["rank"] for r in rows] == list(range(1, 22))
    scores = [float(r["relative_cost_score"]) for r in rows]
    assert scores == sorted(scores)
    assert rows[0]["target"] == "binary_vit_drive"
    assert rows[-1]["target"] == "table_10"
    assert all("ablation" not in r["target"] for r in rows)

    with (ROOT / "configs/run_order/experiments_fastest_to_slowest.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [int(r["rank"]) for r in csv_rows] == list(range(1, 22))
    assert [r["target"] for r in csv_rows] == [r["target"] for r in rows]


def test_ablations_are_separated_into_three_nonoverlapping_categories():
    paths = {
        "core": ROOT / "configs/ablations/core_ablation.yaml",
        "needed": ROOT / "configs/ablations/needed_ablation.yaml",
        "reviewer_requested": ROOT / "configs/ablations/reviewer_requested_ablation.yaml",
    }
    expected = {"core": 6, "needed": 9, "reviewer_requested": 10}
    seen = set()
    for category, path in paths.items():
        manifest = yaml.safe_load(path.read_text())
        assert manifest["ablation_category"] == category
        first_target = next(iter(manifest["targets"].values()))
        names = list(first_target["variant_order"])
        assert len(names) == expected[category]
        assert not seen.intersection(names)
        seen.update(names)
    assert len(seen) == 25
    assert "final_o4_orth" in seen
    assert "final_o4_orth_reference" in seen
