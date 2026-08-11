from pathlib import Path
import pytest
from tools.validate_all_configs import (
    validate_config_tree, validate_classification, validate_dense,
    validate_ablation_coverage, validate_experiment_order,
)

ROOT = Path(__file__).resolve().parents[1]


def test_compact_manifests_materialize_complete_three_seed_plans():
    if not (ROOT / "configs").exists():
        pytest.skip("configs/ omitted")
    tree = validate_config_tree()
    classification = validate_classification()
    dense = validate_dense()
    ablations = validate_ablation_coverage()
    order = validate_experiment_order()
    assert tree["file_count"] < 99
    assert classification["materialized_run_configs"] == 381
    assert classification["run_groups"] == 127
    assert dense["materialized_run_configs"] == 108
    assert dense["run_groups"] == 36
    assert ablations["runtime_run_configs"] == 150
    assert ablations["unique_variants"] == 25
    assert order["experiment_count"] == 21
