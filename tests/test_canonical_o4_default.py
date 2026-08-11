from __future__ import annotations

from dense_main import build_parser as build_dense_parser
from main import get_args_parser
from models.dt1d_adapter import DT1DAdapter


def test_dt1d_constructor_defaults_to_orthogonal_offset4_without_pointwise():
    model = DT1DAdapter(C=16)
    assert model.proposal_name == "HOSQ-Lite-C1-O4-Orth"
    assert model.detail_basis == "orth"
    assert model.detail_components == "offset4"
    assert model.detail_component_indices.tolist() == [0]
    assert model.detail_eta.shape[-1] == 1
    assert model.alpha_group == 16
    assert model.axis == "hw"
    assert model.active_offsets == (1, 2, 4, 8)
    assert model.project_l1 is True
    assert model.use_pointwise is False


def test_classification_cli_defaults_to_canonical_o4_proposal():
    args = get_args_parser().parse_args([])
    assert args.tuning_method == "dt"
    assert args.dt_detail_basis == "orth"
    assert args.dt_detail_components == "offset4"
    assert args.dt_alpha_group == 16
    assert args.dt_active_offsets == "1,2,4,8"
    assert args.dt_project_l1 is True
    assert args.dt_use_pointwise is False


def test_dense_cli_defaults_to_canonical_o4_proposal():
    args = build_dense_parser().parse_args([
        "--task", "binary_segmentation",
        "--pipeline", "deeplab_mobilenet_v3",
        "--dataset", "fake_binary",
    ])
    assert args.tuning_method == "dt"
    assert args.dt_detail_basis == "orth"
    assert args.dt_detail_components == "offset4"
    assert args.dt_alpha_group == 16
    assert args.dt_active_offsets == "1,2,4,8"
    assert args.dt_project_l1 is True
    assert args.dt_use_pointwise is False
