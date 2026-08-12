from __future__ import annotations

import math

import pytest
import torch

from models.dt1d_adapter import DT1DAdapter
from models.whc_compact_dt1d_adapter import WHCCompactDT1DAdapter


def test_final_defaults_match_proposal():
    m = WHCCompactDT1DAdapter(64)
    assert m.axis == "hw"
    assert m.active_offsets == (1, 2, 4)
    assert m.detail_components == "offset4"
    assert m.project_l1 is True
    assert m.whc_p == 1
    assert m.whc_lambda_mode == "learned"
    assert m.whc_lambda_scope == "block"
    assert m.whc_shift_normalization == "mean"
    assert m.base_kernel_size == 9
    assert m.effective_kernel_size == 11
    assert m.convolution_calls_per_forward == 2
    assert m.whc_theta.numel() == 1
    assert torch.allclose(m.whc_lambda(torch.device("cpu"), torch.float32), torch.zeros(2))


def test_parameter_count_c64_final_is_42():
    m = WHCCompactDT1DAdapter(64)
    b = m.parameter_count_breakdown()
    assert b["coarse_quotient"] == 32
    assert b["orthogonal_detail"] == 8
    assert b["learned_gate"] == 1
    assert b["whc_weight"] == 1
    assert b["total"] == 42


def test_initial_mapping_matches_r124_l1_dt1d():
    torch.manual_seed(0)
    x = torch.randn(2, 64, 13, 15)
    baseline = DT1DAdapter(
        64,
        axis="hw",
        alpha_group=16,
        active_offsets="1,2,4",
        detail_components="offset4",
        gate_init=0.01,
        project_l1=True,
    )
    whc = WHCCompactDT1DAdapter(64)
    y0 = baseline(x)
    y1 = whc(x)
    assert torch.allclose(y0, y1, atol=2e-6, rtol=2e-6)


def test_default_joint_l1_projection_bound():
    m = WHCCompactDT1DAdapter(24)
    with torch.no_grad():
        m.quotient_beta.normal_(0, 3)
        m.detail_eta.normal_(0, 3)
        m.whc_theta.fill_(1.5)
    k = m.build_kernels(torch.device("cpu"), torch.float32)
    joint = k.abs().sum(dim=-1).sum(dim=0).squeeze(-1)
    assert float(joint.max().detach()) <= 1.000001


def test_without_projection_ablation_can_exceed_one():
    m = WHCCompactDT1DAdapter(16, project_l1=False)
    with torch.no_grad():
        m.quotient_beta.fill_(2.0)
    k = m.build_kernels(torch.device("cpu"), torch.float32)
    joint = k.abs().sum(dim=-1).sum(dim=0).squeeze(-1)
    assert float(joint.max().detach()) > 1.0


def test_lambda_has_nonzero_gradient_at_zero_initialization():
    torch.manual_seed(2)
    m = WHCCompactDT1DAdapter(16, gate_init=0.01)
    x = torch.randn(2, 16, 11, 13)
    target = torch.randn_like(x)
    loss = torch.mean((m(x) - target) ** 2)
    loss.backward()
    assert m.whc_theta.grad is not None
    assert torch.isfinite(m.whc_theta.grad).all()
    assert float(m.whc_theta.grad.abs().sum()) > 0.0


def test_fixed_lambda_matches_explicit_shift_mix_without_projection():
    torch.manual_seed(3)
    lam = 0.25
    m = WHCCompactDT1DAdapter(
        8,
        axis="h",
        alpha_group=8,
        project_l1=False,
        whc_lambda_mode="fixed",
        whc_lambda_init=lam,
        whc_lambda_max=0.5,
        whc_p=1,
    )
    with torch.no_grad():
        m.quotient_beta.normal_(0, 0.2)
        m.detail_eta.normal_(0, 0.1)
    full = DT1DAdapter.build_kernels(m, torch.device("cpu"), torch.float32, project=False).squeeze(2)
    base = full[..., 4:13]
    centered = torch.nn.functional.pad(base, (1, 1))
    weighted = base.new_zeros(*base.shape[:-1], 11)
    weighted[..., :9] += base
    weighted[..., 2:11] += base
    weighted *= 0.5
    expected = ((1.0 - lam) * centered + lam * weighted).unsqueeze(2)
    actual = m.build_kernels(torch.device("cpu"), torch.float32)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("p,expected_k", [(1, 11), (2, 13), (4, 17)])
def test_p_ablation_kernel_sizes(p, expected_k):
    m = WHCCompactDT1DAdapter(16, whc_p=p)
    assert m.effective_kernel_size == expected_k
    k = m.build_kernels(torch.device("cpu"), torch.float32)
    assert k.shape[-1] == expected_k


def test_weight_off_ablation_is_k9_and_has_no_weight_parameter():
    m = WHCCompactDT1DAdapter(16, whc_lambda_mode="off")
    assert m.effective_kernel_size == 9
    assert not hasattr(m, "whc_theta")
    assert m.parameter_count_breakdown()["whc_weight"] == 0


def test_axiswise_lambda_has_two_parameters_for_hw():
    m = WHCCompactDT1DAdapter(16, whc_lambda_scope="axis")
    assert m.whc_theta.numel() == 2


def test_paper_shift_sum_is_distinct_from_mean_when_projection_off():
    kwargs = dict(
        C=8,
        axis="h",
        alpha_group=8,
        project_l1=False,
        whc_lambda_mode="fixed",
        whc_lambda_init=0.25,
    )
    mean = WHCCompactDT1DAdapter(**kwargs, whc_shift_normalization="mean")
    paper = WHCCompactDT1DAdapter(**kwargs, whc_shift_normalization="paper")
    paper.load_state_dict(mean.state_dict(), strict=False)
    km = mean.build_kernels(torch.device("cpu"), torch.float32)
    kp = paper.build_kernels(torch.device("cpu"), torch.float32)
    assert not torch.allclose(km, kp)


def test_cache_roundtrip_matches_uncached():
    torch.manual_seed(4)
    m = WHCCompactDT1DAdapter(16, cache_kernel=True)
    x = torch.randn(2, 16, 9, 10)
    m.eval()
    y1 = m(x)
    assert m._cached_kernels.numel() > 0
    y2 = m(x)
    assert torch.allclose(y1, y2, atol=1e-7, rtol=1e-7)
    m.train()
    assert m._cached_kernels.numel() == 0


def test_invalid_lambda_and_p_are_rejected():
    with pytest.raises(ValueError):
        WHCCompactDT1DAdapter(16, whc_p=0)
    with pytest.raises(ValueError):
        WHCCompactDT1DAdapter(16, whc_lambda_max=0.0)
    with pytest.raises(ValueError):
        WHCCompactDT1DAdapter(16, whc_lambda_init=0.6, whc_lambda_max=0.5)
