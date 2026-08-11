import torch
import torch.nn as nn

from models.aai_dt1d_adapter import AAIDT1DAdapter
from models.dt1d_adapter import DT1DAdapter


def test_old_dt1d_default_is_preserved():
    m = DT1DAdapter(64)
    assert m.axis == "hw"
    assert abs(m.gate.item() - 0.01) < 1e-7
    # Canonical old initialization remains identity-like spatial response.
    assert torch.allclose(m.quotient_beta[..., 0], torch.full_like(m.quotient_beta[..., 0], 0.5))


def test_aai_starts_exact_identity():
    torch.manual_seed(0)
    m = AAIDT1DAdapter(32, axis="h", gate_init=1.0, project_l1=True)
    x = torch.randn(2, 32, 11, 13)
    m.train()
    y = m(x)
    assert torch.equal(y, x)
    assert torch.count_nonzero(m.quotient_beta) == 0
    assert torch.count_nonzero(m.detail_eta) == 0
    assert m.gate.item() == 1.0


def test_aai_spatial_parameters_receive_gradient_at_exact_identity():
    torch.manual_seed(1)
    m = AAIDT1DAdapter(16, axis="w", gate_init=1.0, project_l1=True)
    x = torch.randn(2, 16, 9, 9)
    target = torch.randn_like(x)
    loss = (m(x) - target).square().mean()
    loss.backward()
    assert m.quotient_beta.grad is not None
    assert torch.isfinite(m.quotient_beta.grad).all()
    assert m.quotient_beta.grad.norm().item() > 0


def test_aai_one_axis_has_fewer_parameters_than_old_hw():
    old = DT1DAdapter(64, axis="hw")
    new = AAIDT1DAdapter(64, axis="h")
    p_old = sum(p.numel() for p in old.parameters())
    p_new = sum(p.numel() for p in new.parameters())
    assert p_new < p_old
    assert old.convolution_calls_per_forward == 2
    assert new.convolution_calls_per_forward == 1


def test_aai_eval_kernel_cache_is_numerically_identical():
    torch.manual_seed(2)
    m = AAIDT1DAdapter(16, axis="h", cache_kernel=True)
    with torch.no_grad():
        m.quotient_beta.normal_(0, 0.05)
        m.detail_eta.normal_(0, 0.05)
    x = torch.randn(2, 16, 12, 12)
    m.eval()
    y1 = m(x)
    assert m._cached_kernels.numel() > 0
    y2 = m(x)
    assert torch.allclose(y1, y2, atol=0, rtol=0)


def test_resnet18_aai_schedule_exact_identity_and_parameter_count():
    from torchvision.models import resnet18
    import main as training

    torch.manual_seed(3)
    reference = resnet18(weights=None).eval()
    candidate = resnet18(weights=None).eval()
    candidate.load_state_dict(reference.state_dict())

    args = training.get_args_parser().parse_args([])
    args.tuning_method = "aai_dt"
    args.backbone = "resnet18"
    args.aai_start_axis = "h"
    args.aai_gate_init = 1.0
    args.aai_cache_kernel = True
    candidate, _ = training._add_adapters(candidate, args)
    candidate.eval()

    adapters = [m for m in candidate.modules() if getattr(m, "is_aai_dt1d_adapter", False)]
    assert len(adapters) == 8
    assert [m.axis for m in adapters] == ["h", "w", "h", "w", "h", "w", "h", "w"]
    assert [m.aai_attachment_index for m in adapters] == list(range(8))

    aai_params = sum(sum(p.numel() for p in m.parameters()) for m in adapters)
    assert aai_params == 728

    old = resnet18(weights=None)
    old.load_state_dict(reference.state_dict())
    old_args = training.get_args_parser().parse_args([])
    old_args.tuning_method = "dt"
    old_args.dt_axis = "hw"
    old, _ = training._add_adapters(old, old_args)
    old_adapters = [m for m in old.modules() if getattr(m, "is_dt1d_adapter", False)]
    old_params = sum(sum(p.numel() for p in m.parameters()) for m in old_adapters)
    assert old_params == 1448

    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        y_ref = reference(x)
        y_aai = candidate(x)
    assert torch.equal(y_ref, y_aai)
