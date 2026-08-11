from __future__ import annotations

import pytest
import torch

from models.dt1d_adapter import DT1DAdapter


def make_model(**kwargs):
    options = dict(
        C=16,
        axis="hw",
        alpha_group=16,
        gate_init=0.01,
        padding_mode="replicate",
        detail_basis="orth",
        detail_components="offset4",
    )
    options.update(kwargs)
    return DT1DAdapter(**options)


def test_final_dt1d_shape_backward_and_parameterization():
    model = make_model().train()
    x = torch.randn(2, 16, 19, 23, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model.convolution_calls_per_forward == 2
    assert model.proposal_name == "HOSQ-Lite-C1-O4-Orth"
    assert model.quotient_offsets == (0, 1, 2, 4, 8)


def test_identity_safe_gate_initialization():
    model = make_model(gate_init=0.0)
    x = torch.randn(2, 16, 11, 13)
    assert torch.allclose(model(x), x, atol=1e-7)


def test_orthogonal_zero_dc_atoms_and_group_contrast():
    model = make_model()
    atoms = model.spectral_atoms.double()
    gram = atoms @ atoms.T
    assert torch.allclose(gram, torch.eye(2, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(atoms.sum(dim=1), torch.zeros(2, dtype=torch.float64), atol=1e-6)
    for start in range(0, model.C, model.alpha_group):
        chunk = model.channel_contrast[start : start + model.alpha_group]
        assert abs(float(chunk.sum())) < 1e-6


def test_joint_l1_projection_caps_kernel_coefficient_mass():
    model = make_model()
    with torch.no_grad():
        model.quotient_beta.normal_(0, 2)
        model.detail_eta.normal_(0, 2)
    kernels = model.build_kernels(torch.device("cpu"), torch.float32)
    joint = kernels.squeeze(2).abs().sum(dim=-1).sum(dim=0)
    assert torch.all(joint <= 1.000001)


def test_projection_can_be_disabled_for_ablation():
    model = make_model(project_l1=False)
    with torch.no_grad():
        model.quotient_beta.fill_(2.0)
        model.detail_eta.fill_(1.0)
    kernels = model.build_kernels(torch.device("cpu"), torch.float32)
    joint = kernels.squeeze(2).abs().sum(dim=-1).sum(dim=0)
    assert torch.any(joint > 1.0)


@pytest.mark.parametrize("components,n_detail", [("none", 0), ("offset4", 1), ("offset8", 1), ("both", 2)])
def test_detail_component_switch(components, n_detail):
    model = make_model(detail_components=components)
    assert model.detail_eta.shape[-1] == n_detail


def test_active_offset_ablation():
    model = make_model(active_offsets="1,2")
    assert model.quotient_offsets == (0, 1, 2)
    kernel = model.build_kernels(torch.device("cpu"), torch.float32)
    # Coarse coefficients cannot directly populate offsets 4 and 8 in this ablation.
    with torch.no_grad():
        model.detail_eta.zero_()
    kernel = model.build_kernels(torch.device("cpu"), torch.float32)
    assert torch.count_nonzero(kernel[..., 0]).item() == 0
    assert torch.count_nonzero(kernel[..., 4]).item() == 0


def test_cached_and_uncached_outputs_match():
    model = make_model(cache_kernel=True).eval()
    x = torch.randn(2, 16, 17, 17)
    uncached = model(x)
    model.prepare_for_inference(x.device, x.dtype)
    cached = model(x)
    assert torch.allclose(uncached, cached, atol=1e-7)
    model.train()
    assert model._cached_kernels.numel() == 0


def test_loading_state_dict_invalidates_inference_cache():
    model = make_model(cache_kernel=True).eval()
    model.prepare_for_inference()
    assert model._cached_kernels.numel() > 0
    state = model.state_dict()
    with torch.no_grad():
        state["quotient_beta"] = state["quotient_beta"] + 0.25
    model.load_state_dict(state)
    assert model._cached_kernels.numel() == 0



def test_partial_channel_groups_keep_valid_zero_mean_unit_norm_contrast():
    for channels in (24, 40):
        model = DT1DAdapter(C=channels, alpha_group=16, contrast_split=8)
        assert model.valid_contrast_group.tolist() == [1.0] * model.num_alpha_groups
        start = 0
        for group in range(model.num_alpha_groups):
            n = min(model.alpha_group, channels - start)
            values = model.channel_contrast[start:start+n]
            assert abs(values.sum().item()) < 1e-6
            assert abs(values.norm().item() - 1.0) < 1e-6
            start += n
