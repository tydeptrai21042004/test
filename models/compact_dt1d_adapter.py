"""Compact-DT1D: table-supported efficiency variant of canonical DT1D.

This proposal changes exactly two structural choices relative to the canonical
DT1D-Adapter:

1. remove the radius-8 shared-kernel coefficient, so the active shared support
   is {1, 2, 4}; and
2. disable the hard joint H/W L1 projection.

Everything else is preserved: both H/W axes, group-shared symmetric base
kernel, normalized radius-4 channel correction, learned residual gate with the
canonical 0.01 initialization, no pointwise mixing, and the same frozen-backbone
insertion rule.

Because no active term lies outside radius 4, the 17-tap representation has
zero coefficients at positions +/-5..+/-8.  This class therefore executes the
exact same operator with a cropped 9-tap fused kernel rather than carrying the
structurally-zero outer taps through F.conv2d.
"""
from __future__ import annotations

from typing import Dict

import torch

from .dt1d_adapter import DT1DAdapter


class CompactDT1DAdapter(DT1DAdapter):
    """Compact DT1D with {1,2,4} support and no hard joint-L1 projection.

    The public constructor intentionally exposes the canonical non-structural
    settings while fixing the two proposal-defining changes.  ``detail_basis``
    and ``detail_components`` are retained for compatibility, but the compact
    proposal only supports the radius-4 detail component (or ``none`` for
    controlled diagnostics) because any radius-8 detail term would invalidate
    the exact 9-tap execution.
    """

    method_name = "Compact-DT1D"
    proposal_name = "Compact-DT1D-R124-NoProj"
    effective_kernel_size = 9
    fixed_active_offsets = (1, 2, 4)

    def __init__(
        self,
        C: int,
        *,
        axis: str = "hw",
        alpha_group: int = 16,
        residual_scale: float = 1.0,
        gate_init: float = 0.01,
        gate_mode: str = "learned",
        padding_mode: str = "replicate",
        contrast_split: int = 8,
        detail_basis: str = "orth",
        detail_components: str = "offset4",
        use_pointwise: bool = False,
        pointwise_ratio: int = 32,
        pointwise_groups: int = 4,
        use_bn: bool = False,
        cache_kernel: bool = False,
    ) -> None:
        detail_components = str(detail_components).lower()
        if detail_components not in {"offset4", "none"}:
            raise ValueError(
                "Compact-DT1D supports detail_components='offset4' (proposal) "
                "or 'none' (diagnostic) only; radius-8 detail terms are not "
                "compatible with exact 9-tap execution."
            )

        super().__init__(
            C=C,
            axis=axis,
            alpha_group=alpha_group,
            residual_scale=residual_scale,
            gate_init=gate_init,
            gate_mode=gate_mode,
            padding_mode=padding_mode,
            contrast_split=contrast_split,
            detail_basis=detail_basis,
            detail_components=detail_components,
            active_offsets=self.fixed_active_offsets,
            use_pointwise=use_pointwise,
            pointwise_ratio=pointwise_ratio,
            pointwise_groups=pointwise_groups,
            use_bn=use_bn,
            cache_kernel=cache_kernel,
            project_l1=False,
        )
        self.implementation = "compact_dt1d_r124_no_projection_k9"
        self.is_compact_dt1d_adapter = True

    def build_full17_kernels(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the mathematically equivalent 17-tap zero-padded kernels.

        This helper is useful for verification against the canonical DT1D
        implementation.  Projection is forced off, matching Compact-DT1D.
        """
        return super().build_kernels(device, dtype, project=False)

    def build_kernels(
        self,
        device: torch.device,
        dtype: torch.dtype,
        *,
        project: bool | None = None,
    ) -> torch.Tensor:
        """Build exact cropped kernels with shape ``(num_axes,C,1,9)``.

        ``project`` is accepted only for API compatibility.  Passing True is an
        error because removal of the hard joint-L1 projection is a defining
        part of this proposal.
        """
        if project is True:
            raise ValueError("Compact-DT1D fixes project_l1=False by design")
        full = super().build_kernels(device, dtype, project=False)
        # Full kernel center is index 8; radius 4 occupies indices 4..12.
        cropped = full[..., 4:13]
        if cropped.shape[-1] != self.effective_kernel_size:
            raise RuntimeError(f"Unexpected compact kernel shape: {tuple(cropped.shape)}")
        return cropped

    def parameter_count_breakdown(self) -> Dict[str, int]:
        result = super().parameter_count_breakdown()
        result["effective_kernel_size"] = self.effective_kernel_size
        return result

    def extra_repr(self) -> str:
        return (
            f"C={self.C}, axis={self.axis}, group={self.alpha_group}, "
            "offsets=(1, 2, 4), kernel=9, project_l1=False, "
            f"basis={self.detail_basis}, components={self.detail_components}, "
            f"gate_mode={self.gate_mode}, pointwise={self.use_pointwise}, "
            f"padding={self.padding_mode}"
        )


__all__ = ["CompactDT1DAdapter"]
