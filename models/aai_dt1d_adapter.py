"""AAI-DT1D: alternating-axis, exact-identity initialized DT1D.

This module intentionally reuses the *same* structured kernel family as the
canonical :class:`models.dt1d_adapter.DT1DAdapter`.  The new proposal changes
only two things at the network level:

1. Each insertion site enables one axial direction (H or W), with the caller
   alternating the direction through network depth.
2. The spatial kernel starts at zero while the learned residual gate starts at
   a non-small value (default 1.0).  Consequently the initial mapping is
   *exactly* the pretrained identity, while spatial-kernel gradients are not
   attenuated by a 0.01 residual gate.

The original DT1D implementation is not modified.  Use ``--tuning_method dt``
for the old proposal and ``--tuning_method aai_dt`` for AAI-DT1D.
"""
from __future__ import annotations

import torch

from .dt1d_adapter import DT1DAdapter


class AAIDT1DAdapter(DT1DAdapter):
    """One-axis DT1D adapter with exact-identity spatial initialization.

    All kernel mathematics (group-shared symmetric base, fixed zero-mean
    channel contrast, normalized radius-4 detail atom, L1 projection and
    residual gating) are inherited unchanged from ``DT1DAdapter``.

    The network builder is responsible for alternating ``axis='h'`` and
    ``axis='w'`` across insertion sites.
    """

    method_name = "AAI-DT1D"
    proposal_name = "Alternating-Axis Exact-Identity DT1D"

    def __init__(self, C: int, *, axis: str, gate_init: float = 1.0, **kwargs) -> None:
        if axis not in {"h", "w"}:
            raise ValueError(f"AAIDT1DAdapter requires one axis ('h' or 'w'), got {axis!r}")
        super().__init__(C=C, axis=axis, gate_init=gate_init, **kwargs)

        # Exact-identity initialization:
        #   T_theta(x) = 0  when beta = eta = 0,
        #   y = x + gamma * T_theta(x) = x exactly.
        # Keep gamma learnable and non-small so d y / d theta is not suppressed.
        with torch.no_grad():
            self.quotient_beta.zero_()
            self.detail_eta.zero_()

        self.implementation = "aai_dt1d_exact_identity"
        self.is_aai_dt1d_adapter = True

    @property
    def starts_exact_identity(self) -> bool:
        return True
