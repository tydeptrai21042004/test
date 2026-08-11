#!/usr/bin/env python3
"""Generate the deterministic spectral illustration for DT1D/HOSQ-Lite-C1-O4-Orth."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def coarse_response(omega: np.ndarray, beta=(0.20, 0.16, 0.12, 0.08, 0.04)) -> np.ndarray:
    offsets = (1, 2, 4, 8)
    response = np.full_like(omega, beta[0], dtype=float)
    for coefficient, offset in zip(beta[1:], offsets):
        response += 2.0 * coefficient * np.cos(offset * omega)
    return response


def psi_response(omega: np.ndarray, offset: int) -> np.ndarray:
    # Fourier response of delta_-r + delta_r - 2 delta_0.
    return 2.0 * np.cos(offset * omega) - 2.0


def orthogonal_details(omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    psi4 = psi_response(omega, 4)
    psi8 = psi_response(omega, 8)
    # The same Gram-Schmidt construction used by models/dt1d_adapter.py.
    grid = np.zeros((2, 17), dtype=float)
    grid[0, 4] = grid[0, 12] = 1.0
    grid[0, 8] = -2.0
    grid[1, 0] = grid[1, 16] = 1.0
    grid[1, 8] = -2.0
    q4 = grid[0] / np.linalg.norm(grid[0])
    q8_raw = grid[1] - np.dot(grid[1], q4) * q4
    q8 = q8_raw / np.linalg.norm(q8_raw)
    # Transform the discrete atoms directly for exact consistency.
    locations = np.arange(-8, 9)
    response4 = np.sum(q4[:, None] * np.exp(-1j * locations[:, None] * omega[None, :]), axis=0).real
    response8 = np.sum(q8[:, None] * np.exp(-1j * locations[:, None] * omega[None, :]), axis=0).real
    return response4, response8


def normalize(values: np.ndarray) -> np.ndarray:
    maximum = np.max(np.abs(values))
    return values / maximum if maximum else values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "cnn_paper_three_seed" / "figures" / "figure_02_dt1d_spectral.png",
    )
    args = parser.parse_args()
    omega = np.linspace(-np.pi, np.pi, 1200)
    detail4, _detail8_ablation = orthogonal_details(omega)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(omega, normalize(coarse_response(omega)), label="Group-shared coarse response")
    axes[0].axhline(0.0, linewidth=0.8)
    axes[0].set_title("Fused symmetric coarse kernel")
    axes[0].set_ylabel("Normalized response")

    axes[1].plot(omega, normalize(detail4), label="Canonical orthogonal detail q₄")
    axes[1].axhline(0.0, linewidth=0.8)
    axes[1].set_title("Canonical zero-DC offset-4 detail response")

    for axis in axes:
        axis.set_xlabel("Frequency ω")
        axis.set_xticks(
            [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
            ["−π", "−π/2", "0", "π/2", "π"],
        )
        axis.grid(True, alpha=0.25)
        axis.legend()

    fig.suptitle("DT1D-Adapter (HOSQ-Lite-C1-O4-Orth) spectral coordinates", fontsize=13)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
