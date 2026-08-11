#!/usr/bin/env python3
"""Generate the revised DT1D/HOSQ-Lite-C1-O4-Orth architecture figure."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def box(ax, x, y, w, h, text, fontsize=9):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fill=False, linewidth=1.2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=12, linewidth=1.1))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "cnn_paper_three_seed" / "figures" / "figure_03_dt1d_architecture.png",
    )
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    box(ax, 0.25, 2.6, 1.55, 1.0, "Frozen visual\nbackbone block")
    box(ax, 2.15, 2.6, 1.45, 1.0, "Feature map\nB×C×H×W")
    box(ax, 4.05, 4.35, 2.2, 0.9, "Group-shared coarse kernel\n0, ±1, ±2, ±4, ±8")
    box(ax, 4.05, 3.05, 2.2, 0.9, "Zero-mean channel contrast\nGroup-16")
    box(ax, 4.05, 1.75, 2.2, 0.9, "Orthogonal zero-DC detail\nq₄ (offset 4)")
    box(ax, 6.75, 3.05, 1.95, 1.0, "Fuse and joint\nL1 projection")
    box(ax, 9.15, 4.0, 1.65, 0.9, "17×1 depthwise\nheight filter")
    box(ax, 9.15, 2.25, 1.65, 0.9, "1×17 depthwise\nwidth filter")
    box(ax, 11.2, 3.05, 0.75, 1.0, "Σ")
    box(ax, 12.25, 3.05, 0.95, 1.0, "γ + skip")

    arrow(ax, 1.8, 3.1, 2.15, 3.1)
    arrow(ax, 3.6, 3.1, 4.05, 4.75)
    arrow(ax, 3.6, 3.1, 4.05, 3.5)
    arrow(ax, 3.6, 3.1, 4.05, 2.2)
    arrow(ax, 6.25, 4.75, 6.75, 3.65)
    arrow(ax, 6.25, 3.5, 6.75, 3.55)
    arrow(ax, 6.25, 2.2, 6.75, 3.35)
    arrow(ax, 8.7, 3.55, 9.15, 4.45)
    arrow(ax, 8.7, 3.45, 9.15, 2.7)
    arrow(ax, 10.8, 4.45, 11.2, 3.65)
    arrow(ax, 10.8, 2.7, 11.2, 3.45)
    arrow(ax, 11.95, 3.55, 12.25, 3.55)

    ax.plot([2.9, 2.9, 12.7], [2.6, 0.65, 0.65], linestyle="--", linewidth=1.0)
    arrow(ax, 12.7, 0.65, 12.7, 3.05)
    ax.text(6.75, 5.85, "DT1D-Adapter: HOSQ-Lite-C1-O4-Orth", ha="center", fontsize=14, fontweight="bold")
    ax.text(6.75, 0.2, "Two fused axial convolutions per adapter; no multi-branch routing at inference", ha="center", fontsize=10)

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
