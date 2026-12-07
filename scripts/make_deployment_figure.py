"""Render the deployment architecture diagram used in the report.

    python scripts/make_deployment_figure.py
    -> reports/deployment/deploy_architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "deployment" / "deploy_architecture.png"

NAVY = "#0B1F3A"
PINK = "#E85D9E"
INK = "#1F2937"
MUTED = "#5B6472"
BORDER = "#CBD5E1"
ARROW = "#94A3B8"


def box(ax, y, height, title, subtitle):
    x, width = 11.0, 78.0
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0,rounding_size=1.1",
            facecolor="white",
            edgecolor=BORDER,
            linewidth=0.9,
        )
    )
    ax.text(
        x + 4.0, y + height * 0.63, title,
        fontsize=11, color=NAVY, weight="bold", va="center", ha="left",
    )
    ax.text(
        x + 4.0, y + height * 0.27, subtitle,
        fontsize=8.4, color=MUTED, va="center", ha="left",
    )


def arrow(ax, y0, y1):
    ax.add_patch(
        FancyArrowPatch(
            (50, y0), (50, y1),
            arrowstyle="-|>", mutation_scale=10,
            linewidth=0.9, color=ARROW,
            shrinkA=0, shrinkB=0,
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.7), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(14.2, 97.5)
    ax.axis("off")

    box(ax, 84.0, 12.0, "Browser",
        "Empat tab: Task 1 · Task 2 · Perbandingan · Tentang")
    arrow(ax, 84.0, 78.0)

    box(ax, 66.0, 12.0, "API · FastAPI + Uvicorn",
        "16 endpoint: metadata, aset, ranking, klasifikasi, evaluasi")
    arrow(ax, 66.0, 60.0)

    box(ax, 48.0, 12.0, "Inferensi",
        "DemoStore · Task1Engine · Task2Engine")
    arrow(ax, 48.0, 42.0)

    box(ax, 30.0, 12.0, "Model dan artefak",
        "8 checkpoint (20,9 MB) · bundel demo (72,1 MB)")

    ax.plot([11, 89], [22.0, 22.0], color=BORDER, linewidth=0.6)
    ax.text(
        50, 16.5,
        "CPU-only · offline · PyTorch 2.15.0+cpu · 16 thread",
        fontsize=7.8, color=MUTED, ha="center", va="center",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
