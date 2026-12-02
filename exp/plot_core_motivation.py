"""Draw a vector motivation figure for DiSPAD; all examples are schematic.

The left panel illustrates normal-reference affinity gating, not measured
feature embeddings. The right panel uses identical patch-value multisets to
illustrate why center-minus-neighborhood features add structural evidence.
No ground truth, fitted features, or experimental results are fabricated.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


EXP = Path(__file__).resolve().parent
INK = "#17283D"
MUTED = "#586779"
BLUE = "#3776AC"
BLUE_LIGHT = "#DCEAF5"
ORANGE = "#D38A22"
RED = "#C4494F"
GREEN = "#278675"


def label(ax, x, y, text, size=21, color=INK, **kwargs):
    return ax.text(x, y, text, fontsize=size, color=color, va="center", **kwargs)


def arrow(ax, start, end, color=MUTED, linewidth=1.8, scale=17, **kwargs):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale,
                            linewidth=linewidth, color=color, **kwargs)
    ax.add_patch(patch)
    return patch


def feature_panel(fig, bounds, adapted):
    ax = fig.add_axes(bounds)
    ax.set(xlim=(0, 6.1), ylim=(-0.03, 1.9))
    ax.axis("off")
    ax.add_patch(Ellipse((1.83, 0.78), 2.62, 1.12, angle=0,
                         facecolor="#EAF2F9", edgecolor="#AEC7DB", linewidth=1.2))
    rng = np.random.default_rng(23)
    refs = rng.normal(size=(27, 2)) * [0.49, 0.19] + [1.83, 0.78]
    ax.scatter(*refs.T, s=45, c=BLUE, edgecolors="white", linewidths=0.7, zorder=3)
    original = np.array([3.36, 1.10])
    normal = np.array([2.55, 0.83]) if adapted else original
    defect = np.array([5.13, 1.10])
    if adapted:
        nearest = np.argsort(np.linalg.norm(refs - normal, axis=1))[:5]
        for idx in nearest:
            ax.plot([normal[0], refs[idx, 0]], [normal[1], refs[idx, 1]],
                    color=GREEN, alpha=0.6, linewidth=1.8, zorder=2)
        ax.scatter(*original, s=140, facecolors="none", edgecolors=ORANGE,
                   linewidths=1.5, linestyle="--", alpha=0.65, zorder=4)
        arrow(ax, original, normal, color=ORANGE, linewidth=2.4, scale=16,
              shrinkA=12, shrinkB=12, zorder=5)
        label(ax, 3.31, 1.58, "High affinity", size=18, color=GREEN, ha="center")
        label(ax, 5.13, 1.58, "Low affinity", size=18, color=RED, ha="center")
        label(ax, 2.55, 0.0, "Adapted", size=18, color=GREEN, ha="center")
        label(ax, 5.13, 0.0, "Weak / no update", size=16, color=MUTED, ha="center")
    else:
        label(ax, 3.36, 1.58, "Normal query", size=18, color=ORANGE, ha="center")
        label(ax, 5.13, 1.58, "Defect query", size=18, color=RED, ha="center")
        label(ax, 1.83, 0.0, "Normal references", size=18, color=BLUE, ha="center")
    ax.scatter(*normal, s=155, c=ORANGE, edgecolors="white", linewidths=1.3, zorder=6)
    ax.scatter(*defect, s=155, c=RED, marker="D", edgecolors="white", linewidths=1.3, zorder=6)
    return ax


def patch_grid(ax, values, x, y, size, marked=(), center_dot=False):
    height, width = values.shape
    cell = size / width
    for row in range(height):
        for col in range(width):
            ax.add_patch(Rectangle((x + col * cell, y + (height - row - 1) * cell),
                                   cell, cell,
                                   facecolor=BLUE_LIGHT if values[row, col] == 0 else "#E5B361",
                                   edgecolor="white", linewidth=1.3))
    ax.add_patch(Rectangle((x, y), size, cell * height, fill=False,
                           edgecolor="#A9B5C2", linewidth=1.0))
    for row, col in marked:
        ax.add_patch(Rectangle((x + col * cell + 0.012, y + (height - row - 1) * cell + 0.012),
                               cell - 0.024, cell - 0.024, fill=False,
                               edgecolor=RED, linewidth=1.6, zorder=5))
    if center_dot:
        row, col = height // 2, width // 2
        ax.scatter([x + (col + 0.5) * cell], [y + (height - row - 0.5) * cell],
                   s=28, c=INK, zorder=6)


def make_figure():
    fig = plt.figure(figsize=(14, 7.6), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set(xlim=(0, 14), ylim=(0, 7.6))
    canvas.axis("off")

    for x, color in ((0.12, BLUE), (7.16, GREEN)):
        canvas.add_patch(FancyBboxPatch((x, 0.65), 6.70, 6.75,
                                        boxstyle="round,pad=0.0,rounding_size=0.12",
                                        facecolor="#FAFBFD", edgecolor="#DCE3EB",
                                        linewidth=1.0, zorder=0))
        canvas.plot([x + 0.22, x + 6.48], [6.65, 6.65], color=color, linewidth=2.1)

    label(canvas, 0.42, 7.04, "(a) Normal-reference diffusion", size=25, weight="bold")
    label(canvas, 7.46, 7.04, "(b) Spatial-difference modeling", size=25, weight="bold")

    label(canvas, 0.46, 6.32, "Normal appearance varies", size=22, weight="bold")
    feature_panel(fig, [0.033, 0.550, 0.455, 0.228], adapted=False)

    arrow(canvas, (3.47, 4.05), (3.47, 3.62), color=BLUE, scale=23, linewidth=2.3)
    label(canvas, 3.47, 3.36, "Adapt by normal-reference affinity", size=21,
          weight="bold", ha="center", color=BLUE)
    feature_panel(fig, [0.033, 0.176, 0.455, 0.228], adapted=True)
    label(canvas, 3.47, 1.03, "Selective feature adaptation", size=21,
          ha="center", color=BLUE)

    label(canvas, 7.50, 6.32, "Local structure matters", size=22, weight="bold")
    normal = np.zeros((5, 6), dtype=int)
    normal[:, :3] = 1
    changed = normal.copy()
    changed[2, 1], changed[2, 4] = changed[2, 4], changed[2, 1]
    assert np.array_equal(np.sort(normal.ravel()), np.sort(changed.ravel()))
    patch_grid(canvas, normal, 8.095, 4.75, 1.65)
    patch_grid(canvas, changed, 11.065, 4.75, 1.65, marked=((2, 1), (2, 4)))
    label(canvas, 8.92, 4.49, "Normal layout", size=20, ha="center")
    label(canvas, 11.89, 4.49, "Disrupted layout", size=20, ha="center")
    label(canvas, 10.40, 4.08, "Same patch values, different layout", size=20,
          ha="center", color=MUTED)
    arrow(canvas, (10.40, 3.82), (10.40, 3.40), color=GREEN, scale=23, linewidth=2.3)
    label(canvas, 10.40, 3.12, "Compare each patch with its neighbors", size=21,
          weight="bold", ha="center", color=GREEN)

    local_normal = normal[1:4, 3:6]
    local_changed = changed[1:4, :3]
    patch_grid(canvas, local_normal, 8.27, 1.68, 1.07, center_dot=True)
    patch_grid(canvas, local_changed, 11.27, 1.68, 1.07, marked=((1, 1),), center_dot=True)
    label(canvas, 8.81, 1.44, "Consistent context", size=18, ha="center")
    label(canvas, 11.81, 1.44, "Context mismatch", size=18, ha="center")
    label(canvas, 10.40, 2.48, "Same\ncenter", size=17, ha="center", color=MUTED,
          linespacing=1.05)
    label(canvas, 10.40, 1.92, "Different\ncontext", size=17, ha="center", color=GREEN,
          linespacing=1.05)
    label(canvas, 10.40, 1.03,
          r"$\mathbf{d}_i = \mathbf{z}_i - \mathrm{mean}_{j\in\mathcal{N}(i)}\,\mathbf{z}_j$",
          size=22, ha="center", color=GREEN)

    label(canvas, 7.0, 0.25, "Conceptual illustration of feature adaptation and local structural evidence",
          size=17, ha="center", color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXP / "core_motivation")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "mathtext.fontset": "dejavusans"}):
        fig = make_figure()
        for extension in ("pdf", "svg", "png"):
            output = args.output_dir / f"core_motivation.{extension}"
            fig.savefig(output, dpi=240, bbox_inches="tight", pad_inches=0.02,
                        facecolor="white")
            print(f"Saved {output.resolve()}")
        plt.close(fig)


if __name__ == "__main__":
    main()
