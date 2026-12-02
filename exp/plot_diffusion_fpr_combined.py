"""Plot per-category FPR changes at 90% defect recall for MVTec-AD and VisA."""

import argparse
import csv
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from plot_diffusion_fpr import plot_category_changes


EXP = Path(__file__).resolve().parent


def read_changes(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    changes = [(float(row["delta_fpr_pp"]), row["category"]) for row in rows
               if float(row["target_recall_pct"]) == 90 and row["category"] != "Macro average"]
    if not changes:
        raise ValueError(f"No per-category results at 90% recall in {path}")
    if len({category for _, category in changes}) != len(changes):
        raise ValueError(f"Repeated categories at 90% recall in {path}")
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mvtec-summary", type=Path,
                        default=EXP / "diffusion_fpr" / "diffusion_fpr.csv")
    parser.add_argument("--visa-summary", type=Path,
                        default=EXP / "diffusion_fpr_visa" / "diffusion_fpr.csv")
    parser.add_argument("--output-dir", type=Path, default=EXP / "diffusion_fpr_combined")
    args = parser.parse_args()

    fig = Figure(figsize=(11.4, 6.8), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True)
    for ax, title, path in zip(axes, ("MVTec-AD", "VisA"),
                               (args.mvtec_summary, args.visa_summary)):
        plot_category_changes(ax, read_changes(path))
        ax.set_title(title, fontsize=26, pad=10)
        ax.tick_params(axis="y", labelsize=22)
        ax.tick_params(axis="x", labelsize=20)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            output = args.output_dir / f"diffusion_fpr_combined.{ext}"
            fig.savefig(output, dpi=230, bbox_inches="tight", pad_inches=0.04)
            print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
