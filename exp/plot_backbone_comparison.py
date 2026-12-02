"""Plot four 2-shot metrics by backbone for MVTec AD and VisA."""

import argparse
import re
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from plot_diffusion_sensitivity import DATASETS, EXP_DIR, METRICS, RESULTS_DIR, SUMMARY


BACKBONE = re.compile(r"^=== STARTING EXPERIMENTS FOR BACKBONE: (\S+) ", re.MULTILINE)
RUN = re.compile(r"^--- Running (MVTec AD|VisA) k=(\d+) for (\S+) ---", re.MULTILINE)
DATASET_KEYS = {"MVTec AD": "mvtec_ad", "VisA": "visa"}
BACKBONE_LABELS = {f"dinov2{size}": size for size in "SBLG"}


def load_results(paths):
    results = {}
    for path in paths:
        source = path.read_text(encoding="utf-8", errors="replace")
        blocks = BACKBONE.split(source)
        for backbone, block in zip(blocks[1::2], blocks[2::2]):
            runs = list(RUN.finditer(block))
            for index, run in enumerate(runs):
                dataset_label, shots, name = run.groups()
                if shots != "2":
                    continue
                end = runs[index + 1].start() if index + 1 < len(runs) else len(block)
                summaries = list(SUMMARY.finditer(block, run.end(), end))
                dataset = DATASET_KEYS[dataset_label]
                if name != backbone or len(summaries) != 1 or summaries[0]["dataset"] != dataset:
                    raise ValueError(f"Expected one complete 2-shot result for {backbone}/{dataset} in {path}")
                fields = summaries[0]["values"].split()
                metrics = tuple(float(value) for value in fields[1:1 + len(METRICS)])
                if len(metrics) != len(METRICS) or not all(0 <= value <= 1 for value in metrics):
                    raise ValueError(f"Invalid metrics for {backbone}/{dataset} in {path}")
                datasets = results.setdefault(backbone, {})
                if dataset in datasets:
                    raise ValueError(f"Repeated 2-shot result for {backbone}/{dataset} in {path}")
                datasets[dataset] = metrics
    if not results:
        raise ValueError("No 2-shot backbone results were found.")
    for backbone, datasets in results.items():
        if datasets.keys() != DATASETS.keys():
            missing = ", ".join(DATASETS.keys() - datasets.keys())
            raise ValueError(f"Missing 2-shot dataset results for {backbone}: {missing}")
    return results


def plot_results(results):
    backbones = [name for name in BACKBONE_LABELS if name in results]
    backbones.extend(sorted(results.keys() - BACKBONE_LABELS.keys()))
    labels = [BACKBONE_LABELS.get(name, name) for name in backbones]
    x = list(range(len(backbones)))
    fig = Figure(figsize=(11.4, 7.0))
    axes = fig.subplots(2, 2, sharex=True)
    fig.subplots_adjust(left=0.128, right=0.92, bottom=0.133, top=0.825,
                        wspace=0.065, hspace=0.22)
    width = 0.36

    for metric_index, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        scores_by_dataset = {
            dataset: [100 * results[name][dataset][metric_index] for name in backbones]
            for dataset in DATASETS
        }
        low = min(min(scores) for scores in scores_by_dataset.values())
        high = max(max(scores) for scores in scores_by_dataset.values())
        span = max(high - low, 0.2)
        ticks = MaxNLocator(nbins=4).tick_values(low - 0.06 * span, high + 0.18 * span)
        for offset, (dataset, (label, color, *_)) in zip((-0.24, 0.24), DATASETS.items()):
            scores = scores_by_dataset[dataset]
            bars = ax.bar([i + offset for i in x], scores, width=width, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=13)
        ax.set_title(metric, fontsize=26, fontweight="bold", pad=8)
        ax.set_xticks(x, labels=labels)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0], ticks[-1])
        ax.tick_params(labelsize=22, length=0)
        ax.tick_params(axis="y", labelleft=False, labelright=False)
        ax.grid(axis="y", color="0.89", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)

    fig.supxlabel("DINOv2 backbone", fontsize=24, y=0.025)
    fig.supylabel("Score (%)", fontsize=24, x=0.09)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.986),
               ncol=2, frameon=False, borderpad=0.05, fontsize=24)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", action="append", type=Path,
                        help="Input log; repeat to combine logs. Defaults to qual.log and shot2_backbone.log.")
    parser.add_argument("--output-dir", type=Path, default=EXP_DIR)
    args = parser.parse_args()
    logs = args.log or [RESULTS_DIR / "qual.log", RESULTS_DIR / "shot2_backbone.log"]
    figure = plot_results(load_results(logs))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            output = args.output_dir / f"backbone_comparison.{ext}"
            figure.savefig(output, dpi=230, bbox_inches="tight", pad_inches=0.025)
            print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
