"""Plot the 2-shot diffusion weight sensitivity from the benchmark logs."""

import argparse
import re
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator


EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR.parent / "results_ablations"
METRICS = ("I-AUROC", "I-AUPR", "P-AUROC", "PRO")
DATASETS = {
    "mvtec_ad": ("MVTec AD", "#0072B2", "-", "o", 9),
    "visa": ("VisA", "#D55E00", "--", "s", 5),
}
SUMMARY = re.compile(
    r"^\s*Average[ \t]+(?P<values>[^\r\n]+)\n"
    r"[^\r\n]* - INFO -[ \t]*\n"
    r"Results saved to .*[/\\](?P<dataset>mvtec_ad|visa)_",
    re.MULTILINE,
)


def read_averages(path, *, require_both=True):
    averages = {}
    # Progress bars can use a different encoding from the ASCII summary rows.
    log_text = path.read_text(encoding="utf-8", errors="replace")
    for match in SUMMARY.finditer(log_text):
        dataset = match["dataset"]
        _, *values = match["values"].split()
        if dataset in averages or len(values) < len(METRICS):
            raise ValueError(f"Invalid or repeated {dataset} summary in {path}")
        averages[dataset] = tuple(float(value) for value in values[:len(METRICS)])
    if not averages:
        raise ValueError(f"No benchmark summaries found in {path}")
    if require_both and averages.keys() != DATASETS.keys():
        raise ValueError(f"Expected one MVTec AD and one VisA summary in {path}")
    return averages


def load_runs(experiment="diffusion"):
    log_dir = RESULTS_DIR / experiment
    prefix = f"shot2_{experiment}"
    weight_log = re.compile(re.escape(prefix) + r"(\d+(?:\.\d+)?)\.log")
    runs = {0.0: read_averages(RESULTS_DIR / "shot2_baseline.log")}
    for path in log_dir.glob(f"{prefix}*.log"):
        match = weight_log.fullmatch(path.name)
        if match:
            weight = float(match[1])
            if weight in runs:
                raise ValueError(f"Duplicate weight or reserved baseline weight in {path}")
            runs[weight] = read_averages(path, require_both=experiment == "diffusion")
    if len(runs) == 1:
        raise ValueError(f"No {experiment} weight logs found under {log_dir}")
    return runs


def plot_sensitivity(runs, output, *, xlabel=r"Diffusion weight ($\alpha$)"):
    weights = sorted(runs)
    dataset_weights = {
        dataset: [weight for weight in weights if dataset in runs[weight]]
        for dataset in DATASETS
    }
    fig = Figure(figsize=(10.5, 7.4))
    axes = fig.subplots(2, 2, sharex=True)
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.14, top=0.82,
                        wspace=0.22, hspace=0.24)

    for index, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        ax.set_title(metric, fontsize=26, fontweight="bold", pad=8)
        ax.axhline(0, color="0.52", linewidth=1, linestyle=":", zorder=1)
        ax.grid(axis="y", color="0.89", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=22)
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.set_xticks(weights, minor=True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.04, y=0.12)

        for dataset, (label, color, linestyle, marker, size) in DATASETS.items():
            curve_weights = dataset_weights[dataset]
            if len(curve_weights) < 2:
                continue
            baseline = runs[0.0][dataset][index]
            changes = [(runs[weight][dataset][index] - baseline) * 100 for weight in curve_weights]
            ax.plot(
                curve_weights, changes, label=label, color=color, linestyle=linestyle,
                linewidth=2.4, marker=marker, markersize=size, markerfacecolor="none",
                markeredgewidth=1.7,
            )

    fig.supxlabel(xlabel, fontsize=24, y=0.018)
    fig.supylabel("Change from baseline (%)", fontsize=24, x=0.01)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=len(handles), frameon=False, fontsize=24)
    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.08)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP_DIR / "diffusion_sensitivity.pdf",
                        help="Path to the output PDF (default: %(default)s)")
    args = parser.parse_args()
    plot_sensitivity(load_runs(), args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
