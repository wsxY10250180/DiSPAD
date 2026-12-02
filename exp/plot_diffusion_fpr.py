"""Compare pixel false-positive rates at matched defect recall."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from plot_diffusion_maps import EXP, MAPS, index_maps, read_map, read_mask


RECALL = np.arange(1, 101)
REPORT_RECALL = (80, 90, 95, 99)


def paired_maps(before_path, after_path):
    before, after = read_map(before_path), read_map(after_path)
    if before.shape != after.shape:
        raise ValueError(f"Score-map sizes differ for {before_path} and {after_path}")
    return before, after


def evaluate_category(keys, before, after, dataset, docrop):
    # First pass: derive each method's thresholds from its defect scores.
    positives = [[], []]
    for key in keys:
        maps = paired_maps(before[key], after[key])
        mask = read_mask(dataset, key, maps[0].shape, docrop)
        if mask.any():
            for samples, scores in zip(positives, maps):
                samples.append(scores[mask])
    if not positives[0]:
        raise ValueError(f"No defect pixels for {keys[0].parts[0]}")

    thresholds, achieved = [], []
    for samples in positives:
        scores = np.sort(np.concatenate(samples))
        count = len(scores)
        ranks = (RECALL * count + 99) // 100  # ceil(target recall * defect pixel count)
        cuts = scores[count - ranks]
        thresholds.append(cuts)
        achieved.append((count - scores.searchsorted(cuts, side="left")) / count)

    # Second pass: count normal pixels above the thresholds without pooling large maps.
    false_positives = np.zeros((2, len(RECALL)), dtype=np.int64)
    normal_count = 0
    for key in keys:
        maps = paired_maps(before[key], after[key])
        normal = ~read_mask(dataset, key, maps[0].shape, docrop)
        normal_count += int(normal.sum())
        for i, scores in enumerate(maps):
            values = np.sort(scores[normal])
            false_positives[i] += len(values) - values.searchsorted(thresholds[i], side="left")
    if not normal_count:
        raise ValueError(f"No normal pixels for {keys[0].parts[0]}")
    return false_positives / normal_count, thresholds, achieved


def write_summary(path, results):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["category", "target_recall_pct", "fpr_before_pct", "fpr_after_pct",
                         "delta_fpr_pp", "threshold_before", "threshold_after",
                         "achieved_recall_before_pct", "achieved_recall_after_pct"])
        mean = np.mean([result[0] for result in results.values()], axis=0)
        mean_achieved = np.mean([result[2] for result in results.values()], axis=0)
        for category, (fpr, cuts, achieved) in [*results.items(), ("Macro average", (mean, None, mean_achieved))]:
            for recall in REPORT_RECALL:
                index = recall - 1
                a, b = fpr[:, index] * 100
                cut = ("", "") if cuts is None else [f"{c[index]:.9g}" for c in cuts]
                writer.writerow([category, recall, f"{a:.6f}", f"{b:.6f}", f"{b-a:+.6f}", *cut,
                                 *(f"{r[index]*100:.6f}" for r in achieved)])


def plot_category_changes(ax, changes):
    values, labels = zip(*sorted(changes))
    ax.barh(labels, values, color=["#0072B2" if value <= 0 else "#D55E00" for value in values])
    ax.invert_yaxis()
    ax.axvline(0, color="0.4", lw=0.9)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def plot_results(results):
    fig = Figure(figsize=(10.4, 4.9), layout="constrained")
    curve, bars = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    mean = np.mean([result[0] for result in results.values()], axis=0) * 100
    for values, label, color in zip(mean, ("Before diffusion", "After diffusion"), ("#0072B2", "#D55E00")):
        curve.plot(RECALL, values, label=label, color=color, lw=2)
        curve.scatter(90, values[89], color=color, zorder=3, s=23)
    curve.axvline(90, color="0.55", ls=":", lw=1)
    curve.set(title="Macro-averaged pixel FPR", xlabel="Target defect recall (%)",
              ylabel="Normal pixel FPR (%)", xlim=(50, 100), ylim=(0, None))
    curve.legend(loc="upper left", frameon=False)
    curve.grid(alpha=0.2)

    changes = [(float(fpr[1, 89] - fpr[0, 89]) * 100, category)
               for category, (fpr, _, _) in results.items()]
    plot_category_changes(bars, changes)
    bars.set(title="Per-category change at 90% recall", xlabel="FPR after − before (pp)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=MAPS / "shot2_mvtec_baseline_map")
    parser.add_argument("--after", type=Path, default=MAPS / "shot2_mvtec_diffusion_map")
    parser.add_argument("--dataset-root", type=Path, default=Path("D:/develop/dataset/mvtec"))
    parser.add_argument("--output-dir", type=Path, default=EXP / "diffusion_fpr")
    parser.add_argument("--category", action="append", help="Repeat to select multiple categories.")
    parser.add_argument("--docrop", action="store_true", help="Match an export made with --docrop.")
    args = parser.parse_args()
    before, after = (index_maps(root, args.category) for root in (args.before, args.after))
    if before.keys() != after.keys():
        parser.error(f"Unpaired TIFFs: {len(before.keys() - after.keys())} missing after, "
                     f"{len(after.keys() - before.keys())} missing before.")

    groups = defaultdict(list)
    for key in before:
        groups[key.parts[0]].append(key)
    results = {}
    for category, keys in groups.items():
        result = evaluate_category(keys, before, after, args.dataset_root, args.docrop)
        results[category] = result
        a, b = result[0][:, 89] * 100
        print(f"{category}: FPR@90% TPR {a:.3f}% -> {b:.3f}% ({b-a:+.3f} pp)", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(args.output_dir / "diffusion_fpr.csv", results)
    fig = plot_results(results)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_dir / f"diffusion_fpr.{ext}", dpi=230)
    a, b = np.mean([result[0][:, 89] for result in results.values()], axis=0) * 100
    print(f"Macro average: {a:.3f}% -> {b:.3f}% ({b-a:+.3f} pp)")
    print(f"Saved CSV, PDF and PNG to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
