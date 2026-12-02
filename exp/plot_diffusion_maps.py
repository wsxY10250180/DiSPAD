"""Compare paired anomaly-score TIFFs before and after feature diffusion."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from PIL import Image
from sklearn.metrics import roc_auc_score


EXP = Path(__file__).resolve().parent
MAPS = EXP.parent / "results_ablations" / "diffusion_map"
COLORS = ("#0072B2", "#D55E00")


def index_maps(root, categories):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        key = path.relative_to(root).with_suffix("")
        if categories and key.parts[0] not in categories:
            continue
        if key in files:
            raise ValueError(f"Duplicate score map for {key} in {root}")
        files[key] = path
    if not files:
        raise ValueError(f"No matching TIFF maps in {root}")
    return files


def read_map(path):
    with Image.open(path) as image:
        scores = np.asarray(image, dtype=np.float32)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError(f"Expected a finite, single-channel score map: {path}")
    return scores


def align(image, shape, docrop, resample):
    height, width = shape
    if docrop:
        large = int(width / 0.875), int(height / 0.875)
        image = image.resize(large, resample)
        left = round((large[0] - width) / 2)
        top = round((large[1] - height) / 2)
        return image.crop((left, top, left + width, top + height))
    return image.resize((width, height), resample)


def read_mask(dataset, key, shape, docrop):
    category, split, defect, stem = key.parts
    if split != "test":
        raise ValueError(f"Expected category/test/defect/image: {key}")
    if defect.lower() in {"good", "normal"}:
        return np.zeros(shape, dtype=bool)
    folder = dataset / category / "ground_truth" / defect
    for path in (folder / f"{stem}_mask.png", folder / f"{stem}.png"):
        if path.is_file():
            with Image.open(path) as image:
                return np.asarray(align(image.convert("L"), shape, docrop, Image.Resampling.NEAREST)) > 0
    raise FileNotFoundError(f"No ground-truth mask for {key} under {folder}")


def read_image(dataset, key, shape, docrop):
    folder = dataset / key.parent
    for path in folder.glob(key.name + ".*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            with Image.open(path) as image:
                return align(image.convert("RGB"), shape, docrop, Image.Resampling.BILINEAR)
    raise FileNotFoundError(f"No test image for {key} under {folder}")


def collect(before, after, dataset, docrop, samples_per_image, seed, threshold):
    if before.keys() != after.keys():
        missing_after, missing_before = before.keys() - after.keys(), after.keys() - before.keys()
        raise ValueError(f"TIFF pairs differ: {len(missing_after)} missing after, "
                         f"{len(missing_before)} missing before. "
                         f"Examples: {sorted(missing_after)[:2]}, {sorted(missing_before)[:2]}")
    rng = np.random.default_rng(seed)
    points = [[], []]
    # Rows are ground-truth classes; columns are total, decreased, down-crossed, up-crossed.
    counts = np.zeros((2, 4), dtype=np.int64)
    candidates = []
    limits = [float("inf"), -float("inf")]
    for key, path in before.items():
        a, b = read_map(path), read_map(after[key])
        if a.shape != b.shape:
            raise ValueError(f"Different score-map sizes for {key}: {a.shape}, {b.shape}")
        limits[0] = min(limits[0], float(a.min()), float(b.min()))
        limits[1] = max(limits[1], float(a.max()), float(b.max()))
        mask = read_mask(dataset, key, a.shape, docrop).ravel()
        a, b = a.ravel(), b.ravel()
        case_sample = []
        for label, indices in enumerate((np.flatnonzero(~mask), np.flatnonzero(mask))):
            if not len(indices):
                continue
            x, y = a[indices], b[indices]
            counts[label, 0] += len(indices)
            counts[label, 1] += np.count_nonzero(y < x)
            if threshold is not None:
                counts[label, 2] += np.count_nonzero((x >= threshold) & (y < threshold))
                counts[label, 3] += np.count_nonzero((x < threshold) & (y >= threshold))
            take = min(samples_per_image, len(indices))
            sample = rng.choice(len(indices), take, replace=False)
            points[label].append(np.column_stack((x[sample], y[sample])))
            if mask.any():
                case_sample.append((x[sample], y[sample]))
        if len(case_sample) == 2:
            # The sampled per-image AUROC is only used to select contrasting heatmaps.
            normal, defect = case_sample
            labels = np.repeat([0, 1], [len(normal[0]), len(defect[0])])
            delta = (roc_auc_score(labels, np.r_[normal[1], defect[1]])
                     - roc_auc_score(labels, np.r_[normal[0], defect[0]]))
            candidates.append((delta, key))
    if not all(points):
        raise ValueError("The selected maps must contain both normal and defect pixels.")
    return [np.concatenate(group) for group in points], counts, limits, sorted(candidates)


def plot_score_pairs_on_axes(axes, points, counts, limits, threshold):
    low, high = limits
    if threshold is not None:
        low, high = min(low, threshold), max(high, threshold)
    pad = (high - low) * 0.025 or 0.01
    bounds = (low / 1.12, high * 1.12) if low > 0 else (low - pad if low < 0 else 0, high + pad)
    # Use the same nonlinear scale on both axes without dropping any scores.
    magnitudes = np.abs(np.concatenate(points).ravel())
    positive = magnitudes[magnitudes > 0]
    linthresh = float(np.quantile(positive, 0.1)) if len(positive) else 1.0
    for i, (ax, xy, title, color) in enumerate(zip(
            axes, points, ("Normal pixels", "Defect pixels"), COLORS)):
        ax.scatter(*xy.T, s=3, color=color, alpha=0.22, linewidths=0, rasterized=True)
        ax.plot(bounds, bounds, "--", color="0.35", lw=0.9, label="No change")
        scale, options = ("log", {}) if low > 0 else ("symlog", {"linthresh": linthresh})
        ax.set_xscale(scale, **options)
        ax.set_yscale(scale, **options)
        ax.set(xlim=bounds, ylim=bounds, xlabel="Before diffusion", title=title)
        ax.set_title(title, fontsize=22, pad=8)
        ax.set_xlabel("Before diffusion", fontsize=20, labelpad=6)
        ax.tick_params(axis="both", which="both", labelsize=18)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
        total, down, crossing_down, crossing_up = counts[i]
        note = f"Score decreased\n{down / total:.1%}"
        if threshold is not None:
            note += f"\nThreshold crossings\nDown {crossing_down:,}\nUp {crossing_up:,}"
            ax.axhline(threshold, color="0.6", ls=":", lw=0.9)
            ax.axvline(threshold, color="0.6", ls=":", lw=0.9)
        ax.text(.03, .97, note, transform=ax.transAxes, va="top", fontsize=20,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88})
    axes[0].set_ylabel("After diffusion", fontsize=20, labelpad=6)


def plot_scatter(points, counts, limits, threshold):
    fig = Figure(figsize=(9.4, 5.0), layout="compressed")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    plot_score_pairs_on_axes(axes, points, counts, limits, threshold)
    return fig


def plot_heatmaps(keys, before, after, dataset, docrop):
    fig = Figure(figsize=(10, 2.65 * len(keys)), layout="constrained")
    axes = fig.subplots(len(keys), 4, squeeze=False)
    for row, key in enumerate(keys):
        a, b = read_map(before[key]), read_map(after[key])
        image = read_image(dataset, key, a.shape, docrop)
        mask = read_mask(dataset, key, a.shape, docrop)
        norm = Normalize(min(float(a.min()), float(b.min())), max(float(a.max()), float(b.max())))
        panels = (image, mask, a, b)
        for i, (ax, panel, title) in enumerate(zip(
                axes[row], panels, ("Test image", "Ground truth", "Before diffusion", "After diffusion"))):
            if i < 2:
                ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
            else:
                heat = ax.imshow(panel, cmap="magma", norm=norm)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(title)
        axes[row, 0].text(0.5, -0.04, key.as_posix().replace("/test/", "/"),
                          transform=axes[row, 0].transAxes, ha="center", va="top", fontsize=9)
        fig.colorbar(heat, ax=axes[row, 2:], fraction=0.045, pad=0.03)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=MAPS / "shot2_mvtec_baseline_map")
    parser.add_argument("--after", type=Path, default=MAPS / "shot2_mvtec_diffusion_map")
    parser.add_argument("--dataset-root", type=Path, default=Path("D:/develop/dataset/mvtec"))
    parser.add_argument("--output-dir", type=Path, default=EXP / "diffusion_maps")
    parser.add_argument("--category", action="append", help="Repeat to select multiple categories.")
    parser.add_argument("--example", action="append", type=Path,
                        help="Relative test image path for a heatmap row; repeat to add rows.")
    parser.add_argument("--samples-per-image", type=int, default=256,
                        help="Maximum scatter points sampled per image and ground-truth class.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, help="Optional fixed threshold from validation.")
    parser.add_argument("--docrop", action="store_true", help="Match an export made with --docrop.")
    args = parser.parse_args()
    if args.samples_per_image < 1:
        parser.error("--samples-per-image must be positive")
    if args.threshold is not None and not np.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    before, after = (index_maps(root, args.category) for root in (args.before, args.after))
    points, counts, limits, candidates = collect(
        before, after, args.dataset_root, args.docrop, args.samples_per_image,
        args.seed, args.threshold,
    )
    if args.example:
        keys = [p.with_suffix("") for p in args.example]
    elif candidates:
        keys = list(dict.fromkeys([candidates[-1][1], candidates[0][1]]))
    else:
        keys = [next(iter(before))]
    for key in keys:
        if key not in before:
            parser.error(f"--example has no paired maps: {key}")
    figures = {
        "diffusion_score_pairs": plot_scatter(points, counts, limits, args.threshold),
        "diffusion_heatmaps": plot_heatmaps(keys, before, after, args.dataset_root, args.docrop),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        for ext in ("pdf", "png"):
            path = args.output_dir / f"{name}.{ext}"
            figure.savefig(path, dpi=230)
            print(f"Saved {path.resolve()}")
    for label, (total, down, crossing_down, crossing_up) in zip(("Normal", "Defect"), counts):
        print(f"{label}: {total:,} pixels; decreased: {down / total:.2%}")
        if args.threshold is not None:
            print(f"  Threshold crossings: down {crossing_down:,}, up {crossing_up:,}")


if __name__ == "__main__":
    main()
