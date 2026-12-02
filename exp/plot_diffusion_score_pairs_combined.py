"""Combine MVTec-AD and VisA paired diffusion-score scatter plots."""

import argparse
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from plot_diffusion_maps import EXP, MAPS, collect, index_maps, plot_score_pairs_on_axes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-root", type=Path, default=MAPS)
    parser.add_argument("--mvtec-root", type=Path, default=Path("D:/develop/dataset/mvtec"))
    parser.add_argument("--visa-root", type=Path, default=Path("D:/develop/dataset/visa"))
    parser.add_argument("--output-dir", type=Path, default=EXP / "diffusion_score_pairs_combined")
    parser.add_argument("--samples-per-image", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples_per_image < 1:
        parser.error("--samples-per-image must be positive")

    fig = Figure(figsize=(9.4, 10.4), layout="compressed")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.01)
    axes = fig.subplots(2, 2, sharex="row", sharey="row")
    datasets = (("mvtec", "MVTec-AD", args.mvtec_root), ("visa", "VisA", args.visa_root))
    for row_axes, (name, title, dataset_root) in zip(axes, datasets):
        before = index_maps(args.maps_root / f"shot2_{name}_baseline_map", None)
        after = index_maps(args.maps_root / f"shot2_{name}_diffusion_map", None)
        points, counts, limits, _ = collect(
            before, after, dataset_root, False, args.samples_per_image, args.seed, None,
        )
        plot_score_pairs_on_axes(row_axes, points, counts, limits, None)
        for ax, pixel_class in zip(row_axes, ("Normal pixels", "Defect pixels")):
            ax.set_title(f"{title} · {pixel_class}", fontsize=20, pad=8)
        print(f"{title}: {len(before)} image pairs", flush=True)
        for label, (total, decreased, _, _) in zip(("Normal", "Defect"), counts):
            print(f"  {label}: scores decreased for {decreased / total:.2%} of pixels", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            output = args.output_dir / f"diffusion_score_pairs_combined.{ext}"
            fig.savefig(output, dpi=230, bbox_inches="tight", pad_inches=0.04)
            print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
