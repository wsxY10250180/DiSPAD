"""Export a heatmap and an RGB overlay for one anomaly score map."""

import argparse
from pathlib import Path

from PIL import Image

from mine_qualitative_cases import (
    colorize_heatmap,
    load_array,
    normalize_heatmaps,
    overlay_heatmap_on_image,
    resize_array,
    save_subfigure_image,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-map", type=Path, required=True, help="Input anomaly scores, e.g. a TIFF or NPY file.")
    parser.add_argument("--image", type=Path, required=True, help="Original image for the RGB overlay.")
    parser.add_argument("--out-dir", type=Path, default=Path("qualitative_mining_out"), help="Output directory.")
    parser.add_argument(
        "--norm",
        choices=["sample_joint", "per_heatmap", "none"],
        default="sample_joint",
        help="Normalization mode used by mine_qualitative_cases.py.",
    )
    parser.add_argument("--low-pct", type=float, default=1.0, help="Lower percentile for normalization.")
    parser.add_argument("--high-pct", type=float, default=99.0, help="Upper percentile for normalization.")
    parser.add_argument("--cmap", type=str, default="jet", help="Matplotlib colormap name, e.g., jet, turbo, magma.")
    parser.add_argument("--overlay-alpha", type=float, default=0.45, help="Heatmap overlay alpha.")
    args = parser.parse_args()

    stem = args.score_map.stem
    heatmap_path = args.out_dir / f"{stem}_heatmap.png"
    overlay_path = args.out_dir / f"{stem}_rgb_overlay.png"
    input_paths = {args.score_map.resolve(), args.image.resolve()}
    if any(path.resolve() in input_paths for path in (heatmap_path, overlay_path)):
        parser.error("the output paths must differ from the input paths")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    scores = load_array(args.score_map)
    if scores.ndim != 2 or scores.size == 0:
        parser.error("--score-map must contain a non-empty two-dimensional score map")
    scores = resize_array(scores, (image.height, image.width))
    normalized = normalize_heatmaps({"score": scores}, args.norm, args.low_pct, args.high_pct)["score"]
    heatmap = colorize_heatmap(normalized, cmap_name=args.cmap, renormalize=args.norm == "none")
    overlay = overlay_heatmap_on_image(image, heatmap, alpha=args.overlay_alpha)

    save_subfigure_image(heatmap, heatmap_path)
    save_subfigure_image(overlay, overlay_path)
    print(f"Saved heatmap to {heatmap_path.resolve()}")
    print(f"Saved overlay to {overlay_path.resolve()}")


if __name__ == "__main__":
    main()
