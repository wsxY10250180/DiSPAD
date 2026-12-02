"""Export the project's PCA foreground mask for a single image."""

import argparse
import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image.")
    parser.add_argument(
        "output", nargs="?", type=Path, help="Output PNG (default: <image_stem>_mask.png beside the input)."
    )
    parser.add_argument(
        "--model_ckpt", default=str(PROJECT_ROOT / "dinov2-small"), help="DINOv2 checkpoint path or model ID."
    )
    parser.add_argument("--image_res", type=int, default=448, help="Model input resolution (default: 448).")
    args = parser.parse_args()

    output = args.output or args.image.with_name(f"{args.image.stem}_mask.png")
    if output.suffix.lower() != ".png":
        parser.error("the output filename must end in .png")
    if output.resolve() == args.image.resolve():
        parser.error("the output must be different from the input image")
    if args.image_res <= 0:
        parser.error("--image_res must be positive")

    try:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
    except OSError as error:
        parser.error(f"cannot open the input image: {error}")

    # Make the project's extractor importable when running this script by path.
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.dispad.core.extractor import FeatureExtractor

    extractor = FeatureExtractor(args.model_ckpt)
    _, _, masks = extractor.extract_tokens(
        [image], args.image_res, layers=[-1], agg_method="mean", use_pca_mask=True
    )

    # Nearest-neighbor resizing preserves the binary mask on the original image grid.
    mask = Image.fromarray(masks[0]).convert("L")
    mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask.save(output)
    print(f"Saved foreground mask to {output.resolve()}")


if __name__ == "__main__":
    main()
