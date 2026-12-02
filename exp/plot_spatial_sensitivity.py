"""Plot the 2-shot spatial PCA weight sensitivity from the benchmark logs."""

import argparse
from pathlib import Path

from plot_diffusion_sensitivity import EXP_DIR, load_runs, plot_sensitivity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP_DIR / "spatial_sensitivity.pdf",
                        help="Path to the output PDF (default: %(default)s)")
    args = parser.parse_args()
    plot_sensitivity(load_runs("spatial"), args.output, xlabel=r"Spatial PCA weight ($w$)")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
