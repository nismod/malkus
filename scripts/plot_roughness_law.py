"""Quick look at the implemented roughness law and gradient-height sensitivity."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from malkus.wind.downscale.roughness import power_law_scale_factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradient-heights", nargs="+", type=float, default=[500, 1500, 5000])
    parser.add_argument("--max-height", type=float, default=10000, help="Maximum gradient height in the sensitivity panel [m]")
    parser.add_argument("--name", help="Region name for plots under data/out/NAME/calibration")
    parser.add_argument("--output", help="Full plot file path")
    args = parser.parse_args()
    if args.output is None:
        if args.name is None:
            parser.error("provide --name or an explicit --output")
        if args.name in ("", ".", "..") or "/" in args.name:
            parser.error("--name must be a single directory name")
        args.output = Path("data/out") / args.name / "calibration" / "roughness_law.png"
    else:
        if not args.output:
            parser.error("--output must be nonempty")
        args.output = Path(args.output)
    if min(args.gradient_heights) <= 10 or args.max_height <= 10:
        parser.error("Gradient heights must exceed the 10 m surface reference")

    # Characteristic values from the repository's land-cover mapping.
    names = ["Water", "Bare ground", "Grassland", "Cropland", "Urban", "Forest"]
    z0 = np.array([0.0003, 0.005, 0.03, 0.1, 1.0, 1.5])
    colours = plt.colormaps["viridis"](np.linspace(0.05, 0.95, len(z0)))
    count = len(args.gradient_heights)
    fig, axes = plt.subplots(1, count + 1, figsize=(4 * (count + 1), 6.5), layout="constrained")

    for ax, height in zip(axes[:-1], args.gradient_heights):
        levels = np.geomspace(10, height, 250)
        ratios = np.array([power_law_scale_factors(z0, z1=float(level), z2=height) for level in levels])
        for index, colour in enumerate(colours):
            ax.plot(ratios[:, index], levels, color=colour, lw=2)
        ax.axhline(height, color="#777777", ls=":", lw=0.8)
        ax.set(title=f"Profile: h = {height:g} m", xlabel=r"$U(z)/U(h)$", ylabel="Height z [m]",
               ylim=(10, max(args.gradient_heights)))

    gradient_heights = np.geomspace(10, args.max_height, 350)
    surface_ratios = np.array([power_law_scale_factors(z0, z1=10, z2=float(height)) for height in gradient_heights])
    for index, (name, colour) in enumerate(zip(names, colours)):
        axes[-1].plot(surface_ratios[:, index], gradient_heights, color=colour, lw=2,
                      label=f"{name}: z₀ = {z0[index]:g} m")
    axes[-1].axhline(1500, color="#777777", ls=":", lw=0.8)
    axes[-1].text(0.02, 1500, "1500 m", va="bottom", color="#666666", fontsize=8)
    axes[-1].set(title="Surface reduction as h varies", xlabel=r"$U(10\,\mathrm{m})/U(h)$",
                 ylabel="Gradient height h [m]", ylim=(10, args.max_height))

    for ax in axes:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlim(0, 1.02)
        ax.grid(alpha=0.2, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(r"Implemented roughness law: $U(z)/U(h)=(z/h)^{1/\ln(\sqrt{zh}/z_0)}$", fontsize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
