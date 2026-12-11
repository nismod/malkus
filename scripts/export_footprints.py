"""Export a complete wind or pressure footprint Zarr store to event GeoTIFFs."""

import argparse
from pathlib import Path

from malkus import PressureFootprintSet, WindFootprintSet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input event footprint Zarr store")
    parser.add_argument("output", type=Path, help="Directory for per-event GeoTIFFs")
    parser.add_argument("--quantity", choices=("wind", "pressure"), default="wind",
                        help="Quantity stored in the footprints (default: wind)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing event GeoTIFFs")
    args = parser.parse_args()

    footprint_type = WindFootprintSet if args.quantity == "wind" else PressureFootprintSet
    footprints = footprint_type.open(args.input)
    paths = footprints.write_geotiffs(args.output, overwrite=args.overwrite)
    print(f"Wrote {len(paths)} GeoTIFFs to {args.output}")


if __name__ == "__main__":
    main()
