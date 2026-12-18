"""Evaluate IBTrACS wind time series at explicitly supplied points."""

from __future__ import annotations

import argparse
import errno
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from malkus import (
    PointCloud, TrackSet, TrackSource, WindFieldSet, WindLevel, compute_point_winds, initialize_point_wind_fields,
)
from malkus.wind.downscale.roughness import (
    DEFAULT_POINT_ROUGHNESS_WIDTH_DEG, power_law_scale_factors, roughness_at_points,
)
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M, DEFAULT_SURF_TO_GRAD, validate_surf_to_grad


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", required=True, type=Path, help="IBTrACS track Parquet file")
    parser.add_argument("--points", required=True, type=Path, help="CSV or Parquet with point_id, lat and lon")
    parser.add_argument("--output", required=True, type=Path, help="Output wind timestep Zarr store")
    parser.add_argument("--bbox", required=True, nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--roughness-resolution-deg", type=float, default=DEFAULT_POINT_ROUGHNESS_WIDTH_DEG,
                        help="Width in degrees of the roughness window centred on each point (default: 10 arcseconds)")
    parser.add_argument("--input-wind-level", choices=[level.value for level in WindLevel], default="surface")
    parser.add_argument("--surf-to-grad", type=float, default=DEFAULT_SURF_TO_GRAD)
    parser.add_argument("--gradient-height-m", type=float, default=DEFAULT_GRADIENT_HEIGHT_M)
    parser.add_argument("--interp-temp-freq", default="1h")
    parser.add_argument("--max-cpus", type=int, default=1)
    parser.add_argument("--land-cover", type=Path)
    parser.add_argument("--roughness-mapping", type=Path)
    args = parser.parse_args()
    try:
        validate_surf_to_grad(args.surf_to_grad)
        if not math.isfinite(args.roughness_resolution_deg) or args.roughness_resolution_deg <= 0:
            raise ValueError("--roughness-resolution-deg must be finite and positive")
        if not math.isfinite(args.gradient_height_m) or args.gradient_height_m <= 0:
            raise ValueError("--gradient-height-m must be finite and positive")
        if pd.tseries.frequencies.to_offset(args.interp_temp_freq).nanos <= 0:
            raise ValueError("--interp-temp-freq must be positive")
    except ValueError as error:
        parser.error(str(error))
    if args.max_cpus < 1:
        parser.error("--max-cpus must be positive")
    if (args.land_cover is None) != (args.roughness_mapping is None):
        parser.error("--land-cover and --roughness-mapping must be supplied together")
    if args.output.suffix != ".zarr":
        parser.error("--output must have a .zarr extension")
    return args


def _read_points(path: Path, bbox: tuple[float, ...]) -> tuple[PointCloud, np.ndarray]:
    columns = ["point_id", "lat", "lon"]
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(
            path, usecols=columns, dtype={"point_id": "string"}, keep_default_na=False, float_precision="round_trip",
        )
    elif path.suffix.lower() == ".parquet":
        table = pd.read_parquet(path, columns=columns)
    else:
        raise ValueError("--points must be a CSV or Parquet file")
    ids = table["point_id"].astype("string")
    if table.empty or ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("The point table must contain unique, nonempty point IDs")
    lat = pd.to_numeric(table["lat"])
    lon = pd.to_numeric(table["lon"])
    west, south, east, north = bbox
    inside = (lat.between(south, north) & lon.between(west, east)).fillna(False)
    if not inside.all():
        raise ValueError(f"{(~inside).sum()} points have missing coordinates or lie outside --bbox")
    return PointCloud(lat.to_numpy(), lon.to_numpy()), ids.to_numpy(dtype=str)


def _publish_store(temporary: Path, output: Path) -> None:
    """Replace a previous point store after the new store has been written."""

    backup = temporary.with_name("previous.zarr")
    if output.exists():
        if not WindFieldSet.open(output).is_point:
            raise ValueError(f"Output is already a full-grid timestep store: {output}")
        try:
            output.rename(backup)
        except FileNotFoundError:
            # Another run moved the prior store after we opened it.
            pass
    try:
        temporary.rename(output)
    except BaseException:
        if backup.exists():
            try:
                backup.rename(output)
            except OSError as error:
                # A concurrent run may already have published a complete store.
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        raise


def main() -> None:
    args = _parse_args()
    logging.basicConfig(format="%(asctime)s %(filename)s %(message)s", level=logging.INFO)
    bbox = tuple(args.bbox)
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Bounding box must have ordered longitude and latitude bounds")
    points, point_ids = _read_points(args.points, bbox)
    logging.info("Evaluating %d points from %s", len(points.lats), args.points)

    trackset = TrackSet.read_parquet(
        [args.tracks], source=TrackSource.IBTRACS, wind_level=WindLevel(args.input_wind_level),
        bbox=bbox, search_radius_deg=3.0,
    )
    event_count = len(trackset.track_ids)
    if not event_count:
        raise ValueError("No IBTrACS events selected by the wind bounding box")
    logging.info("Selected %d IBTrACS storms at %s resolution", event_count, args.interp_temp_freq)
    factors = None
    if args.land_cover is not None:
        roughness = roughness_at_points(
            args.land_cover, args.roughness_mapping, points, width_deg=args.roughness_resolution_deg,
        )
        factors = power_law_scale_factors(roughness, z2=args.gradient_height_m).astype(np.float32)

    metadata = {
        "tracks_path": str(args.tracks.resolve()),
        "points_path": str(args.points.resolve()),
        "bbox": bbox,
        "roughness_resolution_deg": args.roughness_resolution_deg,
        "gradient_height_m": args.gradient_height_m,
        "land_cover_path": str(args.land_cover) if args.land_cover else None,
        "mapping_path": str(args.roughness_mapping) if args.roughness_mapping else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "hindcast.zarr"
        fields = initialize_point_wind_fields(temporary, trackset, points, point_ids=point_ids, metadata=metadata)
        compute_point_winds(
            trackset, fields, surface_factors=factors, surf_to_grad=args.surf_to_grad,
            interpolation_frequency=args.interp_temp_freq, n_workers=args.max_cpus, show_progress=True,
        )
        _publish_store(temporary, args.output)
    logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
