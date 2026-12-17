"""Create wind or pressure footprints and return-period maps from cyclone tracks."""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
import math
from pathlib import Path

from malkus import (
    PressureFootprintSet,
    RegularGrid,
    SurfaceRoughness,
    TrackSet,
    TrackSource,
    WindFieldSet,
    WindFootprintSet,
    WindLevel,
    compute_pressures,
    compute_winds,
    initialize_pressure_footprints,
    initialize_wind_fields,
    initialize_wind_footprints,
    return_period_maps,
)
from malkus.wind.env_pressure import ENV_PRESSURE
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M, DEFAULT_SURF_TO_GRAD, validate_surf_to_grad


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", nargs="+", type=Path, help="Input track Parquet/GeoParquet files")
    parser.add_argument("--name", help="Region name for regional outputs")
    parser.add_argument("--output-dir", default="data/out", help="Output root for --name (default: data/out)")
    parser.add_argument("--quantity", choices=("wind", "pressure"), default="wind")
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--search-radius-deg", type=float, help="Track search radius in degrees (wind default: 3)")
    parser.add_argument("--regional-tracks", action="store_true", help="Use prefiltered regional tracks for pressure")
    parser.add_argument("--year-bounds", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Inclusive catalogue year bounds for pressure")
    parser.add_argument("--grid-resolution-deg", type=float, required=True, help="Grid resolution in degrees")
    parser.add_argument("--source", choices=[source.value for source in TrackSource], required=True)
    parser.add_argument("--scenario", required=True, help="Scenario metadata")
    parser.add_argument("--gcm", required=True, help="GCM metadata")
    parser.add_argument("--epoch", type=int, required=True, help="Simulation epoch")
    parser.add_argument("--return-periods", nargs="+", type=float, required=True, help="Positive unique return periods in years")
    parser.add_argument("--wind-fields", type=Path, help="Output wind-footprint Zarr store")
    parser.add_argument("--wind-timesteps", type=Path, help="Optional output surface-vector timestep Zarr store")
    parser.add_argument("--save-wind-timeseries", action="store_true",
                        help="Save surface-vector timesteps under the named region")
    parser.add_argument("--pressure-footprints", type=Path, help="Output pressure-footprint Zarr store in millibars")
    parser.add_argument("--pressure-basin", type=str.upper, choices=tuple(ENV_PRESSURE),
                        help="Basin for the regional environmental pressure")
    parser.add_argument("--pressure-background-pa", type=float, help="Override regional environmental pressure in Pa")
    parser.add_argument("--input-wind-level", choices=[level.value for level in WindLevel], default="surface")
    parser.add_argument("--surf-to-grad", type=float, default=DEFAULT_SURF_TO_GRAD,
                        help=f"Surface-to-gradient multiplier Vgradient / Vsurface (default: 1/0.85 = {DEFAULT_SURF_TO_GRAD:g})")
    parser.add_argument("--gradient-height-m", type=float, default=DEFAULT_GRADIENT_HEIGHT_M,
                        help=f"Gradient-reference height in metres (default: {DEFAULT_GRADIENT_HEIGHT_M:g} m)")
    parser.add_argument("--rp-maps", type=Path, help="Output return-period-map Zarr store")
    parser.add_argument("--rp-geotiffs", type=Path, help="Output GeoTIFF directory")
    parser.add_argument("--max-cpus", type=int, default=1, help="Maximum worker processes (default: 1)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Queued events per wind worker or events per pressure worker batch (default: 32)")
    parser.add_argument("--interp-temp-freq", help="Fixed interpolation frequency, e.g. 1h or 30min (wind default: 1h)")
    parser.add_argument("--interp-dist-factor", type=float,
                        help="Adaptive spacing as a multiple of local RMW (pressure default: 0.3)")
    parser.add_argument("--land-cover", type=Path, help="Optional land-cover raster for downscaling")
    parser.add_argument("--roughness-mapping", type=Path, help="Optional land-cover-to-roughness CSV")
    return parser


def _set_output_paths(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.save_wind_timeseries and (args.name is None or args.quantity != "wind"):
        parser.error("--save-wind-timeseries requires a named wind run")
    if args.name is not None:
        if args.name in ("", ".", "..") or "/" in args.name:
            parser.error("--name must be a single directory name")
        if not args.output_dir:
            parser.error("--output-dir must be nonempty")
        region_dir = Path(args.output_dir) / args.name
        stem = f"{args.source}_{args.scenario}_{args.gcm}_{args.epoch}"
        if args.interp_temp_freq is not None:
            stem = f"{stem}_{args.interp_temp_freq}"
        store_name = f"{stem}.zarr"
        map_dir = region_dir / "rp_maps" / args.quantity
        args.rp_maps = args.rp_maps or map_dir / store_name
        args.rp_geotiffs = args.rp_geotiffs or map_dir / stem
        if args.quantity == "pressure":
            args.pressure_footprints = args.pressure_footprints or region_dir / "pressure_footprints" / store_name
        else:
            args.wind_fields = args.wind_fields or region_dir / "wind_footprints" / store_name
            if args.save_wind_timeseries:
                args.wind_timesteps = args.wind_timesteps or region_dir / "wind_timeseries" / store_name

    if args.rp_maps is None or args.rp_geotiffs is None:
        parser.error("provide --name or explicit --rp-maps and --rp-geotiffs paths")


def _parse_args() -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args()
    _set_output_paths(args, parser)
    try:
        validate_surf_to_grad(args.surf_to_grad)
    except ValueError as error:
        parser.error(str(error))
    if args.quantity == "pressure":
        if args.pressure_footprints is None:
            parser.error("pressure requires --pressure-footprints")
        if args.pressure_basin is None and args.pressure_background_pa is None:
            parser.error("pressure requires --pressure-basin or --pressure-background-pa")
        if args.pressure_background_pa is not None and (
            not math.isfinite(args.pressure_background_pa) or args.pressure_background_pa <= 0
        ):
            parser.error("pressure-background-pa must be finite and positive")
        if args.regional_tracks == (args.search_radius_deg is not None):
            parser.error("pressure requires exactly one of --search-radius-deg and --regional-tracks")
        if args.regional_tracks and args.year_bounds is None:
            parser.error("--regional-tracks requires --year-bounds")
        if args.year_bounds is not None and args.year_bounds[0] > args.year_bounds[1]:
            parser.error("year-bounds must be in ascending order")
        if any(option is not None for option in (args.wind_fields, args.wind_timesteps, args.land_cover, args.roughness_mapping)):
            parser.error("wind outputs and roughness options apply to --quantity wind")
    else:
        if args.wind_fields is None:
            parser.error("wind requires --wind-fields")
        if args.regional_tracks or any(option is not None for option in (
            args.pressure_footprints, args.pressure_basin, args.pressure_background_pa, args.year_bounds,
        )):
            parser.error("pressure options apply to --quantity pressure")
        if args.search_radius_deg is None:
            args.search_radius_deg = 3.0
    if not math.isfinite(args.gradient_height_m) or args.gradient_height_m <= 0:
        parser.error("gradient-height-m must be finite and positive")
    output_paths = [path for path in (args.wind_timesteps, args.wind_fields, args.pressure_footprints, args.rp_maps)
                    if path is not None]
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        parser.error("output stores must use different paths")
    if args.search_radius_deg is not None and (not math.isfinite(args.search_radius_deg) or args.search_radius_deg <= 0):
        parser.error("search-radius-deg must be finite and positive")
    if not math.isfinite(args.grid_resolution_deg) or args.grid_resolution_deg <= 0:
        parser.error("grid-resolution-deg must be finite and positive")
    if args.max_cpus < 1 or args.batch_size < 1:
        parser.error("max-cpus and batch-size must be positive")
    if args.interp_dist_factor is not None and (not math.isfinite(args.interp_dist_factor) or args.interp_dist_factor <= 0):
        parser.error("interp-dist-factor must be finite and positive")
    if args.interp_temp_freq is not None and args.interp_dist_factor is not None:
        parser.error("interp-temp-freq and interp-dist-factor are mutually exclusive")
    if any(not math.isfinite(period) or period <= 0 for period in args.return_periods):
        parser.error("return-periods must be finite and positive")
    if len(set(args.return_periods)) != len(args.return_periods):
        parser.error("return-periods must be unique")
    if (args.land_cover is None) != (args.roughness_mapping is None):
        parser.error("land-cover and roughness-mapping must be supplied together")
    return args


def main() -> None:
    args = _parse_args()
    logging.basicConfig(format="%(asctime)s %(process)d %(filename)s %(message)s", level=logging.INFO)
    started = datetime.now()
    logging.info("Processing tracks to return-period hazard maps")

    bbox = tuple(args.bbox)
    grid = RegularGrid.from_bbox(bbox, args.grid_resolution_deg)
    logging.info(grid)
    metadata = {"scenario": args.scenario, "gcm": args.gcm, "epoch": args.epoch}
    if args.quantity == "pressure":
        metadata["track_search_radius_deg"] = args.search_radius_deg
    trackset = TrackSet.read_parquet(
        args.tracks,
        metadata=metadata,
        source=TrackSource(args.source),
        wind_level=WindLevel(args.input_wind_level),
        bbox=None if args.regional_tracks else bbox,
        search_radius_deg=args.search_radius_deg,
        year_bounds=args.year_bounds,
    )
    logging.info(trackset)

    for path in (args.wind_timesteps, args.wind_fields, args.pressure_footprints, args.rp_maps):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
    compute_kwargs = dict(
        interpolation_spacing_factor=args.interp_dist_factor,
        n_workers=args.max_cpus,
        batch_size=args.batch_size,
        surf_to_grad=args.surf_to_grad,
    )
    if args.quantity == "pressure":
        logging.info("Computing pressure footprints")
        path = args.pressure_footprints
        if path.exists():
            store = PressureFootprintSet.open(path)
            if store.year_bounds != trackset.year_bounds or store.event_ids.tolist() != trackset.track_ids.tolist():
                raise ValueError("Pressure store must match the selected events and catalogue year bounds")
        else:
            store = initialize_pressure_footprints(path, trackset, grid)
        footprints = compute_pressures(
            trackset, grid, output=store, resume=True,
            interpolation_frequency=args.interp_temp_freq, **compute_kwargs,
        )
    else:
        logging.info("Computing wind fields")
        footprints = _compute_wind_footprints(args, trackset, grid, **compute_kwargs)

    logging.info("Computing return-period maps")
    maps = return_period_maps(
        footprints, args.return_periods, output=args.rp_maps,
        background_basin=args.pressure_basin, background_pressure_pa=args.pressure_background_pa,
    )
    maps.write_geotiffs(args.rp_geotiffs)
    logging.info("Completed in %s", datetime.now() - started)


def _compute_wind_footprints(args, trackset, grid, **compute_kwargs) -> WindFootprintSet:
    downscaling = None if args.land_cover is None else SurfaceRoughness(
        land_cover_path=args.land_cover,
        mapping_path=args.roughness_mapping,
        gradient_height_m=args.gradient_height_m,
    )
    timesteps = None
    if args.wind_timesteps is not None:
        timesteps = (
            WindFieldSet.open(args.wind_timesteps) if args.wind_timesteps.exists()
            else initialize_wind_fields(args.wind_timesteps, trackset, grid)
        )
    return compute_winds(
        trackset, grid, downscaling=downscaling,
        output=(
            WindFootprintSet.open(args.wind_fields) if args.wind_fields.exists()
            else initialize_wind_footprints(args.wind_fields, trackset, grid)
        ),
        timestep_output=timesteps,
        interpolation_frequency=args.interp_temp_freq or "1h",
        resume=True,
        show_progress=True,
        **compute_kwargs,
    )

if __name__ == "__main__":
    main()
