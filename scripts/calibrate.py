"""Calibrate gradient height against hourly ISD airport winds and IBTrACS.

Use --max-cpus to evaluate candidate heights in parallel. The default is 1.
"""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import argparse
import json
import logging
from pathlib import Path

import numpy as np

from malkus import TrackSet
from malkus.calibration.height import (
    StationWindModel, calibrate, match_observations,
)
from malkus.hazard.grid.grid import PointCloud
from malkus.calibration.isd import airport_stations, load_observations
from malkus.calibration.settings import CalibrationSettings
from malkus.tracks.intensity import SAFFIR_SIMPSON_MIN_WIND_KT
from malkus.wind.downscale.roughness import DEFAULT_POINT_ROUGHNESS_WIDTH_DEG, roughness_at_points
from malkus.wind.levels import validate_surf_to_grad


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = CalibrationSettings()
    land_cover_dir = Path("data/in/land_cover/gwa4_esa_world_cover_2021_50m")
    parser.add_argument("--tracks", type=Path, default=Path(
        "data/in/tracks/lesser-antilles/source-ibtracs_epoch-2020_scenario-none_gcm-none/tracks.geoparquet",
    ))
    parser.add_argument("--bbox", nargs=4, type=float, default=(-65, 10, -58, 20),
                        metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--land-cover", type=Path,
                        default=land_cover_dir / "GWA4_ESA_WorldCover_2021_50m.tif")
    parser.add_argument("--roughness-mapping", type=Path,
                        default=land_cover_dir / "land_cover_to_surface_roughness.csv")
    parser.add_argument("--roughness-resolution-deg", type=float, default=DEFAULT_POINT_ROUGHNESS_WIDTH_DEG,
                        help="Width in degrees of the roughness window centred on each airport (default: 10 arcseconds)")
    parser.add_argument("--h-values", nargs="+", type=float, help="Candidate heights in metres (default: 10–2000, log spaced)")
    parser.add_argument("--max-cpus", type=int, default=1,
                        help="Maximum worker processes for the candidate height scan (default: 1)")
    parser.add_argument("--max-distance-km", type=float, default=defaults.max_distance_km,
                        help=f"Closest-approach cutoff in km (default: {defaults.max_distance_km:g})")
    parser.add_argument("--min-storm-category", type=int, choices=tuple(SAFFIR_SIMPSON_MIN_WIND_KT),
                        help="Minimum track intensity at closest approach (0: tropical storm, 1–5: Saffir–Simpson category)")
    parser.add_argument("--window-hours", type=float, default=defaults.window_hours,
                        help=f"Time-window half-width in hours (default: {defaults.window_hours:g})")
    parser.add_argument("--minimum-observations", type=int, default=defaults.minimum_observations,
                        help=f"Minimum valid paired observations per station-event (default: {defaults.minimum_observations})")
    parser.add_argument("--observation-floor-ms", type=float, default=defaults.observation_floor_ms,
                        help=f"Minimum observed wind speed in m/s; must be positive (default: {defaults.observation_floor_ms:g})")
    parser.add_argument("--surf-to-grad", type=float, default=defaults.surf_to_grad,
                        help=f"Surface-to-gradient multiplier Vgradient / Vsurface (default: 1/0.85 = {defaults.surf_to_grad:g})")
    parser.add_argument("--response", choices=["mean", "peak"], default="mean",
                        help="Primary calibration response (both are fitted; default: mean)")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/in/observations/noaa-isd"))
    parser.add_argument("--name", help="Region name for results under data/out/NAME/calibration")
    parser.add_argument("--output-dir", help="Full destination for calibration results")
    args = parser.parse_args()
    if args.output_dir is None:
        if args.name is None:
            parser.error("provide --name or an explicit --output-dir")
        if args.name in ("", ".", "..") or "/" in args.name:
            parser.error("--name must be a single directory name")
        args.output_dir = Path("data/out") / args.name / "calibration"
    else:
        if not args.output_dir:
            parser.error("--output-dir must be nonempty")
        args.output_dir = Path(args.output_dir)
    heights = np.asarray(args.h_values if args.h_values is not None else np.geomspace(10, 2000, 21))
    heights = np.unique(heights)
    if len(heights) < 2 or not np.isfinite(heights).all() or (heights < 10).any():
        parser.error("Provide at least two finite candidate heights, all at least 10 m")
    try:
        validate_surf_to_grad(args.surf_to_grad)
    except ValueError as error:
        parser.error(str(error))
    for name in ("max_distance_km", "window_hours", "observation_floor_ms"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive")
    if args.minimum_observations < 1:
        parser.error("minimum-observations must be at least one")
    if args.max_cpus < 1:
        parser.error("--max-cpus must be at least one")
    args.settings = replace(
        defaults, max_distance_km=args.max_distance_km, window_hours=args.window_hours,
        minimum_observations=args.minimum_observations,
        observation_floor_ms=args.observation_floor_ms, surf_to_grad=args.surf_to_grad,
        min_storm_category=args.min_storm_category,
    )
    args.heights = heights
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = args.settings
    summary = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "settings": asdict(settings), "candidate_heights_m": args.heights.tolist(),
        "bbox": list(args.bbox), "roughness_resolution_deg": args.roughness_resolution_deg,
        "roughness_sampling": "point_centred",
        "inputs": {name: str(getattr(args, name).resolve()) for name in (
            "tracks", "land_cover", "roughness_mapping", "cache_dir",
        )},
        "wind_profile": "holland_1980", "interpolation_frequency": "1h",
        "observation_matching": "nearest routine report per UTC hour; hourly model components interpolated to report time",
        "uncertainty": "Approximate delta-method interval conditional on the fitted local slope; no bootstrap",
        "interpretation": "Effective model height; observation averaging conventions are not converted",
        "production_defaults_updated": False,
    }

    def write_summary():
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    write_summary()
    try:
        tracks = TrackSet.read_parquet(args.tracks, source="ibtracs")
        if tracks.tracks.empty:
            raise ValueError("No IBTrACS tracks to calibrate")
        stations = airport_stations(
            args.cache_dir, tuple(args.bbox), tracks.tracks.time_utc.min(), tracks.tracks.time_utc.max(),
        )
        if stations.empty:
            raise ValueError("No airport stations overlap the selected region and dates")
        points = PointCloud(stations.lat.to_numpy(), stations.lon.to_numpy())
        roughness = roughness_at_points(
            args.land_cover, args.roughness_mapping, points, width_deg=args.roughness_resolution_deg,
        )
        stations = stations.assign(roughness_length_m=roughness)
        stations.to_csv(args.output_dir / "stations.csv", index=False)
        logging.info("Preparing %d historic events and %d airport stations", len(tracks.track_ids), len(stations))
        model = StationWindModel.from_trackset(tracks, stations, settings)
        windows = model.windows()
        windows.to_parquet(args.output_dir / "windows.parquet", index=False)
        summary.update(candidate_events=len(model.tracks), candidate_stations=len(stations), candidate_pairs=len(windows),
                       input_wind_level=tracks.wind_level.value,
                       input_wind_speed_reference=tracks.require_wind_speed_reference().value)
        write_summary()
        logging.info("%d event-station windows pass the %.0f km closest-approach selection", len(windows), settings.max_distance_km)
        if windows.empty:
            if settings.min_storm_category is not None:
                raise ValueError("No storm–station pairs meet the distance, record period and minimum storm category criteria")
            raise ValueError("No tracks pass within the station distance cutoff during its period of record")
        observations = load_observations(windows, args.cache_dir)
        matched = match_observations(windows, observations)
        summary["available_matched_reports"] = len(matched)
        hourly, pairs, scan, results = calibrate(
            model, matched, args.heights, primary_response=args.response, max_cpus=args.max_cpus,
        )
        hourly.to_parquet(args.output_dir / "matched_hourly.parquet", index=False)
        pairs.to_parquet(args.output_dir / "event_station.parquet", index=False)
        scan.to_csv(args.output_dir / "height_scan.csv", index=False)
        summary.update(results)
        logging.info("%d matched hours, %d event-station pairs, %d events, %d stations",
                     results["matched_hours"], results["event_station_pairs"], results["events"], results["stations"])
        for response, estimate in results["estimates"].items():
            logging.info("%s fit:\n%s", response, json.dumps(estimate, indent=2))
    except Exception as error:
        summary.update(status="error", error=str(error))
        logging.exception("Calibration did not complete")
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_summary()
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
