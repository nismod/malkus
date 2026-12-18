"""Save hindcast wind vectors at grid cells with Weather Underground observations."""

from __future__ import annotations

import argparse
import errno
from functools import partial
import logging
import math
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tqdm import tqdm
import zarr

from malkus import RegularGrid, SurfaceRoughness, TrackSet, TrackSource, WindFieldSet, WindLevel, initialize_wind_fields
from malkus.hazard.fields import VECTOR_VARIABLES, _initialize_event_vectors, _iter_surface_vectors
from malkus.hazard.grid.grid import PointCloud
from malkus.wind.evaluate import evaluate_at_points
from malkus.wind.interpolate import derive_track_motion, interpolate_track
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M, DEFAULT_SURF_TO_GRAD, validate_surf_to_grad
from malkus.wind.profiles import holland_1980


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path, help="IBTrACS track Parquet file")
    parser.add_argument("--station-observations", required=True, type=Path,
                        help="Location with observations.all.parquet, or a root containing location subfolders")
    parser.add_argument("--output", required=True, type=Path, help="Output wind timestep Zarr store")
    parser.add_argument("--bbox", required=True, nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--grid-resolution-deg", required=True, type=float)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--scenario", default="none")
    parser.add_argument("--gcm", default="none")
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
        if not math.isfinite(args.grid_resolution_deg) or args.grid_resolution_deg <= 0:
            raise ValueError("--grid-resolution-deg must be finite and positive")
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


def _station_cells(root: Path, grid: RegularGrid) -> pd.DataFrame:
    archive = root / "observations.all.parquet"
    archives = [archive] if archive.is_file() else sorted(root.glob("*/observations.all.parquet"))
    if not archives:
        raise FileNotFoundError(f"No Weather Underground observation archives under {root}")

    west, south, east, north = grid.bbox
    filters = [
        ("lat", ">=", max(south, -90)), ("lat", "<=", min(north, 90)),
        ("lon", ">=", max(west, -180)), ("lon", "<=", min(east, 180)),
        ("qcStatus", "in", [-1, 1]), ("metric.windspeedAvg", ">=", 0),
    ]
    locations = []
    columns = ["stationID", "lat", "lon", "obsTimeUtc", "metric.windspeedAvg"]
    for path in archives:
        reports = pd.read_parquet(path, columns=columns, filters=filters)
        valid = reports["obsTimeUtc"].notna() & np.isfinite(reports["metric.windspeedAvg"])
        stations = reports.loc[valid, ["stationID", "lat", "lon"]].dropna().drop_duplicates()
        logging.info("%s: %d stations with usable coordinates", path.parent.name, stations["stationID"].nunique())
        locations.append(stations)
    stations = pd.concat(locations, ignore_index=True)
    if stations.empty:
        raise ValueError("No usable station locations inside the wind grid")
    lat_index = pd.Index(grid.lats).get_indexer(stations["lat"], method="nearest")
    lon_index = pd.Index(grid.lons).get_indexer(stations["lon"], method="nearest")
    stations["point"] = np.ravel_multi_index((lat_index, lon_index), grid.shape)
    return stations[["stationID", "point"]].drop_duplicates()


def _evaluate_event(job, *, points, factors, evaluator, frequency):
    event_id, track = job
    track = derive_track_motion(interpolate_track(track, frequency))
    vectors = np.stack(list(_iter_surface_vectors(track, points, evaluator, factors, 1_000_000)))
    return event_id, track["time_utc"], track["year"].iloc[0], vectors


def _write_events(fields, results, *, lat_index, lon_index):
    root = zarr.open_group(fields.path, mode="r+")
    event_indices = {event_id: index for index, event_id in enumerate(fields.event_ids)}
    attrs = {name: value for name, value in root.attrs.items() if name not in {"sampled_cell_ids", "station_points"}}
    grid = fields.grid
    for event_id, times, year, vectors in tqdm(
        results, total=len(event_indices), desc="Evaluating station winds", unit="storm", mininterval=1.0,
    ):
        index = event_indices[event_id]
        group = _initialize_event_vectors(
            root, index, event_id, grid, time_utc=times, year=year, attrs=attrs, sampled=True,
        )
        for component, name in enumerate(VECTOR_VARIABLES):
            array = group[name]
            for cell, (i, j) in enumerate(zip(lat_index, lon_index)):
                array[:, i, j] = vectors[:, component, cell]
        root["computed"][index] = True


def _publish_store(temporary: Path, output: Path) -> None:
    """Replace a previous station store after the new store has been written."""

    backup = temporary.with_name("previous.zarr")
    if output.exists():
        if WindFieldSet.open(output).sampled_cell_ids is None:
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
    grid = RegularGrid.from_bbox(bbox, args.grid_resolution_deg)
    stations = _station_cells(args.station_observations, grid)
    point_ids = np.sort(stations["point"].unique()).astype(np.int64)
    lat_index, lon_index = np.unravel_index(point_ids, grid.shape)
    points = PointCloud(grid.lats[lat_index], grid.lons[lon_index])
    logging.info("Evaluating %d grid cells for %d stations", len(point_ids), stations["stationID"].nunique())

    trackset = TrackSet.read_parquet(
        [args.tracks], source=TrackSource.IBTRACS, wind_level=WindLevel(args.input_wind_level),
        metadata={"epoch": args.epoch, "scenario": args.scenario, "gcm": args.gcm},
        bbox=bbox, search_radius_deg=3.0,
    )
    event_count = len(trackset.track_ids)
    if not event_count:
        raise ValueError("No IBTrACS events selected by the wind bounding box")
    logging.info("Selected %d IBTrACS storms at %s resolution", event_count, args.interp_temp_freq)
    factors = None
    if args.land_cover is not None:
        downscaling = SurfaceRoughness(args.land_cover, args.roughness_mapping, gradient_height_m=args.gradient_height_m)
        factors = np.asarray(downscaling(grid, cells=(lat_index, lon_index)), dtype=np.float32)

    reference = trackset.require_wind_speed_reference()
    evaluator = partial(
        evaluate_at_points, profile=holland_1980, wind_level=trackset.wind_level,
        wind_speed_reference=reference, surf_to_grad=args.surf_to_grad, return_components=True,
    )
    worker = partial(
        _evaluate_event, points=points, factors=factors, evaluator=evaluator, frequency=args.interp_temp_freq,
    )
    metadata = {
        "station_points": stations.groupby("stationID")["point"].agg(list).to_dict(),
        "interpolation_frequency": args.interp_temp_freq,
        "input_wind_level": trackset.wind_level.value,
        "input_wind_speed_reference": reference.value,
        "wind_profile": holland_1980.name,
        "surf_to_grad": args.surf_to_grad,
        "gradient_height_m": args.gradient_height_m,
        "land_cover_path": str(args.land_cover) if args.land_cover else None,
        "mapping_path": str(args.roughness_mapping) if args.roughness_mapping else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "hindcast.zarr"
        fields = initialize_wind_fields(
            temporary, trackset, grid, metadata=metadata, sampled_cell_ids=point_ids,
        )
        write = partial(_write_events, fields, lat_index=lat_index, lon_index=lon_index)
        workers = min(args.max_cpus, event_count)
        if workers == 1:
            write(map(worker, trackset.iter_tracks()))
        else:
            with mp.get_context("spawn").Pool(workers) as pool:
                write(pool.imap_unordered(worker, trackset.iter_tracks()))
        fields.require_complete()
        _publish_store(temporary, args.output)
    logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
