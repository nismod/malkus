"""
Render event wind footprints with coastlines, track overlays and storm names when available.

Use observations within the buffered map where available. Events whose raw
tracks lie entirely outside that buffer use all available observations for
ranking and track overlays.

Example usage:

$ pixi run python scripts/plot_track_footprints.py \
    data/in/tracks/CHAZ_SSP-585_GCM-UKESM1-0-LL_epoch-2010/tracks.geoparquet \
    data/out/lesser-antilles/wind_footprints/chaz_SSP585_UKESM1-0-LL_2010.zarr \
    data/out/lesser-antilles/wind_footprints/chaz_SSP585_UKESM1-0-LL_2010_track-plots \
    --most-intense \
    --max-tracks 100 \
    --max-cpus 16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import logging
import multiprocessing as mp
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import AutoLocator, MultipleLocator
import numpy as np
import pandas as pd
import geopandas as gpd
from pyarrow.dataset import dataset
from tqdm import tqdm

from malkus import WindFootprintSet
from malkus.hazard.footprint import WIND_VARIABLE
from malkus.wind.plotting import (
    WIND_MAP_FIGSIZE, add_map_colorbar, load_coastlines, storm_names_by_id, wind_speed_style,
)


TRACK_SEARCH_RADIUS_DEG = 2.0

_WORKER_DATA = None
_WORKER_EVENT_INDICES = None
_WORKER_EXTENT = None
_WORKER_COASTLINES = ()


def _initialise_worker(footprint_path: str, bounds: tuple, coastlines: tuple[np.ndarray, ...]) -> None:
    global _WORKER_DATA, _WORKER_EVENT_INDICES, _WORKER_EXTENT, _WORKER_COASTLINES
    data = WindFootprintSet.open(footprint_path).data
    _WORKER_DATA = data[WIND_VARIABLE]
    event_ids = data["event"].values.astype(str)
    _WORKER_EVENT_INDICES = {event_id: index for index, event_id in enumerate(event_ids)}
    west, south, east, north = bounds
    _WORKER_EXTENT = [west, east, south, north]
    _WORKER_COASTLINES = coastlines


def _safe_filename(track_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(track_id)).strip("._")
    return name or "track"


def _raw_observations_for_field(
    raw: pd.DataFrame,
    bounds: tuple[float, float, float, float],
) -> pd.DataFrame:
    """Keep nearby observations, or the full available track for off-map events."""

    west, south, east, north = bounds
    nearby = (
        raw["lon"].between(west - TRACK_SEARCH_RADIUS_DEG, east + TRACK_SEARCH_RADIUS_DEG)
        & raw["lat"].between(south - TRACK_SEARCH_RADIUS_DEG, north + TRACK_SEARCH_RADIUS_DEG)
    )
    track_ids = raw["track_id"].astype(str)
    off_map = ~track_ids.isin(track_ids[nearby].unique())
    if off_map.any():
        logging.info(
            "Using all available raw observations for %d tracks outside the %.1f-degree map buffer",
            track_ids[off_map].nunique(), TRACK_SEARCH_RADIUS_DEG,
        )
    return raw.loc[nearby | off_map].copy()


def _set_equal_map_tick_resolution(axis, extent: list[float]) -> None:
    """Use the coarsest automatic tick spacing for both map axes."""

    x_ticks = AutoLocator().tick_values(extent[0], extent[1])
    y_ticks = AutoLocator().tick_values(extent[2], extent[3])
    x_step = np.median(np.diff(x_ticks))
    y_step = np.median(np.diff(y_ticks))
    axis.xaxis.set_major_locator(MultipleLocator(max(x_step, y_step)))
    axis.yaxis.set_major_locator(MultipleLocator(max(x_step, y_step)))


def _render_track(
    track_id: str,
    storm_name: str | None,
    track_records: list[dict],
    output_directory: str,
) -> tuple[str, str]:
    if _WORKER_DATA is None or _WORKER_EVENT_INDICES is None:
        raise RuntimeError("Track-footprint worker was not initialized")
    event_index = _WORKER_EVENT_INDICES[track_id]
    field = np.asarray(_WORKER_DATA.isel(event=event_index).values, dtype=np.float32)
    track = pd.DataFrame(track_records)

    fig, map_axis = plt.subplots(figsize=WIND_MAP_FIGSIZE, layout="constrained")
    extent = _WORKER_EXTENT
    cmap, norm = wind_speed_style()
    image = map_axis.imshow(
        field,
        origin="lower",
        extent=extent,
        cmap=cmap,
        norm=norm,
    )
    if _WORKER_COASTLINES:
        map_axis.add_collection(LineCollection(_WORKER_COASTLINES, colors="black", linewidths=0.9, zorder=2))
    map_axis.plot(track["lon"], track["lat"], color="cyan", linewidth=1.5)
    map_axis.scatter(
        track["lon"],
        track["lat"],
        color="white",
        edgecolor="black",
        linewidth=0.3,
        s=12,
        zorder=3,
    )
    map_axis.grid(which="both", alpha=0.2)
    map_axis.set_xlim(extent[0], extent[1])
    map_axis.set_ylim(extent[2], extent[3])
    _set_equal_map_tick_resolution(map_axis, extent)
    map_axis.set_aspect("equal")
    map_axis.set_xlabel("Longitude [deg]")
    map_axis.set_ylabel("Latitude [deg]")
    add_map_colorbar(map_axis, image, label=r"Maximum wind speed [m s$^{-1}$]")

    map_axis.set_title(f"{storm_name} ({track_id})" if storm_name else track_id)
    output_path = Path(output_directory) / f"{_safe_filename(track_id)}.png"
    fig.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    return track_id, str(output_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_tracks", type=Path, help="Raw track Parquet or GeoParquet file")
    parser.add_argument("footprints", type=Path, help="Complete wind-footprint Zarr store")
    parser.add_argument("output_directory", type=Path, help="Directory for per-track PNG files")
    parser.add_argument("--coastlines", type=Path, help="EPSG:4326 coastline vector file (default: Natural Earth 1:10m)")
    parser.add_argument("--max-tracks", type=int, default=None, help="Maximum tracks to render")
    parser.add_argument(
        "--most-intense",
        action="store_true",
        help=(
            "Rank tracks by peak raw wind within the buffered wind field; "
            "use all available observations for tracks outside the buffer"
        ),
    )
    parser.add_argument(
        "--max-cpus", type=int, default=1, help="Maximum worker processes (default: 1)"
    )
    args = parser.parse_args()
    if args.max_cpus < 1 or (args.max_tracks is not None and args.max_tracks < 1):
        parser.error("max-cpus and max-tracks must be positive")
    return args


def main() -> None:
    logging.basicConfig(format="%(asctime)s %(process)d %(filename)s %(message)s", level=logging.INFO)
    started = datetime.now()
    logging.info("Creating wind footprint plots with track overlays")

    args = _parse_args()
    available_columns = set(dataset(args.raw_tracks, format="parquet").schema.names)
    columns = ["track_id"]
    if args.most_intense:
        columns.append("max_wind_speed_ms")
    missing = set(columns).difference(available_columns)
    if missing:
        raise ValueError(f"Raw tracks are missing columns: {sorted(missing)}")
    if "name" in available_columns:
        columns.append("name")
    if {"lat", "lon"} <= available_columns:
        raw = pd.read_parquet(args.raw_tracks, columns=[*columns, "lat", "lon"])
    elif "geometry" in available_columns:
        raw = gpd.read_parquet(args.raw_tracks, columns=[*columns, "geometry"])
        raw["lon"] = raw.geometry.x
        raw["lat"] = raw.geometry.y
        raw = pd.DataFrame(raw.drop(columns="geometry"))
    else:
        raise ValueError("Raw tracks must contain lat/lon or point geometry")

    footprints = WindFootprintSet.open(args.footprints)
    footprints.require_complete()
    data = footprints.data
    event_ids = data["event"].values.astype(str)
    event_indices = {event_id: index for index, event_id in enumerate(event_ids)}
    field_min_lon = float(data["lon"].values.min())
    field_max_lon = float(data["lon"].values.max())
    field_min_lat = float(data["lat"].values.min())
    field_max_lat = float(data["lat"].values.max())
    raw_track_ids = raw["track_id"].astype(str).drop_duplicates().tolist()
    candidate_ids = [track_id for track_id in raw_track_ids if track_id in event_indices]
    candidate_raw = raw[raw["track_id"].astype(str).isin(candidate_ids)].copy()
    storm_names = storm_names_by_id(candidate_raw)
    candidate_raw = _raw_observations_for_field(
        candidate_raw,
        (field_min_lon, field_min_lat, field_max_lon, field_max_lat),
    )
    if args.most_intense:
        peak_winds = (
            candidate_raw.assign(_track_id=candidate_raw["track_id"].astype(str))
            .groupby("_track_id")["max_wind_speed_ms"]
            .max()
        )
        track_ids = sorted(candidate_ids, key=lambda track_id: -peak_winds.get(track_id, -np.inf))
    else:
        track_ids = candidate_ids
    if not track_ids:
        raise ValueError("No raw track IDs match events in the footprint store")
    if args.max_tracks is not None:
        track_ids = track_ids[: args.max_tracks]

    output_names = [_safe_filename(track_id) for track_id in track_ids]
    if len(set(output_names)) != len(output_names):
        raise ValueError("Track IDs collide after filename sanitization")
    args.output_directory.mkdir(parents=True, exist_ok=True)

    selected_ids = set(track_ids)
    raw_selected = candidate_raw[candidate_raw["track_id"].astype(str).isin(selected_ids)].copy()
    track_groups = {
        str(track_id): group[["lat", "lon"]].to_dict("records")
        for track_id, group in raw_selected.groupby("track_id", sort=False)
    }
    missing_raw = [track_id for track_id in track_ids if track_id not in track_groups]
    if missing_raw:
        raise ValueError(f"Tracks have no raw observations: {missing_raw[:5]}")

    bounds = footprints.grid.bbox
    coastlines = load_coastlines(args.coastlines, bounds)
    worker_count = min(args.max_cpus, len(track_ids))
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
        initializer=_initialise_worker,
        initargs=(str(args.footprints), bounds, coastlines),
    ) as executor:
        futures = [
            executor.submit(
                _render_track,
                track_id,
                storm_names.get(track_id),
                track_groups[track_id],
                str(args.output_directory),
            )
            for track_id in track_ids
        ]
        with tqdm(total=len(futures), desc="Rendering images") as progress:
            for future in as_completed(futures):
                future.result()
                progress.update(1)

    logging.info("Completed in %s", datetime.now() - started)


if __name__ == "__main__":
    main()
