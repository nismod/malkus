#!/usr/bin/env python3
"""Download Weather Underground station-days during nearby IBTrACS passages."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
import fcntl
import gzip
from itertools import product
import json
import logging
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from malkus import TrackSet
from malkus.wind.interpolate import MAX_INTERPOLATION_GAP


API_ROOT = "https://api.weather.com"
IBTRACS_ROOT = Path("data/in/tracks/global")
EARTH_RADIUS_KM = 6371.0
OUTPUT_ROOT = Path("data/in/observations/weather-underground")
STATION_ID = re.compile(r"[A-Z0-9_-]+")
RETRYABLE = {408, 429, 500, 502, 503, 504}
WIND_COLUMNS = [
    f"metric.{quantity}{stat}"
    for quantity in ("windspeed", "windgust")
    for stat in ("Avg", "High", "Low")
]
REPORT_SCHEMA = pa.schema([
    ("stationID", pa.string()),
    ("tz", pa.string()),
    ("obsTimeUtc", pa.timestamp("ns", tz="UTC")),
    ("lat", pa.float64()),
    ("lon", pa.float64()),
    ("qcStatus", pa.int64()),
    ("winddirAvg", pa.float64()),
    *((column, pa.float64()) for column in WIND_COLUMNS),
])
logger = logging.getLogger(__name__)


class WeatherAPI:
    def __init__(self, key: str, delay: float):
        self.key = key
        self.delay = delay
        self.next_request = 0.0

    def get(self, endpoint: str, **params) -> dict | None:
        url = f"{API_ROOT}{endpoint}?{urlencode(dict(params, format='json', apiKey=self.key))}"
        for attempt in range(4):
            sleep(max(0, self.next_request - monotonic()))
            self.next_request = monotonic() + self.delay
            retry_after = None
            try:
                with urlopen(url, timeout=45) as response:
                    if response.status == 204:
                        return None
                    payload = json.load(response)
                    if not isinstance(payload, dict):
                        raise ValueError("Expected a JSON object")
                    return payload
            except HTTPError as error:
                with error:
                    status = error.code
                    retry_after = error.headers.get("Retry-After") if error.headers else None
                if status == 404:
                    return None
                message = f"{endpoint} returned HTTP {status}"
                if status in (401, 403):
                    raise RuntimeError(f"{message}. Check your API key and access to this endpoint.") from None
                if status not in RETRYABLE:
                    raise RuntimeError(message) from None
            except (URLError, TimeoutError):
                message = f"Connection failed for {endpoint}"
            except (ValueError, UnicodeError):
                raise RuntimeError(f"{endpoint} returned an invalid JSON response") from None

            if attempt == 3:
                raise RuntimeError(f"{message} after four attempts")
            backoff = 2 ** attempt
            if retry_after:
                try:
                    seconds = int(retry_after)
                except ValueError:
                    try:
                        seconds = (parsedate_to_datetime(retry_after) - datetime.now(UTC)).total_seconds()
                    except (TypeError, ValueError, OverflowError):
                        seconds = 0
                backoff = max(backoff, seconds)
            self.next_request = max(self.next_request, monotonic() + backoff)
            logger.warning("%s. Retrying in %.1f seconds", message, backoff)


def discover_stations(api: WeatherAPI, bboxes: list[tuple[float, ...]]) -> dict[str, tuple[float, float]]:
    """Sample the boxes with overlapping nearest-station queries."""
    stations = {}
    for west, south, east, north in bboxes:
        n_lon = 1 + math.ceil((east - west) / 0.18)
        n_lat = 1 + math.ceil((north - south) / 0.18)
        logger.info("Searching bbox %s for stations (%s queries)", (west, south, east, north), n_lon * n_lat)
        for lat, lon in product(np.linspace(south, north, n_lat), np.linspace(west, east, n_lon)):
            payload = api.get("/v3/location/near", geocode=f"{lat:.5f},{lon:.5f}", product="pws")
            if payload is None:
                continue
            try:
                location = payload["location"]
                ids = location["stationId"]
                lats = location["latitude"]
                lons = location["longitude"]
                rows = [(ids, lats, lons)] if isinstance(ids, str) else zip(ids, lats, lons, strict=True)
                for station, station_lat, station_lon in rows:
                    if (
                        isinstance(station, str)
                        and STATION_ID.fullmatch(station)
                        and station_lat is not None
                        and station_lon is not None
                        and south <= station_lat <= north
                        and west <= station_lon <= east
                    ):
                        stations[station] = station_lat, station_lon
            except (KeyError, TypeError, ValueError):
                raise RuntimeError("Unexpected response from the PWS station search") from None
    return stations


def latest_ibtracs() -> Path:
    catalogues = []
    for path in IBTRACS_ROOT.glob("source-ibtracs_epoch-*_scenario-none_gcm-none/tracks.geoparquet"):
        epoch = path.parent.name.split("_")[1].removeprefix("epoch-")
        if epoch.isdecimal() and path.is_file():
            catalogues.append((int(epoch), path))
    if not catalogues:
        raise RuntimeError(f"No global IBTrACS catalogue under {IBTRACS_ROOT}. Supply --tracks.")
    return max(catalogues)[1]


def unit_vectors(lon, lat) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def passage_windows(
    tracks: TrackSet, lat: float, lon: float, radius_km: float,
) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Return intervals inside the station radius, including between IBTrACS fixes."""
    track = tracks.tracks
    ids = track["track_id"].to_numpy()
    times = pd.DatetimeIndex(track["time_utc"])
    positions = unit_vectors(track["lon"].to_numpy(), track["lat"].to_numpy())
    station = unit_vectors(lon, lat)
    limit = np.cos(min(radius_km / EARTH_RADIUS_KM, np.pi))
    inside = positions @ station >= limit
    windows = [(ids[i], times[i], times[i]) for i in np.flatnonzero(inside)]

    duration = times[1:] - times[:-1]
    i = np.flatnonzero((ids[:-1] == ids[1:]) & (duration <= MAX_INTERPOLATION_GAP))
    starts, ends = positions[i], positions[i + 1]
    normals = np.cross(starts, ends)
    sine = np.linalg.norm(normals, axis=1)
    cosine = np.einsum("ij,ij->i", starts, ends)
    stationary = (sine < 1e-12) & (cosine > 0) & inside[i]
    windows.extend((ids[index], times[index], times[index + 1]) for index in i[stationary])

    moving = sine >= 1e-12
    i = i[moving]
    arc = np.arctan2(sine[moving], cosine[moving])
    tangent = np.cross(normals[moving] / sine[moving, None], starts[moving])

    # Along a great-circle segment the station dot product is A*cos(s) + B*sin(s).
    # Its crossing angles bound the times inside the radius.
    a, b = starts[moving] @ station, tangent @ station
    ratio = limit / np.maximum(np.hypot(a, b), np.finfo(float).tiny)
    centre = np.arctan2(b, a)
    width = np.arccos(np.clip(ratio, -1, 1))
    for turn in (-2 * np.pi, 0, 2 * np.pi):
        enter = np.maximum(centre + turn - width, 0)
        leave = np.minimum(centre + turn + width, arc)
        hit = (ratio <= 1) & (enter <= leave)
        for index, first, last in zip(i[hit], enter[hit] / arc[hit], leave[hit] / arc[hit], strict=True):
            windows.append((ids[index], times[index] + duration[index] * first,
                            times[index] + duration[index] * last))
    return windows


def station_timezone(api: WeatherAPI, station: str, lat: float, lon: float) -> ZoneInfo:
    payload = api.get("/v3/location/point", geocode=f"{lat:.6f},{lon:.6f}", language="en-US")
    try:
        return ZoneInfo(payload["location"]["ianaTimeZone"])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError(f"No time zone found for {station}. Supply --timezone.") from None


def schedule_history(
    api: WeatherAPI, stations: dict[str, tuple[float, float]], tracks: TrackSet, radius_km: float,
    timezone: ZoneInfo | None, start: date | None, end: date | None,
) -> dict[str, dict[date, set[str]]]:
    schedule = {}
    for station, (lat, lon) in sorted(stations.items()):
        windows = passage_windows(tracks, lat, lon, radius_km)
        if not windows:
            logger.info("%s: no IBTrACS passages within %g km", station, radius_km)
            continue
        zone = timezone or station_timezone(api, station, lat, lon)
        days = {}
        for event, first, last in windows:
            first_day = first.tz_convert(zone).date()
            last_day = last.tz_convert(zone).date()
            if start is not None:
                first_day = max(first_day, start)
            if end is not None:
                last_day = min(last_day, end)
            for offset in range((last_day - first_day).days + 1):
                days.setdefault(first_day + timedelta(days=offset), set()).add(event)
        events = set().union(*days.values())
        logger.info("%s (%s): %s storms within %g km, %s station-days",
                    station, zone, len(events), radius_km, len(days))
        if days:
            schedule[station] = days
    return schedule


def fetch_history(api: WeatherAPI, schedule: dict[str, dict[date, set[str]]], cache: Path) -> None:
    downloads = []
    for station, days in schedule.items():
        station_dir = cache / station
        station_dir.mkdir(parents=True, exist_ok=True)
        pending = [(day, station_dir / f"{day.isoformat()}.json.gz") for day in sorted(days)]
        pending = [(day, path) for day, path in pending if not path.is_file()]
        logger.info("%s: skipping %s cached dates, requesting %s", station, len(days) - len(pending), len(pending))
        downloads.extend((station, day, path) for day, path in pending)
    if not downloads:
        return

    with logging_redirect_tqdm(), tqdm(
        downloads, desc="Downloading station history", unit="day", disable=None,
    ) as progress:
        for station, day, destination in progress:
            progress.set_postfix_str(station, refresh=False)
            payload = api.get(
                "/v2/pws/history/all", stationId=station, date=day.strftime("%Y%m%d"),
                units="m", numericPrecision="decimal",
            )
            records = [] if payload is None else payload.get("observations")
            if not isinstance(records, list):
                raise RuntimeError(f"Unexpected PWS history response for {station} on {day}")
            with TemporaryDirectory(dir=station_dir) as temporary:
                staged = Path(temporary) / destination.name
                with gzip.open(staged, "wt", encoding="utf-8") as output:
                    json.dump(records, output)
                staged.replace(destination)


def export_archive(cache: Path, output: Path, bboxes: list[tuple[float, ...]]) -> None:
    """Stream cached reports into the notebook's Parquet and GeoPackage inputs."""
    stations = {}
    report_count = 0
    with TemporaryDirectory(dir=output) as temporary:
        parquet = Path(temporary) / "observations.all.parquet"
        gpkg = Path(temporary) / "stations.gpkg"
        with pq.ParquetWriter(parquet, REPORT_SCHEMA) as writer:
            for station_dir in sorted(path for path in cache.iterdir() if path.is_dir()):
                seen_times = set()
                latest = None
                for day in sorted(station_dir.glob("*.json.gz")):
                    with gzip.open(day, "rt", encoding="utf-8") as source:
                        records = json.load(source)
                    if not records:
                        continue
                    frame = pd.json_normalize(records).reindex(columns=REPORT_SCHEMA.names)
                    frame["obsTimeUtc"] = pd.to_datetime(frame["obsTimeUtc"], utc=True, format="mixed", errors="coerce")
                    for column in ("lat", "lon", "winddirAvg", "qcStatus", *WIND_COLUMNS):
                        frame[column] = pd.to_numeric(frame[column], errors="coerce")
                    in_region = pd.Series(False, index=frame.index)
                    for west, south, east, north in bboxes:
                        in_region |= frame["lon"].between(west, east) & frame["lat"].between(south, north)
                    frame = frame.loc[
                        in_region & frame["stationID"].eq(station_dir.name) & frame["obsTimeUtc"].notna()
                    ].drop_duplicates(subset="obsTimeUtc")
                    frame = frame.loc[[timestamp not in seen_times for timestamp in frame["obsTimeUtc"]]]
                    if frame.empty:
                        continue
                    seen_times.update(frame["obsTimeUtc"])
                    frame["qcStatus"] = frame["qcStatus"].astype("Int64")
                    writer.write_table(pa.Table.from_pandas(frame, schema=REPORT_SCHEMA, preserve_index=False))
                    report_count += len(frame)
                    recent = frame.loc[frame["obsTimeUtc"].idxmax()]
                    if latest is None or recent["obsTimeUtc"] > latest["obsTimeUtc"]:
                        latest = recent
                if latest is not None:
                    stations[station_dir.name] = latest[["stationID", "tz", "lat", "lon"]].to_dict()
        if not stations:
            logger.info("No cached observations are within the selected bounding boxes")
            return
        inventory = pd.DataFrame(stations.values())
        gpd.GeoDataFrame(
            inventory, geometry=gpd.points_from_xy(inventory["lon"], inventory["lat"]), crs="EPSG:4326",
        ).to_file(gpkg, layer="stations", driver="GPKG", index=False)
        parquet.replace(output / parquet.name)
        gpkg.replace(output / gpkg.name)
    logger.info("Wrote %s observations from %s stations to %s", report_count, len(stations), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Reads an authorized key from WU_API_KEY.")
    parser.add_argument("--name", required=True, help=f"Location directory under {OUTPUT_ROOT}")
    parser.add_argument("--bbox", nargs=4, type=float, action="append", required=True,
                        metavar=("WEST", "SOUTH", "EAST", "NORTH"), help="Station search bounds. Repeat for separate areas.")
    parser.add_argument("--radius", type=float, default=200.0, help="Maximum distance from a station in km (default: 500)")
    parser.add_argument("--tracks", type=Path, help="IBTrACS Parquet file (default: latest global IBTrACS catalogue)")
    parser.add_argument("--discover-only", action="store_true", help="List nearby PWS station IDs without downloading history")
    parser.add_argument("--station-id", action="append", help="Limit the result to a discovered PWS ID. Repeat for multiple stations.")
    parser.add_argument("--start", type=date.fromisoformat, help="Earliest station-local date to include (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="Latest station-local date to include (YYYY-MM-DD)")
    parser.add_argument("--timezone", help="Use this IANA time zone for all stations (default: look up each station)")
    parser.add_argument("--output-dir", type=Path, help=f"Override {OUTPUT_ROOT}/NAME")
    parser.add_argument("--delay", type=float, default=0.5, help="Minimum seconds between API requests (default: 1)")
    args = parser.parse_args()
    if args.name in ("", ".", "..") or "/" in args.name:
        parser.error("--name must be a single directory name")
    bboxes = list(dict.fromkeys(tuple(bbox) for bbox in args.bbox))
    for west, south, east, north in bboxes:
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            parser.error("--bbox requires ordered longitude and latitude bounds in degrees")
    if not math.isfinite(args.radius) or args.radius <= 0:
        parser.error("--radius must be finite and positive")
    if args.start is not None and args.end is not None and args.start > args.end:
        parser.error("--start must be on or before --end")
    if not math.isfinite(args.delay) or args.delay <= 0:
        parser.error("--delay must be finite and positive")
    station_ids = {station.strip().upper() for station in args.station_id or []}
    if any(not STATION_ID.fullmatch(station) for station in station_ids):
        parser.error("--station-id must contain letters, digits, hyphens or underscores")
    try:
        timezone = ZoneInfo(args.timezone) if args.timezone is not None else None
    except (ValueError, ZoneInfoNotFoundError):
        parser.error("--timezone must be a valid IANA time zone")
    key = os.environ.get("WU_API_KEY", "").strip()
    if not key:
        parser.error("set WU_API_KEY to an authorized Weather Underground API key")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    api = WeatherAPI(key, args.delay)
    try:
        stations = discover_stations(api, bboxes)
        if station_ids:
            for station in sorted(station_ids - stations.keys()):
                logger.warning("%s was not returned by station discovery", station)
            stations = {station: position for station, position in stations.items() if station in station_ids}
        if not stations:
            logger.info("No stations matched the requested bounds and station IDs")
            return
        logger.info("Found %s stations", len(stations))
        for station, (lat, lon) in sorted(stations.items()):
            logger.info("%s at %.5f, %.5f", station, lat, lon)
        if args.discover_only:
            return

        tracks_path = args.tracks or latest_ibtracs()
        tracks = TrackSet.read_parquet(tracks_path, source="ibtracs")
        logger.info("Loaded %s IBTrACS storms from %s", len(tracks.track_ids), tracks_path)
        schedule = schedule_history(api, stations, tracks, args.radius, timezone, args.start, args.end)
        logger.info("Planned %s station-days across %s stations", sum(map(len, schedule.values())), len(schedule))

        output = args.output_dir or OUTPUT_ROOT / args.name
        output.mkdir(parents=True, exist_ok=True)
        logger.info("Using archive %s", output)
        with (output / ".fetch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cache = output / "station-days"
            fetch_history(api, schedule, cache)
            if cache.is_dir():
                export_archive(cache, output, bboxes)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
