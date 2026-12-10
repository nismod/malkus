#!/usr/bin/env python3
"""Download NOAA IBTrACS and prepare a Malkus GeoParquet track catalogue."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import logging
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

from malkus import TrackSet, TrackSource
from malkus.tracks.intensity import MS_PER_KNOT, SAFFIR_SIMPSON_MIN_WIND_MS
from malkus.wind.env_pressure import ENV_PRESSURE


IBTRACS_URL = (
    "https://www.ncei.noaa.gov/data/"
    "international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.ALL.list.v04r01.csv"
)
DEFAULT_OUTPUT = (
    Path("data/in/tracks/global")
    / f"source-ibtracs_epoch-{datetime.now(UTC).year}_scenario-none_gcm-none"
    / "tracks.geoparquet"
)
REQUIRED_COLUMNS = {"SID", "SEASON", "BASIN", "ISO_TIME", "LAT", "LON", "TRACK_TYPE"}
OPTIONAL_COLUMNS = {"NAME", "NUMBER", "DIST2LAND"}
TRACK_PRIORITY = {"MAIN": 0, "US-PROVISIONAL": 1, "PROVISIONAL": 2}

KM_PER_NAUTICAL_MILE = 1.852

"""
Wind scale and shift values taken from CLIMADA: climada.hazard.tc_tracks

We use these to 'convert' between the agencies' reporting periods and a
1-minutely period.

From Table 1 in: Knapp, K.R., Kruk, M.C. (2010): Quantifying Interagency
Differences in Tropical Cyclone Best-Track Wind Speed Estimates.
Monthly Weather Review 138(4): 1459–1473.
https://library.wmo.int/index.php?lvl=notice_display&id=135
"""
IBTRACS_AGENCY_1MIN_WIND_SCALE_SHIFT = {
    "USA_WIND": (1.0, 0.0),
    "TOKYO_WIND": (0.60, 23.3),
    "NEWDELHI_WIND": (1.0, 0.0),
    "REUNION_WIND": (0.88, 0.0),
    "BOM_WIND": (0.88, 0.0),
    "NADI_WIND": (0.88, 0.0),
    "WELLINGTON_WIND": (0.88, 0.0),
    "CMA_WIND": (0.871, 0.0),
    "HKO_WIND": (0.9, 0.0),
    "DS824_WIND": (1.0, 0.0),
    "TD9636_WIND": (1.0, 0.0),
    "TD9635_WIND": (1.0, 0.0),
    "NEUMANN_WIND": (0.88, 0.0),
    "MLC_WIND": (1.0, 0.0),
}

logger = logging.getLogger(__name__)


def download_ibtracs(destination: Path) -> None:
    """Stream the current full archive into a temporary file."""

    logger.info("Downloading %s", IBTRACS_URL)
    with urlopen(IBTRACS_URL, timeout=120) as response, destination.open("wb") as output:
        expected_size = response.headers.get("Content-Length")
        copyfileobj(response, output, length=1024 * 1024)
    if expected_size is not None and destination.stat().st_size != int(expected_size):
        raise OSError("Incomplete IBTrACS download")


def read_ibtracs(csv_path: Path) -> TrackSet:
    """Convert IBTrACS v4 CSV observations into validated cyclone tracks."""

    raw = pd.read_csv(
        csv_path,
        skiprows=[1],  # NOAA's units row follows the column names.
        usecols=lambda name: (
            name in REQUIRED_COLUMNS or name in OPTIONAL_COLUMNS or name in IBTRACS_AGENCY_1MIN_WIND_SCALE_SHIFT
            or name.endswith(("_RMW", "_PRES"))
        ),
        dtype={name: "string" for name in ("SID", "BASIN", "ISO_TIME", "TRACK_TYPE", "NAME")},
        keep_default_na=False,  # NA is the North Atlantic basin code.
        na_values=[""],
        skipinitialspace=True,
        low_memory=False,
    )
    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"IBTrACS CSV lacks required columns: {', '.join(sorted(missing))}")
    wind_columns = raw.columns.intersection(IBTRACS_AGENCY_1MIN_WIND_SCALE_SHIFT)
    radius_columns = raw.columns[raw.columns.str.endswith("_RMW")]
    pressure_columns = raw.columns[raw.columns.str.endswith("_PRES")]
    if not len(wind_columns) or not len(radius_columns) or not len(pressure_columns):
        raise ValueError("IBTrACS CSV must include agency wind, RMW and pressure columns")

    track_type = raw["TRACK_TYPE"].str.strip().str.upper()
    raw = raw.loc[track_type.isin(TRACK_PRIORITY)]
    winds = raw[wind_columns].apply(pd.to_numeric, errors="coerce")
    for column in winds.columns:
        scale, shift = IBTRACS_AGENCY_1MIN_WIND_SCALE_SHIFT[column]
        winds[column] = (winds[column] - shift) / scale * MS_PER_KNOT
    radii = raw[radius_columns].apply(pd.to_numeric, errors="coerce") * KM_PER_NAUTICAL_MILE
    pressures = raw[pressure_columns].apply(pd.to_numeric, errors="coerce")

    # Use the input ranges supported by Malkus's wind evaluator. The WMO
    # pressure can fill a gap after averaging the individual agency reports.
    wind = winds.where((winds > 0) & (winds < 130)).mean(axis=1)
    radius = radii.where((radii > 0) & (radii < 1500)).mean(axis=1)
    pressures = pressures.where((pressures > 750) & (pressures < 1020))
    pressure = pressures.drop(columns="WMO_PRES", errors="ignore").mean(axis=1)
    if "WMO_PRES" in pressures:
        pressure = pressure.fillna(pressures["WMO_PRES"])

    tracks = pd.DataFrame({
        "track_id": raw["SID"].str.strip().replace("", pd.NA),
        "time_utc": pd.to_datetime(raw["ISO_TIME"], format="%Y-%m-%d %H:%M:%S", utc=True, errors="coerce"),
        "year": pd.to_numeric(raw["SEASON"], errors="coerce"),
        "basin_id": raw["BASIN"].str.strip().str.upper(),
        "lat": pd.to_numeric(raw["LAT"], errors="coerce"),
        "lon": pd.to_numeric(raw["LON"], errors="coerce"),
        "max_wind_speed_ms": wind,
        "radius_to_max_winds_km": radius,
        "min_pressure_hpa": pressure,
        "track_type": track_type.loc[raw.index],
    })
    valid = (
        tracks["basin_id"].isin(ENV_PRESSURE)
        & tracks["lat"].between(-90, 90)
        & tracks["lon"].between(-360, 360)
        & (tracks["year"] > 0)
        & tracks["year"].mod(1).eq(0)
    )
    tracks = tracks.loc[valid].dropna()
    if tracks.empty:
        raise ValueError("No IBTrACS observations have usable tracks, wind, RMW and pressure")

    tracks["priority"] = tracks["track_type"].map(TRACK_PRIORITY)
    tracks = tracks.sort_values(["track_id", "time_utc", "priority"], kind="stable")
    tracks = tracks.drop_duplicates(["track_id", "time_utc"]).drop(columns="priority")
    events = tracks.groupby("track_id", sort=False)
    tracks["year"] = events["year"].transform("first").astype(int)
    tracks["timestep"] = events.cumcount()
    tracks["month"] = tracks["time_utc"].dt.month
    tracks["category"] = np.searchsorted(
        tuple(SAFFIR_SIMPSON_MIN_WIND_MS.values()), tracks["max_wind_speed_ms"], side="right",
    ) - 1
    if "NAME" in raw:
        tracks["name"] = raw.loc[tracks.index, "NAME"].str.strip()
    if "NUMBER" in raw:
        tracks["tc_number"] = pd.to_numeric(raw.loc[tracks.index, "NUMBER"], errors="coerce")
    if "DIST2LAND" in raw:
        distance = pd.to_numeric(raw.loc[tracks.index, "DIST2LAND"], errors="coerce")
        tracks["distance_to_land_km"] = distance.where(distance >= 0)
        tracks["landfall"] = distance.eq(0).fillna(False)

    logger.info("Retained %s of %s primary and provisional observations", len(tracks), len(raw))
    return TrackSet(tracks, source=TrackSource.IBTRACS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"GeoParquet path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--csv", type=Path, help="Process a local IBTrACS CSV snapshot")
    args = parser.parse_args()
    if args.csv is not None and args.csv.resolve() == args.output.resolve():
        parser.error("--csv and --output must use different paths")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ibtracs-", dir=args.output.parent) as directory:
            workdir = Path(directory)
            csv_path = args.csv
            if csv_path is None:
                csv_path = workdir / "ibtracs.csv"
                download_ibtracs(csv_path)
            catalogue = read_ibtracs(csv_path)
            temporary = workdir / "tracks.geoparquet"
            catalogue.tracks.to_parquet(temporary, index=False)
            temporary.replace(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    logger.info("Wrote %s storms to %s", len(catalogue.track_ids), args.output)


if __name__ == "__main__":
    main()
