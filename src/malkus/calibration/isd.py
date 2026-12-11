"""Download and decode NOAA ISD airport observations."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.resources import files
import logging
from pathlib import Path
from shutil import copyfileobj
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd


HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
HOURLY_URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station_id}.csv"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _airport_countries() -> dict[str, str]:
    with files(__package__).joinpath("airport_countries.csv").open(encoding="utf-8") as file:
        return pd.read_csv(file, comment="#", index_col="icao", keep_default_na=False).country.to_dict()


def airport_country(icao: str) -> str:
    """Return the country or territory of an airport, or Unknown."""

    icao = str(icao).strip().upper()
    return _airport_countries().get(icao, "Unknown")


def station_countries(stations: pd.DataFrame) -> pd.Series:
    """Fill missing or Unknown labels in saved stations using their ICAO codes."""

    countries = stations.get("country", pd.Series(index=stations.index, dtype="string")).astype("string").str.strip()
    missing = countries.isna() | countries.str.casefold().isin(["", "unknown"])
    countries.loc[missing] = stations.loc[missing, "icao"].map(airport_country)
    return countries


def download(url: str, path: Path) -> Path | None:
    """Cache a complete response; a missing station-year is normal."""

    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=90) as response, temporary.open("wb") as destination:
            copyfileobj(response, destination)
        temporary.replace(path)
    except HTTPError as error:
        if error.code != 404:
            raise
        logger.debug("No observations: %s", url)
        return None
    finally:
        temporary.unlink(missing_ok=True)
    return path


def airport_stations(cache: Path, bbox: tuple, start, end) -> pd.DataFrame:
    """Find stations with an ICAO identifier and overlapping dates in a bbox."""

    path = download(HISTORY_URL, cache / "isd-history.csv")
    data = pd.read_csv(path, dtype={"USAF": str, "WBAN": str})
    data["station_id"] = data.USAF.str.zfill(6) + data.WBAN.str.zfill(5)
    data = data.rename(columns={
        "STATION NAME": "name", "ICAO": "icao", "LAT": "lat", "LON": "lon",
        "ELEV(M)": "elevation_m", "BEGIN": "begin", "END": "end",
    })
    for name in ("begin", "end"):
        data[name] = pd.to_datetime(data[name].astype(str), format="%Y%m%d", utc=True)
    west, south, east, north = bbox
    keep = (
        data.lon.between(west, east) & data.lat.between(south, north)
        & data.icao.str.fullmatch("[A-Z]{4}", na=False) & data.icao.ne("XXXX")
        & data.begin.le(end) & (data.end + pd.Timedelta(days=1)).gt(start)
    )
    result = data.loc[keep, [
        "station_id", "name", "icao", "lat", "lon", "elevation_m", "begin", "end",
    ]].drop_duplicates("station_id").sort_values("station_id").reset_index(drop=True)
    return result.assign(country=result.icao.map(airport_country))


def read_winds(path: Path) -> pd.DataFrame:
    """Read routine sustained winds: WND speeds are tenths of m/s, 9999 missing.

    NOAA speed-quality codes 0/1/4/5/9 pass gross-limit or full checks. Gusts
    are a separate field and are not read. Reporting conventions are retained.
    """

    data = pd.read_csv(path, usecols=["DATE", "REPORT_TYPE", "WND"], dtype=str)
    wind = data.WND.str.split(",", expand=True).reindex(columns=range(5))
    speed = pd.to_numeric(wind[3], errors="coerce")
    result = pd.DataFrame({
        "station_id": path.stem,
        "time_utc": pd.to_datetime(data.DATE, utc=True),
        "observed_speed_ms": speed / 10,
        "report_type": data.REPORT_TYPE.str.strip(),
        "wind_type": wind[2], "speed_quality": wind[4],
    })
    keep = (
        result.report_type.isin(["FM-12", "FM-15"])
        & result.speed_quality.isin(["0", "1", "4", "5", "9"])
        & speed.ne(9999) & np.isfinite(speed) & speed.ge(0)
    )
    return result.loc[keep].reset_index(drop=True)


def one_report_per_hour(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the routine report closest to each UTC hour, breaking ties by time."""

    data = data.copy()
    data["hour"] = (data.time_utc + pd.Timedelta(minutes=30)).dt.floor("h")
    data["offset"] = (data.time_utc - data.hour).abs()
    return (
        data.sort_values(["station_id", "hour", "offset", "time_utc"], kind="stable")
        .drop_duplicates(["station_id", "hour"])
        .drop(columns=["hour", "offset"]).reset_index(drop=True)
    )


def load_observations(windows: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Download needed station-years once, keeping only storm-window reports."""

    requested = {}
    for window in windows.itertuples(index=False):
        for year in range(window.start.year, window.end.year + 1):
            requested.setdefault((window.station_id, year), []).append((window.start, window.end))
    logger.info("Fetching %d station-years", len(requested))

    def load(item):
        (station_id, year), intervals = item
        path = download(
            HOURLY_URL.format(year=year, station_id=station_id),
            cache / str(year) / f"{station_id}.csv",
        )
        if path is None:
            return None
        data = read_winds(path)
        keep = np.zeros(len(data), dtype=bool)
        for start, end in intervals:
            keep |= data.time_utc.between(start, end).to_numpy()
        return data.loc[keep]

    with ThreadPoolExecutor(max_workers=4) as executor:
        tables = [table for table in executor.map(load, requested.items()) if table is not None]
    if not tables:
        raise ValueError("No NOAA observations available for the candidate storm windows")
    return one_report_per_hour(pd.concat(tables, ignore_index=True))
