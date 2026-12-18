"""Prepare point IDs and a station-to-point mapping from Weather Underground reports."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def prepare_points(root: Path, bbox: tuple[float, ...], output: Path) -> None:
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Bounding box must have ordered longitude and latitude bounds")
    archive = root / "observations.all.parquet"
    archives = [archive] if archive.is_file() else sorted(root.glob("*/observations.all.parquet"))
    if not archives:
        raise FileNotFoundError(f"No Weather Underground observation archives under {root}")

    filters = [
        ("lat", ">=", south), ("lat", "<=", north), ("lon", ">=", west), ("lon", "<=", east),
        ("qcStatus", "in", [-1, 1]), ("metric.windspeedAvg", ">=", 0),
    ]
    columns = ["stationID", "lat", "lon", "obsTimeUtc", "metric.windspeedAvg"]
    locations = []
    for path in archives:
        reports = pd.read_parquet(path, columns=columns, filters=filters)
        valid = reports["obsTimeUtc"].notna() & np.isfinite(reports["metric.windspeedAvg"])
        locations.append(reports.loc[valid, ["stationID", "lat", "lon"]].dropna().drop_duplicates())
    stations = pd.concat(locations, ignore_index=True).drop_duplicates().rename(columns={"stationID": "station_id"})
    if stations.empty:
        raise ValueError("No usable Weather Underground station locations inside the bounding box")

    points = stations[["lat", "lon"]].drop_duplicates().sort_values(["lat", "lon"], ignore_index=True)
    points.insert(0, "point_id", [f"p{index}" for index in range(len(points))])
    mapping = (
        stations.merge(points, on=["lat", "lon"], validate="many_to_one")[["station_id", "point_id"]]
        .sort_values(["station_id", "point_id"], ignore_index=True)
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        point_path = Path(directory) / "points.parquet"
        mapping_path = Path(directory) / "station_points.parquet"
        points.to_parquet(point_path, index=False)
        mapping.to_parquet(mapping_path, index=False)
        point_path.replace(output / point_path.name)
        mapping_path.replace(output / mapping_path.name)
    logging.info("Wrote %d points for %d stations to %s", len(points), mapping.station_id.nunique(), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path,
                        help="Location directory with observations.all.parquet, or its parent directory")
    parser.add_argument("--bbox", required=True, nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    prepare_points(args.observations, tuple(args.bbox), args.output_dir)


if __name__ == "__main__":
    main()
