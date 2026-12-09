import csv
from io import BytesIO
import sys

import pandas as pd
import pytest

from malkus import TrackSet, TrackSource
from scripts import prepare_ibtracs


def test_prepares_ibtracs_geoparquet_from_local_csv(tmp_path, monkeypatch):
    source = tmp_path / "ibtracs.csv"
    output = tmp_path / "catalogue" / "tracks.geoparquet"
    columns = [
        "SID", "SEASON", "BASIN", "ISO_TIME", "TRACK_TYPE", "LAT", "LON", "NAME",
        "USA_WIND", "TOKYO_WIND", "WMO_WIND", "USA_RMW", "REUNION_RMW",
        "USA_PRES", "TOKYO_PRES", "WMO_PRES",
    ]
    prefix = ["storm", 2024, "NA"]
    main = ["2024-12-31 21:00:00", "main", 15.5, 300, "STORM"]
    measurements = [60, 59.3, 115, 20, 40, 960, 980, 1000]
    rows = [
        [*prefix, "2025-01-01 00:00:00", "US-PROVISIONAL", 15.6, 301, "STORM",
         70, " ", " ", 40, " ", 0, " ", 980],
        [*prefix, main[0], "PROVISIONAL", *main[2:], 80, *measurements[1:]],
        [*prefix, *main, *measurements],
        [*prefix, "2025-01-01 03:00:00", "spur", *main[2:], *measurements],
        [*prefix, "2025-01-01 06:00:00", "main", *main[2:], 60, 59.3, 115, 0, " ", 960, 980, 1000],
    ]
    with source.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(columns)
        writer.writerow(["units"] * len(columns))
        writer.writerows(rows)
    monkeypatch.setattr(sys, "argv", ["prepare_ibtracs.py", "--csv", str(source), "--output", str(output)])

    prepare_ibtracs.main()

    trackset = TrackSet.read_parquet(output, source=TrackSource.IBTRACS)
    tracks = trackset.tracks
    assert tracks.crs.to_epsg() == 4326
    assert tracks.basin_id.tolist() == ["NA", "NA"]
    assert tracks.year.tolist() == [2024, 2024]
    assert tracks.time_utc.tolist() == [pd.Timestamp("2024-12-31T21:00Z"), pd.Timestamp("2025-01-01T00:00Z")]
    assert tracks.track_type.tolist() == ["MAIN", "US-PROVISIONAL"]
    assert tracks.lon.tolist() == [-60.0, -59.0]
    assert tracks.timestep.tolist() == [0, 1]
    assert tracks.max_wind_speed_ms.tolist() == pytest.approx([60 * 1.852 / 3.6, 70 * 1.852 / 3.6])
    assert tracks.radius_to_max_winds_km.tolist() == pytest.approx([55.56, 74.08])
    assert tracks.min_pressure_hpa.tolist() == [970, 980]


def test_failed_ibtracs_download_preserves_existing_catalogue(tmp_path, monkeypatch):
    output = tmp_path / "tracks.geoparquet"
    output.write_bytes(b"existing catalogue")
    response = BytesIO(b"partial download")
    response.headers = {"Content-Length": "100"}

    def download(url, *, timeout):
        assert url == prepare_ibtracs.IBTRACS_URL
        assert timeout > 0
        return response

    monkeypatch.setattr(prepare_ibtracs, "urlopen", download)
    monkeypatch.setattr(sys, "argv", ["prepare_ibtracs.py", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        prepare_ibtracs.main()

    assert error.value.code == 1
    assert output.read_bytes() == b"existing catalogue"
    assert list(tmp_path.iterdir()) == [output]
