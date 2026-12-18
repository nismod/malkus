from contextlib import closing
import gzip
import json
import logging
import sqlite3
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import fetch_weather_underground as fetch


def test_cancelled_discovery_and_history_resume(tmp_path, monkeypatch, caplog):
    searches = []
    timezones = []
    history = []
    radii = []

    class InterruptedAPI:
        def get(self, endpoint, **params):
            if endpoint == "/v3/location/near":
                searches.append(params["geocode"])
                if len(searches) == 2:
                    raise KeyboardInterrupt
                return {"location": {"stationId": "STATION1", "latitude": 0.05, "longitude": 0.05}}
            if endpoint == "/v3/location/point":
                timezones.append(params["geocode"])
                return {"location": {"ianaTimeZone": "UTC"}}
            assert endpoint == "/v2/pws/history/all"
            history.append(params["date"])
            if len(history) == 2:
                raise KeyboardInterrupt
            if params["date"] == "20240101":
                return None
            return {"observations": [{
                "stationID": "STATION1", "lat": 0.05, "lon": 0.05, "tz": "UTC",
                "obsTimeUtc": "2024-01-02T01:00:00Z", "qcStatus": 1, "metric": {"windspeedAvg": 28},
            }]}

    def passage_windows(tracks, lat, lon, radius):
        radii.append(radius)
        midnight = pd.Timestamp("2024-01-02", tz="UTC")
        return [
            ("storm-1", midnight - pd.Timedelta(hours=1), midnight + pd.Timedelta(hours=2)),
            ("storm-2", midnight, midnight + pd.Timedelta(hours=1)),
        ]

    monkeypatch.setenv("WU_API_KEY", "fixture-secret")
    monkeypatch.setattr(fetch, "WeatherAPI", lambda key, delay: InterruptedAPI())
    monkeypatch.setattr(fetch.TrackSet, "read_parquet", lambda *a, **kw: SimpleNamespace(track_ids=["storm-1", "storm-2"]))
    monkeypatch.setattr(fetch, "passage_windows", passage_windows)
    output = tmp_path / "archive"
    tracks = tmp_path / "tracks.geoparquet"
    argv = [
        "fetch_weather_underground.py", "--name", "test", "--output-dir", str(output),
        "--bbox", "0", "0", "0.1", "0.1", "--tracks", str(tracks),
        "--station-id", "station1", "--start", "2024-01-01",
        "--delay", "0.2",
    ]
    caplog.set_level(logging.DEBUG, logger=fetch.__name__)
    monkeypatch.setattr(sys, "argv", argv + ["--radius", "75"])

    with pytest.raises(SystemExit) as cancelled:
        fetch.main()
    assert cancelled.value.code == 130
    settings_text = (output / "fetch-args.json").read_text()
    settings = json.loads(settings_text)
    assert settings["bbox"] == [[0.0, 0.0, 0.1, 0.1]]
    assert settings["radius_km"] == 75
    assert settings["tracks"] == str(tracks)
    assert settings["station_ids"] == ["STATION1"]
    assert settings["delay_seconds"] == 0.2
    assert settings["start"] == "2024-01-01"
    assert "fixture-secret" not in settings_text
    assert not history

    with pytest.raises(SystemExit) as cancelled:
        fetch.main()
    assert cancelled.value.code == 130
    assert searches == ["0.00000,0.00000", "0.00000,0.10000", "0.00000,0.10000",
                        "0.10000,0.00000", "0.10000,0.10000"]
    empty_day = output / "station-days/STATION1/2024-01-01.json.gz"
    assert json.loads(gzip.decompress(empty_day.read_bytes())) == []

    monkeypatch.setattr(sys, "argv", argv + ["--radius", "50"])
    fetch.main()
    assert len(searches) == 5
    assert timezones == ["0.050000,0.050000"]
    assert history == ["20240101", "20240102", "20240102"]
    assert radii == [75, 50]
    assert json.loads((output / "fetch-args.json").read_text())["radius_km"] == 50
    observations = pd.read_parquet(output / "observations.all.parquet")
    assert observations["stationID"].tolist() == ["STATION1"]
    assert any("Skipping 1 cached station-days, requesting 1" in message for message in caplog.messages)
    station_messages = [record for record in caplog.records if record.message.startswith("STATION1")]
    assert station_messages and all(record.levelno == logging.DEBUG for record in station_messages)


def test_empty_discovery_is_cached_by_bbox_and_can_be_refreshed():
    queries = []

    def lookup(endpoint, **params):
        queries.append(params["geocode"])
        return None

    api = SimpleNamespace(get=lookup)
    first_box = (0.0, 0.0, 0.1, 0.1)
    second_box = (0.1, 0.0, 0.2, 0.1)
    with closing(sqlite3.connect(":memory:")) as cache:
        cache.executescript(fetch.DISCOVERY_SCHEMA)
        assert fetch.discover_stations(api, [first_box], cache) == {}
        assert len(queries) == 4
        assert fetch.discover_stations(api, [first_box, second_box], cache) == {}
        assert len(queries) == 8
        assert fetch.discover_stations(api, [first_box], cache, refresh=True) == {}
        assert len(queries) == 12
