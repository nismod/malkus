from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from malkus import RegularGrid, TrackSet, compute_winds, initialize_wind_fields
from malkus.calibration import isd
from malkus.calibration.height import (
    StationWindModel, collapse_responses, common_sample,
    fit_bias, match_observations, station_roughness, zero_bias_height,
    random_effects,
)
from malkus.calibration.settings import CalibrationSettings
from malkus.wind.downscale.roughness import power_law_scale_factors
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M, DEFAULT_SURF_TO_GRAD


@pytest.fixture
def calibration_cli(monkeypatch, tmp_path):
    import runpy

    script = Path(__file__).resolve().parents[1] / "scripts/calibrate.py"
    parse_args = runpy.run_path(str(script))["parse_args"]

    def parse(*options, output_dir=tmp_path):
        output_args = [] if output_dir is None else ["--output-dir", str(output_dir)]
        monkeypatch.setattr("sys.argv", [str(script), *output_args, *options])
        return parse_args()

    return parse


def test_cli_uses_shared_calibration_defaults(calibration_cli):
    assert calibration_cli().settings == CalibrationSettings()
    assert CalibrationSettings().surf_to_grad == DEFAULT_SURF_TO_GRAD == 1 / 0.85


def test_cli_requires_region_name_or_explicit_output_directory(calibration_cli, capsys):
    with pytest.raises(SystemExit) as error:
        calibration_cli(output_dir=None)
    assert error.value.code == 2
    assert "provide --name or an explicit --output-dir" in capsys.readouterr().err


def test_cli_uses_supplied_name_in_default_output_directory(calibration_cli):
    args = calibration_cli("--name", "jamaica", output_dir=None)
    assert args.output_dir == Path("data/out/jamaica/calibration")


def test_cli_observation_floor_changes_the_paired_sample(calibration_cli):
    settings = calibration_cli(
        "--observation-floor-ms", "5", "--max-distance-km", "250",
        "--window-hours", "24", "--minimum-observations", "2", "--surf-to-grad", "1.25",
    ).settings
    assert (settings.max_distance_km, settings.window_hours, settings.surf_to_grad) == (250, 24, 1.25)
    samples = pd.DataFrame({
        "event_id": ["e"] * 4, "station_id": ["s"] * 4,
        "time_utc": pd.date_range("2000-01-01", periods=4, freq="h", tz="UTC"),
        "observed_speed_ms": [2.0, 4.0, 5.0, 6.0],
    })
    kept, _ = common_sample(samples, np.full((2, 4), 10.0), settings)
    assert kept.observed_speed_ms.tolist() == [5.0, 6.0]


@pytest.mark.parametrize("floor", ["0", "-1", "nan", "inf"])
def test_cli_rejects_observation_floors_that_cannot_support_log_ratios(calibration_cli, floor):
    with pytest.raises(SystemExit):
        calibration_cli("--observation-floor-ms", floor)


@pytest.mark.parametrize("factor", [0.0, 0.85, np.nan, np.inf])
def test_invalid_multipliers_are_rejected_by_calibration_settings_and_cli(calibration_cli, factor):
    with pytest.raises(ValueError, match="surf_to_grad"):
        CalibrationSettings(surf_to_grad=factor)
    with pytest.raises(SystemExit):
        calibration_cli("--surf-to-grad", str(factor))


def test_download_reuses_complete_files_and_does_not_cache_missing_responses(tmp_path, monkeypatch):
    calls = []

    def response(url, **_):
        calls.append(url)
        if url == "missing":
            raise HTTPError(url, 404, "not found", {}, None)
        return BytesIO(b"complete response")

    monkeypatch.setattr(isd, "urlopen", response)
    path = tmp_path / "station.csv"
    assert isd.download("present", path) == path
    assert isd.download("present", path) == path
    assert calls == ["present"]
    assert isd.download("missing", tmp_path / "missing.csv") is None
    assert not list(tmp_path.glob("*.part"))


def test_station_history_preserves_padded_identifiers_and_limits_dates(tmp_path):
    pd.DataFrame({
        "USAF": [789480, 1234, 1234], "WBAN": [406, 1, 2],
        "STATION NAME": ["HEWANORRA", "OLD", "OUTSIDE"], "ICAO": ["TLPL", "TEST", "TEST"],
        "LAT": [13.75, 14, 40], "LON": [-60.95, -61, -61], "ELEV(M)": [4, 1, 1],
        "BEGIN": [20050101, 19700101, 20050101], "END": [20230101, 19900101, 20230101],
    }).to_csv(tmp_path / "isd-history.csv", index=False)
    stations = isd.airport_stations(
        tmp_path, (-65, 10, -58, 20), pd.Timestamp("2010-01-01", tz="UTC"), pd.Timestamp("2011-01-01", tz="UTC"),
    )
    assert stations.station_id.tolist() == ["78948000406"]


def test_wind_decoding_and_hourly_matching_keep_actual_times(tmp_path):
    path = tmp_path / "78948000406.csv"
    pd.DataFrame({
        "DATE": ["2010-10-30T09:55:00", "2010-10-30T10:01:00", "2010-10-30T11:00:00",
                 "2010-10-30T12:00:00", "2010-10-30T13:00:00", "2010-10-30T14:00:00"],
        "REPORT_TYPE": ["FM-15", "FM-15", "FM-12", "FM-15", "FM-15", "FM-16"],
        "WND": ["090,1,N,0123,1", "090,1,N,0150,5", "999,9,C,0000,9",
                "090,1,N,9999,1", "090,1,N,0300,3", "090,1,N,0400,1"],
    }).to_csv(path, index=False)
    winds = isd.one_report_per_hour(isd.read_winds(path))
    assert winds.station_id.unique().tolist() == ["78948000406"]
    assert winds.observed_speed_ms.tolist() == [15, 0]
    assert winds.time_utc.iloc[0] == pd.Timestamp("2010-10-30T10:01:00Z")


def test_observation_windows_download_both_years_at_new_year(tmp_path):
    station_id = "00000100002"
    for year, timestamp in [(2020, "2020-12-31T23:00:00"), (2021, "2021-01-01T00:00:00")]:
        directory = tmp_path / str(year)
        directory.mkdir()
        pd.DataFrame({"DATE": [timestamp], "REPORT_TYPE": ["FM-15"], "WND": ["090,1,N,0150,1"]}).to_csv(
            directory / f"{station_id}.csv", index=False,
        )
    windows = pd.DataFrame({
        "station_id": [station_id], "start": [pd.Timestamp("2020-12-31T12:00Z")],
        "end": [pd.Timestamp("2021-01-01T12:00Z")],
    })
    assert len(isd.load_observations(windows, tmp_path)) == 2


def test_point_winds_match_saved_grid_vectors_and_do_not_interpolate_failures(track_frame, tmp_path):
    grid = RegularGrid.from_bbox((119.5, 9.5, 121, 11), 0.25)
    z0 = np.full(grid.shape, 0.03)
    z0[1, 2] = 0.5
    stations = pd.DataFrame({
        "station_id": ["a", "b"], "lat": [grid.lats[0], grid.lats[1]],
        "lon": [grid.lons[0], grid.lons[2]],
    })
    stations = station_roughness(stations, grid, z0)
    assert stations.roughness_length_m.tolist() == [0.03, 0.5]
    tracks = TrackSet(track_frame(), source="iris")
    model = StationWindModel.from_trackset(tracks, stations)
    vectors = model.vectors(DEFAULT_GRADIENT_HEIGHT_M)
    fields = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    compute_winds(tracks, grid, timestep_output=fields, downscaling=lambda grid: power_law_scale_factors(z0))
    event = fields.get_event("storm-1")
    for index, (row, column) in enumerate([(0, 0), (1, 2)]):
        np.testing.assert_array_equal(vectors["storm-1"][:, 0, index], event.u_east_ms[:, row, column])
        np.testing.assert_array_equal(vectors["storm-1"][:, 1, index], event.v_north_ms[:, row, column])
    samples = pd.DataFrame({
        "event_id": ["storm-1", "storm-1"], "station_id": ["a", "a"],
        "time_utc": pd.to_datetime(["2000-01-01T01:30Z", "2000-01-01T02:30Z"]),
    })
    vectors["storm-1"][2, :, 0] = 0
    speed = model.sample(vectors, samples)
    assert np.isnan(speed).all()


def test_windows_use_distance_and_time_without_wind_predictions(track_frame, monkeypatch):
    frame = track_frame()
    frame["time_utc"] = pd.date_range("2000-01-01", periods=3, freq="24h", tz="UTC")
    frame["lat"] = 10.0
    frame["lon"] = [118.0, 120.0, 122.0]
    tracks = TrackSet(frame, source="iris")
    stations = pd.DataFrame({
        "station_id": ["near", "far"], "lat": [10.0, 13.0], "lon": [120.0, 120.0],
        "roughness_length_m": [0.03, 0.03],
        "begin": [pd.Timestamp("1990-01-01", tz="UTC")] * 2,
        "end": [pd.Timestamp("2020-01-01", tz="UTC")] * 2,
    })
    model = StationWindModel.from_trackset(tracks, stations, CalibrationSettings(window_hours=24))

    def no_wind_evaluation(*args, **kwargs):
        raise AssertionError("Selection must depend only on track geometry")

    monkeypatch.setattr(model, "vectors", no_wind_evaluation)
    windows = model.windows()
    assert windows.station_id.tolist() == ["near"]
    assert windows.closest_distance_km.iloc[0] == pytest.approx(0, abs=1e-6)
    assert windows.closest_approach_utc.iloc[0] == pd.Timestamp("2000-01-02T00:00Z")
    assert windows.start.iloc[0] == pd.Timestamp("2000-01-01T00:00Z")
    assert windows.end.iloc[0] == pd.Timestamp("2000-01-03T00:00Z")
    observations = pd.DataFrame({
        "station_id": ["near"] * 4,
        "time_utc": pd.to_datetime(["1999-12-31T23:59Z", "2000-01-01T00:00Z",
                                    "2000-01-02T00:05Z", "2000-01-03T00:00Z"]),
        "observed_speed_ms": [20] * 4,
    })
    matched = match_observations(windows, observations)
    assert matched.time_utc.tolist() == observations.time_utc.iloc[1:].tolist()
    assert "weight" not in matched
    assert "reference_speed_ms" not in matched


def test_distance_cutoff_includes_nearby_station_and_excludes_outside(track_frame):
    from pyproj import Geod

    frame = track_frame().iloc[:1]
    lons, lats, _ = Geod(ellps="WGS84").fwd(
        [frame.lon.iloc[0]] * 2, [frame.lat.iloc[0]] * 2, [0, 0], [249_000, 251_000],
    )
    stations = pd.DataFrame({
        "station_id": ["inside", "outside"], "lat": lats, "lon": lons,
        "begin": [pd.Timestamp("1990-01-01", tz="UTC")] * 2,
        "end": [pd.Timestamp("2020-01-01", tz="UTC")] * 2,
    })
    model = StationWindModel.from_trackset(
        TrackSet(frame, source="iris"), stations, CalibrationSettings(max_distance_km=250),
    )
    assert model.windows().station_id.tolist() == ["inside"]


def test_common_sample_and_responses_use_identical_hours():
    samples = pd.DataFrame({
        "event_id": ["e"] * 5, "station_id": ["s"] * 5,
        "time_utc": pd.date_range("2000-01-01", periods=5, freq="h", tz="UTC"),
        "observed_speed_ms": [10, 10, 0, 10, 10],
    })
    modelled = np.array([[10, 20, 20, 20, 20], [20, 40, 40, 0, np.nan]])
    kept, winds = common_sample(samples, modelled, replace(CalibrationSettings(), minimum_observations=2))
    assert kept.time_utc.tolist() == samples.time_utc.iloc[:2].tolist()
    assert winds.shape == (2, 2)
    hourly = pd.concat([kept.assign(height_m=h, modelled_speed_ms=w) for h, w in zip([18, 36], winds)])
    pairs = collapse_responses(hourly)
    assert pairs["mean"].tolist() == pytest.approx([0.5 * np.log(2), 1.5 * np.log(2)])
    assert pairs.peak.tolist() == pytest.approx([np.log(2), np.log(4)])
    assert pairs.hours.tolist() == [2, 2]


def test_minimum_three_observations_applies_after_common_validity_mask():
    samples = pd.DataFrame({
        "event_id": ["e"] * 6, "station_id": ["a"] * 3 + ["b"] * 3,
        "time_utc": list(pd.date_range("2000-01-01", periods=3, freq="h", tz="UTC")) * 2,
        "observed_speed_ms": [10.0] * 6,
    })
    predictions = np.full((2, 6), 10.0)
    predictions[1, 0] = np.nan
    kept, winds = common_sample(samples, predictions, CalibrationSettings())
    assert kept.station_id.tolist() == ["b"] * 3
    assert winds.shape == (2, 3)


def test_crossed_fit_and_log_height_interpolation_recover_known_height():
    rng = np.random.default_rng(42)
    events, stations = 12, 4
    noise = (np.repeat(rng.normal(0, 0.2, events), stations)
             + np.tile(rng.normal(0, 0.15, stations), events) + rng.normal(0, 0.08, events * stations))
    noise -= noise.mean()
    base = pd.DataFrame({
        "event_id": np.repeat(np.arange(events).astype(str), stations),
        "station_id": np.tile(np.arange(stations).astype(str), events),
    })
    scan = []
    for height in [10, 40, 160, 640]:
        result = fit_bias(base.assign(mean=noise - 0.4 * np.log(height / 80)), "mean")
        assert result["status"] == "ok"
        scan.append({"height_m": height, **result})
    estimate = zero_bias_height(pd.DataFrame(scan))
    assert estimate["height_m"] == pytest.approx(80, rel=1e-5)
    assert estimate["slope_per_log_height"] == pytest.approx(-0.4, rel=1e-5)
    assert estimate["confidence_interval_95_m"][0] < 80 < estimate["confidence_interval_95_m"][1]
    unidentifiable = base.assign(event_id=np.arange(len(base)).astype(str), mean=noise)
    assert fit_bias(unidentifiable, "mean")["status"] == "unidentifiable"


@pytest.mark.parametrize("bias,status", [([1, 2, 3], "unbracketed"), ([1, -1, 1], "ambiguous")])
def test_height_scan_does_not_invent_a_root(bias, status):
    scan = pd.DataFrame({"height_m": [10, 100, 1000], "mean_log_bias": bias,
                         "se_mean_log_bias": [0.1] * 3, "status": ["ok"] * 3})
    assert zero_bias_height(scan)["status"] == status


def test_huber_hourly_collapse_limits_outliers_without_changing_peaks():
    hourly = pd.DataFrame({
        "event_id": ["e"] * 3, "station_id": ["s"] * 3, "height_m": [18] * 3,
        "time_utc": pd.date_range("2000-01-01", periods=3, freq="h", tz="UTC"),
        "observed_speed_ms": [10] * 3,
        "modelled_speed_ms": 10 * np.exp([0, 0.1, 4]),
    })
    mean = collapse_responses(hourly)
    robust = collapse_responses(hourly, loss="huber", huber_delta=0.25)
    assert mean["mean"].iloc[0] == pytest.approx(4.1 / 3)
    assert robust["mean"].iloc[0] == pytest.approx(0.175)
    assert robust.peak.iloc[0] == mean.peak.iloc[0] == pytest.approx(4)
    assert robust.hours.iloc[0] == 3


def test_crossed_random_effects_have_known_balanced_design_shrinkage():
    event_effect = np.repeat([-1, 0, 1], 3)
    station_effect = np.tile([-0.4, 0, 0.4], 3)
    pairs = pd.DataFrame({
        "event_id": np.repeat(["a", "b", "c"], 3), "station_id": np.tile(["x", "y", "z"], 3),
        "mean": 0.2 + event_effect + station_effect,
    })
    fit = {"status": "ok", "sigma_event": 1, "sigma_station": 2, "sigma_local": 1}
    effects = random_effects(pairs, fit)
    np.testing.assert_allclose(effects.loc[effects.kind == "event", "effect"], 0.75 * np.array([-1, 0, 1]), atol=1e-12)
    np.testing.assert_allclose(effects.loc[effects.kind == "station", "effect"], 12 / 13 * np.array([-0.4, 0, 0.4]), atol=1e-12)
    assert effects.pairs.eq(3).all()
    assert effects.standard_error.gt(0).all()
    shifted = random_effects(pairs.assign(mean=pairs["mean"] + 5), fit)
    np.testing.assert_allclose(effects.effect, shifted.effect, atol=1e-12)


def test_station_event_curves_keep_model_hours_without_observations(track_frame, tmp_path):
    from malkus.calibration.diagnostics import CalibrationCase
    from malkus.calibration.plots import _full_event_station_curves

    frame = track_frame().assign(name=["NOT_NAMED", "EXAMPLE", "EXAMPLE"])
    path = tmp_path / "tracks.parquet"
    frame.to_parquet(path)
    stations = pd.DataFrame({
        "station_id": ["a"], "name": ["EXAMPLE AIRPORT"], "icao": ["TEST"],
        "lat": [10.1], "lon": [120.3], "roughness_length_m": [0.03],
    })
    observed = pd.DataFrame({
        "event_id": ["storm-1", "storm-1"], "station_id": ["a", "a"], "height_m": [2000, 2000],
        "time_utc": pd.to_datetime(["2000-01-01T01:00Z", "2000-01-01T05:00Z"]),
    })
    case = CalibrationCase(tmp_path, {
        "settings": asdict(CalibrationSettings()), "inputs": {"tracks": str(path)},
        "candidate_heights_m": [10, 2000], "estimates": {"mean": {"status": "unbracketed"}},
    }, observed, pd.DataFrame(), pd.DataFrame(), stations)
    curves, names = _full_event_station_curves(case)
    complete = curves[("storm-1", "a")]
    assert len(complete) == 7
    assert names == {"storm-1": "EXAMPLE"}
    assert complete.time_utc.min() == frame.time_utc.min()
    assert complete.time_utc.max() == frame.time_utc.max()
    absent_hour = complete.loc[complete.time_utc == pd.Timestamp("2000-01-01T03:00Z")]
    assert absent_hour.modelled_speed_ms.iloc[0] > 0
    assert "reference_speed_ms" not in complete
    assert not observed.time_utc.eq(absent_hour.time_utc.iloc[0]).any()
