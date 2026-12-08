import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

from malkus import (
    PressureFootprintSet,
    RegularGrid,
    ReturnPeriodMapSet,
    TrackSet,
    compute_pressures,
    evaluate_pressure_at_points,
    initialize_pressure_footprints,
    pool_return_period_maps,
    return_period_maps,
)


@pytest.mark.parametrize("central", [94_000.0, 100_830.0, 101_000.0])
def test_point_pressure_uses_holland_profile_or_environmental_background(central):
    radii = np.array([0.0, 15_000, 30_000, 60_000, 10_000_000])
    environmental = 100_830.0
    pressure = evaluate_pressure_at_points(
        np.rad2deg(radii / 6_371_000), np.zeros_like(radii), eye_lon=0.0, eye_lat=0.0,
        min_pressure_pa=central, env_pressure_pa=environmental, radius_to_max_winds_m=30_000,
        max_wind_speed_ms=45.0, track_heading_deg=90.0, translation_speed_ms=5.0,
        surf_to_grad=1.2,
    )
    if central >= environmental:
        np.testing.assert_array_equal(pressure, environmental)
    else:
        density = central * 0.02897 / (8.314 * 293.0)
        rotational_max = (45.0 - 5.0 * 0.56) * 1.2
        deficit = environmental - central
        beta = np.e * density * rotational_max**2 / deficit
        assert pressure[0] == central
        np.testing.assert_allclose(pressure[1:], central + deficit * np.exp(-(30_000 / radii[1:])**beta))
        assert np.all(np.diff(pressure) > 0)


@pytest.mark.parametrize("frequency", [None, "4h"])
def test_pressure_footprint_retains_stationary_observations_and_evaluates_whole_grid(track_frame, frequency):
    frame = track_frame().assign(lon=120.0, lat=10.0)
    grid = RegularGrid(lats=[10.0], lons=[120.0, 132.0], resolution=12.0)
    pressures = compute_pressures(TrackSet(frame, source="iris"), grid, interpolation_frequency=frequency)
    assert pressures.complete
    minima = pressures.data.min_sea_level_pressure_mbar
    assert minima.dims == ("event", "lat", "lon")
    assert minima.attrs["units"] == "mbar"
    assert minima.values[0, 0, 0] == 940
    assert 940 < minima.values[0, 0, 1] < 1008.3


def test_pressure_footprint_uses_catalogue_environmental_pressure(track_frame):
    frame = track_frame().assign(min_pressure_hpa=1011.0, environmental_pressure_hpa=[1010.0, None, 1009.0])
    grid = RegularGrid(lats=[10.0], lons=[120.0], resolution=1.0)
    pressures = compute_pressures(TrackSet(frame, source="iris"), grid)
    assert pressures.complete
    assert pressures.data.min_sea_level_pressure_mbar.item() == pytest.approx(1008.3)


def test_pressure_parallel_zarr_matches_serial(tmp_path, multi_trackset):
    tracks = multi_trackset()
    grid = RegularGrid.from_bbox((119.5, 9.5, 121.0, 11.0), 0.25)
    serial = compute_pressures(tracks, grid)
    store = initialize_pressure_footprints(tmp_path / "pressure.zarr", tracks, grid)
    assert not store.complete
    compute_pressures(tracks, grid, output=store, n_workers=2, batch_size=1)
    reopened = PressureFootprintSet.open(store.path)
    assert reopened.complete
    assert reopened.year_bounds == (2000, 2001)
    xr.testing.assert_equal(reopened.data, serial.data)
    assert reopened.data.attrs == serial.data.attrs
    assert reopened.data.min_sea_level_pressure_mbar.attrs["units"] == "mbar"


def test_pressure_failure_leaves_event_incomplete_and_allows_retry(tmp_path, multi_trackset, caplog):
    good_tracks = multi_trackset()
    broken = good_tracks.tracks.copy()
    broken.loc[0, "max_wind_speed_ms"] = np.nan
    bad_tracks = TrackSet(broken, source="test", wind_speed_reference="earth_relative", is_synthetic=True,
                          metadata=good_tracks.metadata)
    grid = RegularGrid.from_bbox((119.5, 9.5, 121.0, 11.0), 0.25)
    store = initialize_pressure_footprints(tmp_path / "pressure.zarr", good_tracks, grid)

    for output in (None, store):
        pressures = compute_pressures(bad_tracks, grid, output=output)
        np.testing.assert_array_equal(pressures.data.computed, [False, True])
        assert np.isnan(pressures.data.min_sea_level_pressure_mbar.isel(event=0)).all()
        with pytest.raises(ValueError, match="incomplete.*storm-1"):
            return_period_maps(pressures, [2], background_basin="WP")
    assert "Pressure evaluation failed for event 'storm-1'" in caplog.text

    with pytest.raises(ValueError, match="surf_to_grad"):
        compute_pressures(good_tracks, grid, output=store, resume=True, surf_to_grad=1.3)
    compute_pressures(good_tracks, grid, output=store, resume=True)
    assert store.complete
    xr.testing.assert_equal(store.data, compute_pressures(good_tracks, grid).data)


def test_pressure_exposure_survives_selection_and_supports_no_events(tmp_path, track_frame):
    early = track_frame().assign(year=0)
    late = early.assign(track_id="storm-2", year=4, lat=50.0)
    path = tmp_path / "catalogue.parquet"
    pd.concat([early, late]).to_parquet(path)

    tracks = TrackSet.read_parquet(path, source="iris", bbox=(119, 9, 121, 11), search_radius_deg=0.1)
    assert tracks.track_ids.tolist() == ["storm-1"]
    assert tracks.year_bounds == (0, 4)
    assert tracks.filter_first_years(3).year_bounds == (0, 2)
    assert TrackSet.read_parquet(path, source="iris", year_bounds=(0, 7)).year_bounds == (0, 7)

    empty = tracks.filter_by_minimum_max_wind_speed(51.0)
    grid = RegularGrid(lats=[10.0], lons=[120.0], resolution=1.0)
    store = initialize_pressure_footprints(tmp_path / "empty.zarr", empty, grid)
    assert compute_pressures(empty, grid, output=store).complete
    maps = return_period_maps(PressureFootprintSet.open(store.path), [2, 5], background_basin="wp")
    np.testing.assert_allclose(maps.data, 1008.3)
    assert maps.data.attrs["annual_minima_years"] == 5


def test_pressure_return_period_maps_rank_annual_minima_and_handle_background(tmp_path):
    footprints = PressureFootprintSet(dataset=xr.Dataset(
        data_vars={
            "min_sea_level_pressure_mbar": (("event", "lat", "lon"), [
                [[920], [1050]], [[950], [1030]], [[970], [960]],
            ]),
            "computed": ("event", [True, True, True]),
        },
        coords={"event": ["a", "b", "c"], "year": ("event", [2001, 2001, 2003]),
                "lat": [10.0, 11.0], "lon": [120.0]},
        attrs={"grid_resolution_deg": 1.0, "year_bounds": [2000, 2004]},
    ))
    periods = [10, 6, 4.5, 3, 2, 1]
    path = tmp_path / "maps.zarr"
    maps = return_period_maps(footprints, periods, extreme="min", background_basin="WP", output=path)
    data = ReturnPeriodMapSet.open(path).data
    np.testing.assert_allclose(data.values[:, 0, 0], [920, 920, 945, 970, 1008.3, 1008.3])
    np.testing.assert_allclose(data.values[[1, 3], 1, 0], [960, 1008.3])
    assert data.name == "min_sea_level_pressure_mbar"
    assert data.attrs["units"] == "mbar"
    assert data.attrs["background_pressure_mbar"] == 1008.3
    assert data.attrs["annual_minima_years"] == 5
    assert data.attrs["empirical_min_return_period_years"] == 1.2
    assert data.attrs["empirical_max_return_period_years"] == 6
    with rasterio.open(maps.write_geotiffs(tmp_path / "rasters")[1]) as raster:
        np.testing.assert_array_equal(raster.read(1), [[960], [920]])
        assert raster.crs.to_epsg() == 4326
        assert raster.units == ("mbar",)
        assert raster.tags()["units"] == "mbar"

    other = return_period_maps(footprints, periods, background_basin="WP", background_pressure_pa=100_000)
    pooled = pool_return_period_maps([maps, other], output=tmp_path / "pooled.zarr")
    assert pooled.mean_sea_level_pressure_mbar.sel(return_period=1).values[0, 0] == pytest.approx(1004.15)
    assert pooled.iqr_sea_level_pressure_mbar.attrs["units"] == "mbar"
    wind = ReturnPeriodMapSet(data=data.rename("max_wind_speed_ms").assign_attrs(units="m s-1", extreme="max"))
    with pytest.raises(ValueError, match="different quantity"):
        pool_return_period_maps([maps, wind])
