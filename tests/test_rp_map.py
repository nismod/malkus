from collections.abc import Callable

import numpy as np
import pytest
import rasterio
import xarray as xr
import zarr

from malkus import (
    PressureFootprintSet,
    RegularGrid,
    ReturnPeriodMapSet,
    TrackSet,
    WindFootprintSet,
    initialize_wind_footprints,
    pool_return_period_maps,
    return_period_maps,
)


def test_return_period_maps_uses_annual_maxima_and_plotting_position(tmp_path):
    dataset = xr.Dataset(
        {
            "max_wind_speed_ms": (
                ("event", "lat", "lon"),
                np.array([[[10]], [[20]], [[30]]], dtype=np.float32),
            ),
            "computed": (("event",), [True, True, True]),
        },
        coords={
            "event": ["a", "b", "c"],
            "year": ("event", [2000, 2001, 2002]),
            "lat": [10.0],
            "lon": [120.0],
        },
        attrs={"wind_level": "surface", "grid_resolution_deg": 1.0},
    )
    maps = return_period_maps(
        WindFootprintSet(dataset=dataset), [2, 4], output=tmp_path / "rp.zarr"
    )
    assert isinstance(maps, ReturnPeriodMapSet)
    assert maps.is_persisted
    np.testing.assert_allclose(maps.data.values[:, 0, 0], [20, 30])
    assert maps.data.attrs["plotting_position"] == "(n_years + 1) / rank"
    assert maps.data.attrs["wind_level"] == "surface"
    assert (tmp_path / "rp.zarr").exists()
    reopened_maps = ReturnPeriodMapSet.open(tmp_path / "rp.zarr")
    np.testing.assert_allclose(reopened_maps.data.values, maps.data.values)


def test_return_period_maps_matches_reopened_surface_store(
    tmp_path, multi_trackset: Callable[[], TrackSet]
):
    trackset = multi_trackset()
    grid = RegularGrid.from_bbox((119.5, 9.5, 120.5, 10.5), 1.0)
    store = initialize_wind_footprints(tmp_path / "winds.zarr", trackset, grid)
    root = zarr.open_group(store.path, mode="r+")
    root["max_wind_speed_ms"][:] = np.array([[[10.0]], [[20.0]]])
    root["computed"][:] = True
    persisted_maps = return_period_maps(WindFootprintSet.open(store.path), [3])
    in_memory = WindFootprintSet(
        dataset=xr.Dataset(
            {
                "max_wind_speed_ms": (
                    ("event", "lat", "lon"),
                    np.array([[[10.0]], [[20.0]]]),
                ),
                "computed": (("event",), [True, True]),
            },
            coords={
                "event": trackset.track_ids,
                "year": ("event", [2000, 2001]),
                "lat": grid.lats,
                "lon": grid.lons,
            },
            attrs={"wind_level": "surface", "grid_resolution_deg": grid.resolution},
        )
    )
    in_memory_maps = return_period_maps(in_memory, [3])
    np.testing.assert_allclose(persisted_maps.data.values, [[[20.0]]])
    np.testing.assert_allclose(persisted_maps.data.values, in_memory_maps.data.values)


def test_return_period_map_set_writes_north_up_geotiffs_and_overwrites(tmp_path):
    maps = ReturnPeriodMapSet(
        data=xr.DataArray(
            np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32),
            dims=("return_period", "lat", "lon"),
            coords={
                "return_period": [10.0],
                "lat": [10.0, 11.0],
                "lon": [120.0, 121.0],
            },
            name="max_wind_speed_ms",
            attrs={"grid_resolution_deg": 1.0, "model_family": "emanuel", "wind_level": "surface"},
        )
    )
    paths = maps.write_geotiffs(tmp_path / "maps")
    assert paths == [tmp_path / "maps" / "return_period_10_year.tif"]
    with rasterio.open(paths[0]) as raster:
        assert raster.crs.to_epsg() == 4326
        assert raster.transform.e < 0
        np.testing.assert_allclose(raster.read(1), [[3.0, 4.0], [1.0, 2.0]])
        assert raster.tags()["return_period_years"] == "10"
        assert raster.tags()["units"] == "m s-1"
        assert raster.tags()["variable"] == "max_wind_speed_ms"
        assert raster.tags()["model_family"] == "emanuel"
        assert raster.tags()["wind_level"] == "surface"
    maps.data.values[0, 0, 0] = 9.0
    maps.write_geotiffs(tmp_path / "maps")
    with rasterio.open(paths[0]) as raster:
        np.testing.assert_allclose(raster.read(1), [[3.0, 4.0], [9.0, 2.0]])


def test_geotiff_export_checks_quantity_before_writing_any_maps(tmp_path):
    pressure = tmp_path / "return_period_20_year.tif"
    with rasterio.open(
        pressure, "w", driver="GTiff", width=1, height=1, count=1, dtype="float32",
        crs="EPSG:4326", transform=rasterio.transform.from_origin(119.5, 10.5, 1.0, 1.0),
    ) as previous:
        previous.write(np.array([[950]], dtype=np.float32), 1)
        previous.update_tags(units="mbar")
    wind = ReturnPeriodMapSet(data=xr.DataArray(
        [[[30]], [[40]]],
        dims=("return_period", "lat", "lon"),
        coords={"return_period": [5.0, 20.0], "lat": [10.0], "lon": [120.0]},
        name="max_wind_speed_ms",
        attrs={"grid_resolution_deg": 1.0},
    ))
    with pytest.raises(ValueError, match="Cannot replace pressure output.*with wind maps"):
        wind.write_geotiffs(tmp_path)
    assert not (tmp_path / "return_period_5_year.tif").exists()
    with rasterio.open(pressure) as previous:
        assert previous.read(1).item() == 950


def test_zarr_map_writers_allow_same_quantity_and_reject_other_quantity(tmp_path):
    dataset = xr.Dataset(
        {
            "max_wind_speed_ms": (("event", "lat", "lon"), [[[30.0]]]),
            "min_sea_level_pressure_mbar": (("event", "lat", "lon"), [[[950.0]]]),
            "computed": ("event", [True]),
        },
        coords={"event": ["a"], "year": ("event", [2000]), "lat": [10.0], "lon": [120.0]},
        attrs={"grid_resolution_deg": 1.0, "year_bounds": [2000, 2000]},
    )
    wind = WindFootprintSet(dataset=dataset.drop_vars("min_sea_level_pressure_mbar"))
    pressure = PressureFootprintSet(dataset=dataset.drop_vars("max_wind_speed_ms"))
    wind_path = tmp_path / "wind.zarr"
    wind_maps = return_period_maps(wind, [2], output=wind_path)
    with pytest.raises(ValueError, match="Cannot replace wind output.*with pressure maps"):
        return_period_maps(pressure, [2], background_basin="NA", output=wind_path)
    assert wind_maps.data.item() == 30
    wind.data["max_wind_speed_ms"].values[...] = 40
    assert return_period_maps(wind, [2], output=wind_path).data.item() == 40

    pressure_maps = return_period_maps(pressure, [2], background_basin="NA")
    pool_path = tmp_path / "pool.zarr"
    pool_return_period_maps([pressure_maps], output=pool_path)
    with pytest.raises(ValueError, match="Cannot replace pressure output.*with wind maps"):
        pool_return_period_maps([wind_maps], output=pool_path)
    assert pool_return_period_maps([pressure_maps], output=pool_path).mean_sea_level_pressure_mbar.item() == 950


def test_return_period_rejects_incomplete_stores(
    tmp_path, multi_trackset: Callable[[], TrackSet]
):
    grid = RegularGrid.from_bbox((119.5, 9.5, 121.0, 11.0), 0.25)
    store = initialize_wind_footprints(tmp_path / "winds.zarr", multi_trackset(), grid)
    with pytest.raises(ValueError, match="incomplete"):
        return_period_maps(store, [10])


def test_pool_return_period_maps_calculates_mean_iqr_and_persists(tmp_path):
    coords = {
        "return_period": [5.0, 10.0],
        "lat": [10.0],
        "lon": [120.0, 121.0],
    }
    attrs = {"grid_resolution_deg": 1.0, "epoch": 2020, "wind_level": "surface"}
    values = [
        np.array([[[10.0, np.nan]], [[20.0, 20.0]]]),
        np.array([[[20.0, 30.0]], [[30.0, 40.0]]]),
        np.array([[[30.0, 50.0]], [[40.0, 60.0]]]),
    ]
    maps = [
        ReturnPeriodMapSet(
            data=xr.DataArray(value, dims=("return_period", "lat", "lon"), coords=coords, name="max_wind_speed_ms", attrs=attrs)
        )
        for value in values
    ]
    output = tmp_path / "pooled.zarr"
    pooled = pool_return_period_maps(maps, output=output)
    np.testing.assert_allclose(pooled.mean_wind_speed_ms.values, [[[20.0, 40.0]], [[30.0, 40.0]]])
    np.testing.assert_allclose(pooled.iqr_wind_speed_ms.values, [[[10.0, 10.0]], [[10.0, 20.0]]])
    assert pooled.attrs["pool_size"] == 3
    assert pooled.attrs["wind_level"] == "surface"
    assert "epoch" not in pooled.attrs
    reopened = xr.open_zarr(output, consolidated=False)
    np.testing.assert_allclose(reopened.mean_wind_speed_ms, pooled.mean_wind_speed_ms)


def test_pool_return_period_maps_rejects_mismatched_coordinates():
    base = xr.DataArray(
        np.ones((1, 1, 1)),
        dims=("return_period", "lat", "lon"),
        coords={"return_period": [5.0], "lat": [10.0], "lon": [120.0]},
        name="max_wind_speed_ms",
        attrs={"grid_resolution_deg": 1.0},
    )
    other = base.assign_coords(lon=[121.0])
    with pytest.raises(ValueError, match="different lon"):
        pool_return_period_maps([ReturnPeriodMapSet(data=base), ReturnPeriodMapSet(data=other)])


def test_pool_return_period_maps_applies_weights():
    coords = {"return_period": [5.0], "lat": [10.0], "lon": [120.0]}
    attrs = {"grid_resolution_deg": 1.0}
    maps = [
        ReturnPeriodMapSet(
            data=xr.DataArray(
                [[[value]]],
                dims=("return_period", "lat", "lon"),
                coords=coords,
                name="max_wind_speed_ms",
                attrs=attrs,
            )
        )
        for value in (10.0, 20.0, 30.0)
    ]

    pooled = pool_return_period_maps(maps, weights=[2.0, 1.0, 1.0])

    np.testing.assert_allclose(pooled.mean_wind_speed_ms, [[[17.5]]])
    np.testing.assert_allclose(pooled.iqr_wind_speed_ms, [[[10.8333333333333]]])
    assert pooled.attrs["pool_weight_sum"] == 4.0


@pytest.mark.parametrize("weights", ([1.0], [1.0, np.nan], [-1.0, 1.0], [0.0, 0.0]))
def test_pool_return_period_maps_rejects_invalid_weights(weights):
    data = xr.DataArray(
        np.ones((1, 1, 1)),
        dims=("return_period", "lat", "lon"),
        coords={"return_period": [5.0], "lat": [10.0], "lon": [120.0]},
        name="max_wind_speed_ms",
        attrs={"grid_resolution_deg": 1.0},
    )
    maps = [ReturnPeriodMapSet(data=data), ReturnPeriodMapSet(data=data.copy())]
    with pytest.raises(ValueError, match="weights|weight"):
        pool_return_period_maps(maps, weights=weights)
