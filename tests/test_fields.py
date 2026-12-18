import numpy as np
import pytest
import xarray as xr
import zarr

from malkus import (
    RegularGrid, TrackSet, WindFieldSet, WindLevel, WindProfile,
    compute_footprints, compute_winds, initialize_wind_fields,
    initialize_wind_footprints, return_period_maps,
)
import malkus.hazard.fields as fields_module


@pytest.fixture
def grid():
    return RegularGrid.from_bbox((119.5, 9.5, 121.0, 11.0), 0.25)


def test_timestep_roundtrip_has_independent_time_axes(tmp_path, multi_trackset, grid):
    trackset = multi_trackset()
    # Retain a different number of observations for the second event.
    tracks = trackset.tracks.drop(trackset.tracks.index[-1])
    trackset = trackset._with_tracks(tracks)
    expected = initialize_wind_fields(tmp_path / "serial.zarr", trackset, grid)
    baseline = compute_winds(trackset, grid, timestep_output=expected, interpolation_spacing_factor=0.5)
    store = initialize_wind_fields(tmp_path / "vectors.zarr", trackset, grid)
    compute_winds(trackset, grid, timestep_output=store, interpolation_spacing_factor=0.5, n_workers=2, batch_size=1)
    reopened = WindFieldSet.open(store.path)
    assert reopened.complete
    assert reopened.event_ids.tolist() == ["storm-1", "storm-2"]
    assert reopened.data.year.values.tolist() == [2000, 2001]
    assert reopened.data.attrs["input_wind_level"] == "surface"
    assert reopened.data.attrs["profile_wind_level"] == "gradient"
    assert reopened.data.attrs["surf_to_grad"] == 1 / 0.85
    sizes = []
    for event_id in reopened.event_ids:
        event = reopened.get_event(event_id)
        assert event.u_east_ms.dims == ("time", "lat", "lon")
        assert event.u_east_ms.dtype == np.float32
        assert event.time.attrs["timezone"] == "UTC"
        xr.testing.assert_allclose(event, expected.get_event(event_id))
        sizes.append(event.sizes["time"])
    assert sizes[0] > sizes[1]
    footprints = compute_footprints(reopened)
    xr.testing.assert_allclose(footprints.data, baseline.data)
    maps = return_period_maps(footprints, [2])
    assert maps.data.attrs["wind_level"] == "surface"
    assert maps.data.attrs["profile_wind_level"] == "gradient"


def test_station_winds_store_only_paired_coordinates(tmp_path, track_frame):
    tracks = TrackSet(track_frame(), source="iris")
    grid = RegularGrid.from_bbox((119.5, 9.5, 121, 11), 0.25)
    points = fields_module.PointCloud(grid.lats[:2], grid.lons[:2])
    point_ids = np.array(["site-2", "site-1"])
    fields = fields_module.initialize_point_wind_fields(tmp_path / "stations.zarr", tracks, points, point_ids=point_ids)
    fields_module.compute_point_winds(tracks, fields)
    gridded = initialize_wind_fields(tmp_path / "grid.zarr", tracks, grid)
    compute_winds(tracks, grid, timestep_output=gridded)

    reopened = WindFieldSet.open(fields.path)
    reopened.require_complete()
    assert reopened.is_point
    np.testing.assert_array_equal(reopened.points.lats, points.lats)
    np.testing.assert_array_equal(reopened.points.lons, points.lons)
    with reopened.get_event("storm-1") as event, gridded.get_event("storm-1") as reference:
        assert event.lat.dims == event.lon.dims == ("point",)
        assert event.sizes["point"] == 2
        np.testing.assert_array_equal(event.point, point_ids)
        indices = xr.DataArray([0, 1], dims="point")
        for name in fields_module.VECTOR_VARIABLES:
            assert event[name].dims == ("time", "point")
            assert {"lat", "lon"} <= set(event[name].coords)
            np.testing.assert_array_equal(event[name], reference[name].isel(lat=indices, lon=indices))
    with pytest.raises(ValueError, match="full-grid"):
        compute_footprints(reopened)


def test_footprint_uses_maximum_instantaneous_magnitude(multi_trackset, grid, tmp_path):
    fields = initialize_wind_fields(tmp_path / "vectors.zarr", multi_trackset(), grid)
    compute_winds(multi_trackset(), grid, timestep_output=fields)
    for event in zarr.open_group(fields.path, mode="r+")["events"].values():
        event["u_east_ms"][:] = 0
        event["v_north_ms"][:] = 0
        event["u_east_ms"][0] = -3
        event["v_north_ms"][0] = 4
        event["u_east_ms"][1] = 6
    footprints = compute_footprints(fields)
    np.testing.assert_allclose(footprints.data.max_wind_speed_ms, 6)
    output = initialize_wind_footprints(tmp_path / "footprints.zarr", multi_trackset(), grid)
    persisted = compute_footprints(fields, output=output)
    xr.testing.assert_allclose(persisted.data, footprints.data)
    with pytest.raises(ValueError, match="already exist"):
        compute_footprints(fields, output=output)


def test_incomplete_storage_failures_can_be_retried(tmp_path, track_frame, grid, monkeypatch):
    tracks = TrackSet(track_frame(), source="iris")
    store = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)

    write = zarr.Array.__setitem__

    def failing_write(array, key, value):
        if array.path.endswith("u_east_ms"):
            raise OSError("storage write failed")
        return write(array, key, value)

    with monkeypatch.context() as patch:
        patch.setattr(zarr.Array, "__setitem__", failing_write)
        with pytest.raises(OSError, match="storage write failed"):
            compute_winds(tracks, grid, timestep_output=store)
    assert not store.complete
    with pytest.raises(ValueError, match="incomplete"):
        compute_footprints(store)
    with pytest.raises(ValueError, match="incomplete"):
        store.get_event("storm-1")
    compute_winds(tracks, grid, timestep_output=store)
    assert store.complete
    assert np.isfinite(store.get_event("storm-1").u_east_ms).all()


@pytest.mark.parametrize("bad_pressure_hpa", [1008.3, 1015.0])
@pytest.mark.parametrize("output_mode", ["memory", "zarr", "parallel_zarr"])
def test_invalid_pressure_zeros_timestep_and_continues(
    tmp_path, multi_trackset, grid, caplog, bad_pressure_hpa, output_mode,
):
    caplog.set_level("DEBUG", logger=fields_module.__name__)
    original = multi_trackset().tracks
    frame = original.copy()
    frame.loc[frame.index[0], "min_pressure_hpa"] = bad_pressure_hpa
    tracks = TrackSet(frame, source="ibtracs")
    output = None if output_mode == "memory" else initialize_wind_fields(
        tmp_path / "vectors.zarr", tracks, grid,
    )
    workers = 2 if output_mode == "parallel_zarr" else 1
    fields = compute_winds(
        tracks, grid, timestep_output=output, interpolation_frequency="3h",
        n_workers=workers, batch_size=1,
    )
    assert fields.complete
    normal_tracks = TrackSet(original, source="ibtracs")
    normal_store = initialize_wind_fields(tmp_path / "normal.zarr", normal_tracks, grid)
    expected = compute_winds(
        normal_tracks, grid, timestep_output=normal_store, interpolation_frequency="3h",
    )
    xr.testing.assert_allclose(
        fields.data.sel(event="storm-2"), expected.data.sel(event="storm-2"),
    )
    if output is not None:
        event = output.get_event("storm-1")
        for variable in ("u_east_ms", "v_north_ms"):
            np.testing.assert_array_equal(event[variable].isel(time=0), np.zeros(grid.shape))
        assert float(np.hypot(event.u_east_ms.isel(time=1), event.v_north_ms.isel(time=1)).max()) > 0
        xr.testing.assert_allclose(
            event.isel(time=slice(1, None)),
            normal_store.get_event("storm-1").isel(time=slice(1, None)),
        )
        xr.testing.assert_allclose(compute_footprints(output).data, fields.data)
    if workers == 1:
        assert "storm-1" in caplog.text
        assert "2000-01-01 00:00:00+00:00" in caplog.text
        assert "env_pressure_pa must exceed min_pressure_pa" in caplog.text


@pytest.mark.parametrize("failure", ["exception", "nonfinite", "partial_assignment"])
def test_any_evaluation_failure_zeros_both_components_of_only_that_timestep(
    tmp_path, track_frame, grid, monkeypatch, caplog, failure,
):
    caplog.set_level("DEBUG", logger=fields_module.__name__)
    evaluate = fields_module.evaluate_at_points

    def faulty_evaluation(lons, lats, **kwargs):
        if kwargs["min_pressure_pa"] == 94_000:
            if failure == "exception":
                raise RuntimeError("unexpected wind evaluation error")
            if failure == "nonfinite":
                return np.ones_like(lons), np.full_like(lons, np.nan)
            # The first component assignment succeeds before the second fails.
            return np.ones_like(lons), np.ones(len(lats) + 1)
        return evaluate(lons, lats, **kwargs)

    monkeypatch.setattr(fields_module, "evaluate_at_points", faulty_evaluation)
    tracks = TrackSet(track_frame(), source="ibtracs")
    fields = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    compute_winds(tracks, grid, timestep_output=fields, interpolation_frequency="3h")
    event = fields.get_event("storm-1")
    assert fields.complete
    for variable in ("u_east_ms", "v_north_ms"):
        np.testing.assert_array_equal(event[variable].isel(time=1), np.zeros(grid.shape))
    for timestep in (0, 2):
        assert float(np.hypot(event.u_east_ms.isel(time=timestep), event.v_north_ms.isel(time=timestep)).max()) > 0
    assert "Wind evaluation failed" in caplog.text
    assert "2000-01-01 03:00:00+00:00" in caplog.text


def test_all_profile_evaluations_can_fail_without_stopping_run(multi_trackset, grid):
    def failing_profile(*_, **__):
        raise RuntimeError("profile failed")

    fields = compute_winds(
        multi_trackset(), grid,
        profile=WindProfile(failing_profile, WindLevel.GRADIENT),
    )
    assert fields.complete
    np.testing.assert_array_equal(fields.data.max_wind_speed_ms, np.zeros(fields.data.max_wind_speed_ms.shape))


@pytest.mark.parametrize("changed", [
    {"surf_to_grad": 1 / 0.8}, {"interpolation_frequency": "3h"},
    {"downscaling": lambda grid: np.full(grid.shape, 0.5)},
])
def test_partition_writes_reject_incompatible_provenance(tmp_path, multi_trackset, grid, changed):
    tracks = multi_trackset()
    store = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    first = tracks._with_tracks(tracks.get_track("storm-1"))
    second = tracks._with_tracks(tracks.get_track("storm-2"))
    compute_winds(first, grid, timestep_output=store)
    with pytest.raises(ValueError, match="not requested"):
        compute_winds(second, grid, timestep_output=store, **changed)
    assert not store.complete


def test_event_ids_with_path_separators_and_static_storm(tmp_path, track_frame, grid):
    frame = track_frame().iloc[:1].assign(track_id="storm/with spaces")
    tracks = TrackSet(frame, source="iris", wind_level=WindLevel.GRADIENT)
    store = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    compute_winds(tracks, grid, timestep_output=store)
    event = store.get_event("storm/with spaces")
    assert event.sizes["time"] == 1
    assert float(np.hypot(event.u_east_ms, event.v_north_ms).max()) > 0
    assert store.data.attrs["input_wind_level"] == "gradient"
    assert store.data.attrs["wind_level"] == "surface"
    with pytest.raises(KeyError, match="Unknown event"):
        store.get_event("missing")


def test_scalar_stores_are_not_timestep_stores(tmp_path, multi_trackset, grid):
    store = initialize_wind_footprints(tmp_path / "scalar.zarr", multi_trackset(), grid)
    with pytest.raises(ValueError, match="Not a wind timestep store"):
        WindFieldSet.open(store.path)
    with pytest.raises(TypeError, match="WindFieldSet"):
        compute_footprints(store)


def test_timestep_initializer_does_not_overwrite(tmp_path, multi_trackset, grid):
    path = tmp_path / "vectors.zarr"
    tracks = multi_trackset()
    initialize_wind_fields(path, tracks, grid)
    with pytest.raises(zarr.errors.ContainsGroupError):
        initialize_wind_fields(path, tracks, grid)


@pytest.mark.parametrize("factor", [np.nan, -1, np.inf])
def test_invalid_downscaling_is_rejected_before_writing(tmp_path, multi_trackset, grid, factor):
    tracks = multi_trackset()
    store = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    with pytest.raises(ValueError, match="finite and non-negative"):
        compute_winds(tracks, grid, timestep_output=store, downscaling=lambda grid: np.full(grid.shape, factor))
    assert not store.complete


def test_surface_profile_rejects_roughness(multi_trackset, grid):
    profile = WindProfile(lambda radius_m, **_: radius_m * 0, WindLevel.SURFACE)
    with pytest.raises(ValueError, match="Surface-native"):
        compute_winds(multi_trackset(), grid, profile=profile, downscaling=lambda grid: np.ones(grid.shape))


def test_empty_catalogue_has_empty_footprints(multi_trackset, grid, tmp_path):
    tracks = multi_trackset().filter_by_minimum_max_wind_speed(120)
    store = initialize_wind_fields(tmp_path / "empty.zarr", tracks, grid)
    compute_winds(tracks, grid, timestep_output=store)
    assert store.complete
    assert compute_footprints(store).data.sizes["event"] == 0


def test_resume_reuses_completed_events_and_validates_settings(tmp_path, multi_trackset, grid):
    tracks = multi_trackset()
    store = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    first = tracks._with_tracks(tracks.get_track("storm-1"))
    compute_winds(first, grid, timestep_output=store)
    original = store.get_event("storm-1").load()
    output = initialize_wind_footprints(tmp_path / "footprints.zarr", tracks, grid)
    footprints = compute_winds(tracks, grid, output=output, timestep_output=store, resume=True)
    assert store.complete
    xr.testing.assert_identical(store.get_event("storm-1"), original)
    xr.testing.assert_allclose(footprints.data, compute_footprints(store).data)
    # Both products are complete: no interpolation or evaluation is needed.
    compute_winds(tracks, grid, output=output, timestep_output=store, resume=True)
    # Footprints can exist before timestep output is requested.
    extra = initialize_wind_fields(tmp_path / "extra.zarr", tracks, grid)
    compute_winds(tracks, grid, output=output, timestep_output=extra, resume=True)
    assert extra.complete
    xr.testing.assert_allclose(footprints.data, compute_footprints(extra).data)
    with pytest.raises(ValueError, match="surf_to_grad"):
        compute_winds(tracks, grid, timestep_output=store, resume=True, surf_to_grad=1 / 0.8)


def test_same_downscaler_type_with_changed_factors_is_rejected(tmp_path, multi_trackset, grid):
    tracks = multi_trackset()
    store = initialize_wind_fields(tmp_path / "vectors.zarr", tracks, grid)
    compute_winds(
        tracks._with_tracks(tracks.get_track("storm-1")), grid, timestep_output=store,
        downscaling=lambda grid: np.full(grid.shape, 0.7),
    )
    with pytest.raises(ValueError, match="downscaling_factors_sha256"):
        compute_winds(
            tracks._with_tracks(tracks.get_track("storm-2")), grid, timestep_output=store,
            downscaling=lambda grid: np.full(grid.shape, 0.8),
        )
