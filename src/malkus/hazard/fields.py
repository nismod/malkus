"""Stream surface winds into event footprints and optional timestep stores."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import cached_property, partial
import hashlib
from itertools import islice
import logging
import multiprocessing as mp
from pathlib import Path
from textwrap import indent
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm
import xarray as xr
import zarr

from malkus.hazard.grid.grid import PointCloud, RegularGrid
from malkus.tracks.trackset import TrackSet
from malkus.wind.env_pressure import environmental_pressure_hpa
from malkus.wind.evaluate import evaluate_at_points
from malkus.wind.interpolate import derive_track_motion, interpolate_track
from malkus.wind.levels import DEFAULT_SURF_TO_GRAD, WindLevel, validate_surf_to_grad
from malkus.wind.profiles import WindProfile, holland_1980

from .footprint import (
    WIND_VARIABLE,
    WindFootprintSet,
    _check_worker_counts,
    _event_metadata,
    _footprint_dataset,
    _grid_from_dataset,
    _maximum_wind,
    _prepare_output,
    _unicode_array,
    _write_coordinate,
)


VECTOR_VARIABLES = ("u_east_ms", "v_north_ms")
FIELD_FORMAT = "surface_vectors_v1"
logger = logging.getLogger(__name__)
_WIND_WORKER: Callable | None = None


@dataclass(frozen=True)
class WindFieldSet:
    """Disk-backed surface vectors with independent event time axes.

    The root dataset is an event/year/completion catalogue. Indexed event
    groups store vectors on (time, lat, lon) or on (time, point) with paired
    latitude and longitude coordinates.
    """

    path: Path

    def __repr__(self) -> str:
        return f"WindFieldSet(\n  path={str(self.path)!r},\n  data=\n{indent(repr(self.data), '    ')}\n)"

    @classmethod
    def open(cls, path: str | Path) -> WindFieldSet:
        """Open an existing timestep store without loading its vector arrays."""

        instance = cls(path=Path(path))
        data = instance.data
        if data.attrs.get("wind_field_format") != FIELD_FORMAT:
            raise ValueError("Not a wind timestep store (expected surface vector fields)")
        if data.attrs.get("wind_level") != "surface" or data.attrs.get("wind_speed_reference") != "earth_relative":
            raise ValueError("Wind timesteps must contain earth-relative surface vectors")
        if not {"event", "year", "computed", "lat", "lon"}.issubset(data.variables):
            raise ValueError("Invalid wind timestep catalogue")
        if data["computed"].dims != ("event",) or data["year"].dims != ("event",):
            raise ValueError("computed and year must have dimension (event,)")
        if "point" in data.dims:
            if any(data[name].dims != ("point",) for name in ("point", "lat", "lon")) or not data.sizes["point"]:
                raise ValueError("Point wind timesteps require paired point coordinates")
        elif "sampled_cell_ids" in data.attrs:
            raise ValueError("Rerun the station hindcast to create a point timestep store")
        elif "grid_resolution_deg" not in data.attrs:
            raise ValueError("Wind timestep catalogue is missing grid_resolution_deg")
        return instance

    @property
    def data(self) -> xr.Dataset:
        return xr.open_zarr(self.path, consolidated=False, mask_and_scale=False, chunks=None)

    @cached_property
    def event_ids(self) -> np.ndarray:
        return self.data["event"].values.astype(str)

    @cached_property
    def grid(self) -> RegularGrid:
        if self.is_point:
            raise ValueError("Point wind timesteps have no regular grid")
        return _grid_from_dataset(self.data)

    @cached_property
    def is_point(self) -> bool:
        """Whether event vectors use paired points instead of a regular grid."""

        return "point" in self.data.dims

    @cached_property
    def points(self) -> PointCloud:
        if not self.is_point:
            raise ValueError("Expected a point wind timestep store")
        with self.data as data:
            return PointCloud(data["lat"].values, data["lon"].values)

    @cached_property
    def point_ids(self) -> np.ndarray:
        if not self.is_point:
            raise ValueError("Expected a point wind timestep store")
        with self.data as data:
            return data["point"].values

    @cached_property
    def _event_indices(self) -> dict[str, int]:
        return {event_id: index for index, event_id in enumerate(self.event_ids)}

    @property
    def complete(self) -> bool:
        return bool(np.asarray(self.data["computed"].values).all())

    def require_complete(self) -> None:
        data = self.data
        missing = data["event"].values[~np.asarray(data["computed"].values, dtype=bool)]
        if len(missing):
            raise ValueError(f"Wind timesteps are incomplete; missing events: {missing[:5].tolist()}")

    def get_event(self, event_id: str) -> xr.Dataset:
        """Return a complete event's surface vector fields and UTC times."""

        if event_id not in self._event_indices:
            raise KeyError(f"Unknown event: {event_id}")
        index = self._event_indices[event_id]
        if not bool(zarr.open_group(self.path, mode="r")["computed"][index]):
            raise ValueError(f"Wind timesteps are incomplete for event {event_id!r}")
        event = xr.open_zarr(
            self.path, group=f"events/{index}", consolidated=False,
            mask_and_scale=False, chunks=None,
        )
        dims = ("time", "point") if self.is_point else ("time", "lat", "lon")
        for name in VECTOR_VARIABLES:
            if name not in event or event[name].dims != dims:
                raise ValueError(f"{name} must have dimensions {dims}")
        if event.attrs.get("wind_level") != "surface" or event.attrs.get("wind_speed_reference") != "earth_relative":
            raise ValueError("Event vectors must be earth-relative surface winds")
        times = event["time"].values
        if not np.issubdtype(times.dtype, np.datetime64) or not len(times) or np.isnat(times).any():
            raise ValueError("Event times must be non-empty UTC datetimes")
        if (np.diff(times) <= np.timedelta64(0, "ns")).any():
            raise ValueError("Event times must be strictly increasing")
        locations = self.points if self.is_point else self.grid
        if not np.array_equal(event["lat"].values, locations.lats) or not np.array_equal(event["lon"].values, locations.lons):
            raise ValueError("Event locations do not match the wind catalogue")
        if self.is_point and not np.array_equal(event["point"].values, self.point_ids):
            raise ValueError("Event point IDs do not match the wind catalogue")
        return event


def initialize_wind_fields(
    path: str | Path,
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    metadata: dict[str, Any] | None = None,
) -> WindFieldSet:
    """Create a new gridded timestep store."""

    return _initialize_wind_fields(
        path, trackset, {"lat": grid.lats, "lon": grid.lons},
        {**(metadata or {}), "grid_resolution_deg": grid.resolution},
    )


def initialize_point_wind_fields(
    path: str | Path,
    trackset: TrackSet,
    points: PointCloud,
    *,
    point_ids: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> WindFieldSet:
    """Create a new timestep store at paired latitude and longitude coordinates."""

    if not len(points.lats):
        raise ValueError("A point timestep store requires at least one point")
    ids = pd.Index(point_ids, dtype="string")
    if len(ids) != len(points.lats) or ids.hasnans or not ids.is_unique or (ids.str.strip() == "").any():
        raise ValueError("Point IDs must be unique and nonempty, with one per location")
    return _initialize_wind_fields(
        path, trackset, {
            "point": _unicode_array(ids.to_numpy(dtype=str)), "lat": ("point", points.lats),
            "lon": ("point", points.lons),
        },
        metadata or {},
    )


def _initialize_wind_fields(path, trackset, spatial_coords, metadata) -> WindFieldSet:
    event_ids, years = _event_metadata(trackset)
    data = xr.Dataset(
        {"computed": ("event", np.zeros(len(event_ids), dtype=bool))},
        coords={
            "event": _unicode_array(event_ids), "year": ("event", years),
            **spatial_coords,
        },
        attrs={
            **trackset.footprint_metadata, **metadata,
            "wind_field_format": FIELD_FORMAT,
            "input_wind_level": trackset.wind_level.value,
            "wind_level": "surface", "wind_speed_reference": "earth_relative",
        },
    )
    data.to_zarr(
        path, mode="w-", consolidated=False,
        encoding={"computed": {"chunks": (1,)}},
    )
    zarr.open_group(path, mode="r+").create_group("events")
    return WindFieldSet.open(path)


def compute_point_winds(
    trackset: TrackSet,
    output: WindFieldSet,
    *,
    surface_factors: np.ndarray | None = None,
    profile: WindProfile = holland_1980,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
    interpolation_frequency: str = "1h",
    n_workers: int = 1,
    show_progress: bool = False,
) -> WindFieldSet:
    """Evaluate surface wind time series into an empty point store."""

    _check_worker_counts(n_workers, 1)
    validate_surf_to_grad(surf_to_grad)
    if not isinstance(profile, WindProfile):
        raise TypeError("profile must be a WindProfile declaring its wind_level")
    points = output.points
    event_ids, years = _event_metadata(trackset)
    with output.data as data:
        if not np.array_equal(data["event"].values, event_ids) or not np.array_equal(data["year"].values, years):
            raise ValueError("The point store event catalogue must match the requested tracks")
        if data["computed"].values.any():
            raise ValueError("The point store already contains computed events")
    factors = None
    if surface_factors is not None:
        factors = np.asarray(surface_factors, dtype=np.float32)
        if factors.shape != points.lats.shape or not np.isfinite(factors).all() or (factors < 0).any():
            raise ValueError("Point surface factors must be finite and non-negative, with one per location")
        if profile.wind_level == WindLevel.SURFACE:
            raise ValueError("Surface-native profiles cannot use gradient-to-surface downscaling")
    reference = trackset.require_wind_speed_reference()
    root = zarr.open_group(output.path, mode="r+")
    root.attrs.update({
        "wind_profile": profile.name, "input_wind_speed_reference": reference.value,
        "surf_to_grad": surf_to_grad, "interpolation_frequency": interpolation_frequency,
    })
    worker = partial(
        _evaluate_point_event, points=points, factors=factors, frequency=interpolation_frequency,
        evaluator=partial(
            evaluate_at_points, profile=profile, wind_level=trackset.wind_level,
            wind_speed_reference=reference, surf_to_grad=surf_to_grad, return_components=True,
        ),
    )
    jobs = trackset.iter_tracks()
    workers = min(n_workers, len(event_ids))
    if workers <= 1:
        _write_point_events(output, root, map(worker, jobs), show_progress=show_progress)
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_initialize_wind_worker, initargs=(worker,)) as pool:
            _write_point_events(output, root, pool.imap_unordered(_run_wind_job, jobs), show_progress=show_progress)
    output.require_complete()
    return output


def _evaluate_point_event(job, *, points, factors, evaluator, frequency):
    event_id, track = job
    track = derive_track_motion(interpolate_track(track, frequency))
    vectors = np.stack(list(_iter_surface_vectors(track, points, evaluator, factors, 1_000_000)))
    return event_id, track["time_utc"], track["year"].iloc[0], vectors


def _write_point_events(output, root, results, *, show_progress):
    attrs = dict(root.attrs)
    for event_id, times, year, vectors in tqdm(
        results, total=len(output.event_ids), desc="Evaluating point winds", unit="storm", disable=not show_progress,
    ):
        index = output._event_indices[event_id]
        group = _initialize_event_vectors(
            root, index, event_id, output.points, time_utc=times, year=year, attrs=attrs, point_ids=output.point_ids,
        )
        for component, name in enumerate(VECTOR_VARIABLES):
            group[name][:] = vectors[:, component, :]
        root["computed"][index] = True


def compute_winds(
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    output: WindFootprintSet | None = None,
    timestep_output: WindFieldSet | None = None,
    profile: WindProfile = holland_1980,
    downscaling: Callable[[RegularGrid], np.ndarray] | None = None,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
    interpolation_frequency: str = "1h",
    interpolation_spacing_factor: float | None = None,
    evaluation_radius_m: float = 1_000_000,
    n_workers: int = 1,
    batch_size: int = 32,
    resume: bool = False,
    show_progress: bool = False,
) -> WindFootprintSet:
    """Compute maximum-speed footprints, optionally saving surface vectors.

    Each timestep contributes to the running maximum and, when requested, is
    written to timestep_output. No event time cubes are held in memory.
    Failed wind evaluations log a warning and contribute zero vectors.
    Gradient-profile rotation and background share one surface scale factor.
    With resume=True, completed outputs are reused and incomplete events are
    regenerated. Completed timesteps can supply missing footprints.
    In parallel, batch_size bounds the number of outstanding events per worker.
    Set show_progress=True to display completed and reused storms.
    """

    _check_worker_counts(n_workers, batch_size)
    validate_surf_to_grad(surf_to_grad)
    if not np.isfinite(evaluation_radius_m) or evaluation_radius_m <= 0:
        raise ValueError("evaluation_radius_m must be finite and positive")
    if not isinstance(profile, WindProfile):
        raise TypeError("profile must be a WindProfile declaring its wind_level")
    reference = trackset.require_wind_speed_reference()
    factors = None
    if downscaling is not None:
        if profile.wind_level == WindLevel.SURFACE:
            raise ValueError("Surface-native profiles cannot use gradient-to-surface downscaling")
        if not callable(downscaling):
            raise TypeError("downscaling must be callable and return grid-aligned factors")
        factors = np.asarray(downscaling(grid), dtype=np.float32)
        if factors.shape != grid.shape:
            raise ValueError("Downscaling factors must have the wind grid shape")
        if not np.isfinite(factors).all() or (factors < 0).any():
            raise ValueError("Downscaling factors must be finite and non-negative")
    provenance = {
        **trackset.footprint_metadata,
        "input_wind_level": trackset.wind_level.value,
        "input_wind_speed_reference": reference.value,
        "wind_profile": profile.name,
        "profile_wind_level": profile.wind_level.value,
        "surf_to_grad": float(surf_to_grad),
        "interpolation_frequency": interpolation_frequency,
        "interpolation_spacing_factor": interpolation_spacing_factor,
        "evaluation_radius_m": evaluation_radius_m,
        "downscaling_method": (
            type(downscaling).__name__ if downscaling is not None
            else "uniform" if profile.wind_level == WindLevel.GRADIENT else "none"
        ),
        "downscaling_factors_sha256": None if factors is None else hashlib.sha256(factors.tobytes()).hexdigest(),
        "wind_level": "surface", "wind_speed_reference": "earth_relative",
    }
    for name in ("surface_height_m", "gradient_height_m", "land_cover_path", "mapping_path"):
        if hasattr(downscaling, name):
            provenance[name] = getattr(downscaling, name)
    if resume and output is None and timestep_output is None:
        raise ValueError("resume requires a persisted output store")
    if output is not None and (not isinstance(output, WindFootprintSet) or not output.is_persisted):
        raise ValueError("output must be an initialized Zarr WindFootprintSet")
    if timestep_output is not None and not isinstance(timestep_output, WindFieldSet):
        raise ValueError("timestep_output must be an initialized Zarr WindFieldSet")
    if timestep_output is not None and timestep_output.is_point:
        raise ValueError("Wind footprint computation requires a full-grid timestep store")
    if output is not None and timestep_output is not None and Path(output.path).resolve() == Path(timestep_output.path).resolve():
        raise ValueError("Footprints and timesteps must use different output paths")

    event_ids, years = _event_metadata(trackset)
    footprint_root, footprint_indices, footprint_done = _prepare_output(
        output, grid, event_ids, years, provenance, resume,
    )
    timestep_root, timestep_indices, timestep_done = _prepare_output(
        timestep_output, grid, event_ids, years, provenance, resume,
    )
    worker = partial(
        _compute_event, grid=grid, factors=factors, attrs=provenance,
        evaluator=partial(
            evaluate_at_points, profile=profile, wind_level=trackset.wind_level,
            wind_speed_reference=reference, surf_to_grad=surf_to_grad, return_components=True,
        ),
        interpolation_frequency=interpolation_frequency,
        interpolation_spacing_factor=interpolation_spacing_factor,
        evaluation_radius_m=evaluation_radius_m,
        timestep_path=None if timestep_output is None else timestep_output.path,
        footprint_path=None if output is None else output.path,
    )
    reused = footprint_done if timestep_output is None else footprint_done & timestep_done
    jobs = (
        (event_id, track, footprint_indices.get(event_id), timestep_indices.get(event_id),
         event_id in footprint_done, event_id in timestep_done)
        for event_id, track in trackset.iter_tracks()
        if event_id not in reused
    )
    maxima = {}
    remaining = len(event_ids) - len(reused)
    with tqdm(
        total=len(event_ids), initial=len(reused), desc="Evaluating wind fields",
        unit="storm", mininterval=1.0, disable=not show_progress,
    ) as progress:
        def collect(event_id, maximum):
            if timestep_root is not None:
                timestep_root["computed"][timestep_indices[event_id]] = True
            if footprint_root is not None:
                footprint_root["computed"][footprint_indices[event_id]] = True
            else:
                maxima[event_id] = maximum
            progress.update()

        if n_workers == 1:
            for result in map(worker, jobs):
                collect(*result)
        elif remaining:
            workers = min(n_workers, remaining)
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn"),
                initializer=_initialize_wind_worker, initargs=(worker,),
            ) as executor:
                queue_size = min(remaining, workers * batch_size)
                pending = {executor.submit(_run_wind_job, job) for job in islice(jobs, queue_size)}
                while pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        collect(*future.result())
                    pending.update(executor.submit(_run_wind_job, job) for job in islice(jobs, len(completed)))
    if output is not None:
        return output
    array = np.stack([maxima[event_id] for event_id in event_ids]) if maxima else np.empty(
        (0, *grid.shape), dtype=np.float32,
    )
    return WindFootprintSet(dataset=_footprint_dataset(array, event_ids, years, grid, attrs=provenance))


def _initialize_wind_worker(worker: Callable) -> None:
    # Send the grid and roughness arrays once per process.
    global _WIND_WORKER
    _WIND_WORKER = worker


def _run_wind_job(job):
    assert _WIND_WORKER is not None
    return _WIND_WORKER(job)


def _initialize_event_vectors(
    root: zarr.Group, index: int, event_id: str, locations: RegularGrid | PointCloud, *,
    time_utc: pd.Series | pd.DatetimeIndex, year: int, attrs: dict[str, Any], point_ids: np.ndarray | None = None,
) -> zarr.Group:
    times = pd.DatetimeIndex(time_utc).as_unit("ns").asi8
    group = root["events"].create_group(str(index), overwrite=True)
    group.attrs.update({**attrs, "track_id": str(event_id), "year": int(year)})
    _write_coordinate(group, "time", times, ["time"])
    group["time"].attrs.update({"units": "nanoseconds since 1970-01-01", "calendar": "proleptic_gregorian", "timezone": "UTC"})
    is_point = isinstance(locations, PointCloud)
    if is_point:
        npoint = len(locations.lats)
        _write_coordinate(group, "point", point_ids, ["point"])
        shape = (len(times), npoint)
        chunks = (min(len(times), 256), min(npoint, 64))
        dims = ["time", "point"]
    else:
        shape = (len(times), *locations.shape)
        chunks = (1, min(locations.nlat, 256), min(locations.nlon, 256))
        dims = ["time", "lat", "lon"]
    _write_coordinate(group, "lat", locations.lats, ["point"] if is_point else ["lat"])
    _write_coordinate(group, "lon", locations.lons, ["point"] if is_point else ["lon"])
    for name in VECTOR_VARIABLES:
        array = group.create_dataset(
            name, shape=shape, chunks=chunks, dtype="float32", fill_value=np.nan if is_point else 0.0,
        )
        array.attrs.update({"_ARRAY_DIMENSIONS": dims, "units": "m s-1"})
        if is_point:
            array.attrs["coordinates"] = "lat lon"
    return group


def _compute_event(
    job: tuple[str, pd.DataFrame, int | None, int | None, bool, bool], *,
    grid: RegularGrid, factors: np.ndarray | None, attrs: dict[str, Any],
    evaluator: Callable, interpolation_frequency: str,
    interpolation_spacing_factor: float | None, evaluation_radius_m: float,
    timestep_path: Path | None, footprint_path: Path | None,
) -> tuple[str, np.ndarray | None]:
    event_id, track, footprint_index, timestep_index, footprint_done, timestep_done = job
    if timestep_done:
        maximum = _maximum_wind(WindFieldSet.open(timestep_path).get_event(event_id))
    else:
        track = derive_track_motion(interpolate_track(
            track, interpolation_frequency, spacing_factor=interpolation_spacing_factor,
        ))
        group = None
        if timestep_path is not None:
            root = zarr.open_group(timestep_path, mode="r+")
            group = _initialize_event_vectors(
                root, timestep_index, event_id, grid,
                time_utc=track["time_utc"], year=track["year"].iloc[0], attrs=attrs,
            )
        maximum = np.zeros(grid.shape, dtype=np.float32)
        for timestep, (u, v) in enumerate(_iter_surface_vectors(track, grid.flat_points, evaluator, factors, evaluation_radius_m)):
            u, v = u.reshape(grid.shape), v.reshape(grid.shape)
            if group is not None:
                group["u_east_ms"][timestep] = u
                group["v_north_ms"][timestep] = v
            np.maximum(maximum, np.hypot(u, v), out=maximum)
    if footprint_path is not None:
        if not footprint_done:
            zarr.open_group(footprint_path, mode="r+")[WIND_VARIABLE][footprint_index] = maximum
        return event_id, None
    return event_id, maximum


def _iter_surface_vectors(
    track: pd.DataFrame, points: PointCloud, evaluator: Callable,
    factors: np.ndarray | None, evaluation_radius_m: float,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield surface vectors, substituting a zero field for any failed timestep."""

    for observation in track.itertuples(index=False):
        u = np.zeros(len(points.lats), dtype=np.float32)
        v = np.zeros_like(u)
        try:
            indices = points.indices_within_radius(observation.lat, observation.lon, evaluation_radius_m)
            if len(indices):
                env_pressure = environmental_pressure_hpa(
                    observation.basin_id, getattr(observation, "environmental_pressure_hpa", np.nan),
                )
                u[indices], v[indices] = evaluator(
                    points.lons[indices], points.lats[indices],
                    eye_lon=observation.lon, eye_lat=observation.lat,
                    max_wind_speed_ms=observation.max_wind_speed_ms,
                    radius_to_max_winds_m=observation.radius_to_max_winds_km * 1_000,
                    min_pressure_pa=observation.min_pressure_hpa * 100,
                    env_pressure_pa=env_pressure * 100,
                    track_heading_deg=observation.translation_heading_deg,
                    translation_speed_ms=observation.translation_speed_ms,
                    surface_scale_factors=None if factors is None else factors.ravel()[indices],
                )
                if not np.isfinite(u).all() or not np.isfinite(v).all():
                    raise ValueError("Wind evaluation returned non-finite surface vectors")
        except Exception as error:
            # Assignment may fail after modifying one component; reset both.
            u.fill(0)
            v.fill(0)
            logger.debug(
                "Wind evaluation failed for event %r at %s; using zero vectors: %s",
                observation.track_id, observation.time_utc, error,
            )
        yield u, v

