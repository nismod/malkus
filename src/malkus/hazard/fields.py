"""Surface wind vectors at every interpolated storm timestep."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
from functools import cached_property
from itertools import islice, repeat
import logging
import multiprocessing as mp
from pathlib import Path
from textwrap import indent
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from malkus.hazard.grid.grid import RegularGrid
from malkus.tracks.source import WindSpeedReference
from malkus.tracks.trackset import TrackSet
from malkus.wind.advection import ADVECTIVE_SPEED_FRACTION
from malkus.wind.env_pressure import ENV_PRESSURE
from malkus.wind.evaluate import evaluate_at_points
from malkus.wind.interpolate import derive_track_motion, interpolate_track
from malkus.wind.levels import DEFAULT_SURF_TO_GRAD, WindLevel, validate_surf_to_grad
from malkus.wind.profiles import WindProfile, holland_1980

from .footprint import (
    _event_metadata,
    _set_provenance,
    _unicode_array,
    _validate_grid,
    _write_coordinate,
)


VECTOR_VARIABLES = ("u_east_ms", "v_north_ms")
FIELD_FORMAT = "surface_vectors_v1"
logger = logging.getLogger(__name__)
type _EventJob = tuple[int, str, pd.DataFrame]
type _EventResult = tuple[int, str, xr.Dataset | None, pd.DataFrame | None]


@dataclass(frozen=True)
class WindFieldSet:
    """A catalogue of final surface vectors with independent event time axes.

    ``data`` is the event/year/completion catalogue. ``get_event(event_id)``
    returns vectors with dimensions ``(time, lat, lon)``. Persisted events live
    in indexed Zarr groups so track IDs may safely contain path separators.
    """

    dataset: xr.Dataset | None = None
    events: dict[str, xr.Dataset] | None = None
    path: Path | None = None

    def __post_init__(self) -> None:
        if (self.dataset is None) == (self.path is None):
            raise ValueError("Provide exactly one of dataset or path")
        if self.dataset is not None:
            _validate_catalogue(self.dataset)
            if self.events is None:
                raise ValueError("In-memory wind fields require event datasets")
            for event_id in self.event_ids:
                if event_id not in self.events:
                    raise ValueError(f"Missing event dataset: {event_id!r}")
                _validate_event(self.events[event_id], self.grid)

    def __repr__(self) -> str:
        path = None if self.path is None else str(self.path)
        return f"WindFieldSet(\n  path={path!r},\n  data=\n{indent(repr(self.data), '    ')}\n)"

    @classmethod
    def open(cls, path: str | Path) -> WindFieldSet:
        """Open a timestep store lazily; scalar footprint stores are rejected."""

        instance = cls(path=Path(path))
        _validate_catalogue(instance.data)
        return instance

    @property
    def data(self) -> xr.Dataset:
        if self.dataset is not None:
            return self.dataset
        return xr.open_zarr(self.path, consolidated=False, mask_and_scale=False, chunks=None)

    @property
    def is_persisted(self) -> bool:
        return self.path is not None

    @cached_property
    def event_ids(self) -> np.ndarray:
        return self.data["event"].values.astype(str)

    @cached_property
    def grid(self) -> RegularGrid:
        data = self.data
        return RegularGrid(
            data["lat"].values, data["lon"].values,
            float(data.attrs["grid_resolution_deg"]),
        )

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
        computed = (
            bool(self.dataset["computed"].values[index]) if self.dataset is not None
            else bool(zarr.open_group(self.path, mode="r")["computed"][index])
        )
        if not computed:
            raise ValueError(f"Wind timesteps are incomplete for event {event_id!r}")
        if self.events is not None:
            event = self.events[event_id]
        else:
            event = xr.open_zarr(
                self.path, group=f"events/{index}", consolidated=False,
                mask_and_scale=False, chunks=None,
            )
        _validate_event(event, self.grid)
        return event


def _validate_catalogue(data: xr.Dataset) -> None:
    if data.attrs.get("wind_field_format") != FIELD_FORMAT:
        raise ValueError("Not a wind timestep store (expected surface vector fields)")
    if data.attrs.get("wind_level") != "surface" or data.attrs.get("wind_speed_reference") != "earth_relative":
        raise ValueError("Wind timesteps must contain earth-relative surface vectors")
    if not {"event", "year", "computed", "lat", "lon"}.issubset(data.variables):
        raise ValueError("Invalid wind timestep catalogue")
    if data["computed"].dims != ("event",) or data["year"].dims != ("event",):
        raise ValueError("computed and year must have dimension (event,)")
    if "grid_resolution_deg" not in data.attrs:
        raise ValueError("Wind timestep catalogue is missing grid_resolution_deg")


def _validate_event(event: xr.Dataset, grid: RegularGrid) -> None:
    for name in VECTOR_VARIABLES:
        if name not in event or event[name].dims != ("time", "lat", "lon"):
            raise ValueError(f"{name} must have dimensions (time, lat, lon)")
    if event.attrs.get("wind_level") != "surface" or event.attrs.get("wind_speed_reference") != "earth_relative":
        raise ValueError("Event vectors must be earth-relative surface winds")
    times = event["time"].values
    if not np.issubdtype(times.dtype, np.datetime64) or not len(times) or np.isnat(times).any():
        raise ValueError("Event times must be non-empty UTC datetimes")
    if (np.diff(times) <= np.timedelta64(0, "ns")).any():
        raise ValueError("Event times must be strictly increasing")
    if not np.array_equal(event["lat"].values, grid.lats) or not np.array_equal(event["lon"].values, grid.lons):
        raise ValueError("Event grid does not match the wind catalogue")


def _catalogue(
    trackset: TrackSet, grid: RegularGrid, attrs: dict[str, Any], *, complete: bool,
) -> xr.Dataset:
    event_ids, years = _event_metadata(trackset)
    return xr.Dataset(
        {"computed": ("event", np.full(len(event_ids), complete))},
        coords={
            "event": _unicode_array(event_ids), "year": ("event", years),
            "lat": grid.lats, "lon": grid.lons,
        },
        attrs={
            **trackset.footprint_metadata, **attrs,
            "wind_field_format": FIELD_FORMAT,
            "input_wind_level": trackset.wind_level.value,
            "grid_resolution_deg": grid.resolution,
            "wind_level": "surface", "wind_speed_reference": "earth_relative",
        },
    )


def initialize_wind_fields(
    path: str | Path,
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    metadata: dict[str, Any] | None = None,
) -> WindFieldSet:
    """Create a new timestep store without replacing an existing store."""

    data = _catalogue(trackset, grid, metadata or {}, complete=False)
    data.to_zarr(
        path, mode="w-", consolidated=False,
        encoding={"computed": {"chunks": (1,)}},
    )
    # Workers only create children of this group; they never mutate the root.
    zarr.open_group(path, mode="r+").create_group("events")
    return WindFieldSet.open(path)


def compute_winds(
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    output: WindFieldSet | None = None,
    profile: WindProfile = holland_1980,
    downscaling: Callable[[RegularGrid], np.ndarray] | None = None,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
    interpolation_frequency: str = "1h",
    interpolation_spacing_factor: float | None = None,
    evaluation_radius_m: float = 1_000_000,
    interpolated_tracks_path: str | Path | None = None,
    storm_qc_path: str | Path | None = None,
    n_workers: int = 1,
    batch_size: int = 32,
    resume: bool = False,
) -> WindFieldSet:
    """Compute final surface vectors for every interpolated track timestep.

    Roughness acts on rotational winds before surface Lin--Chavas advection.
    With ``output`` each worker streams to its own event group; without it,
    complete event cubes are held in memory. Use ``compute_footprints`` next.
    Failed wind evaluations are logged and replaced by zero vectors for that
    timestep; subsequent timesteps and events continue normally.
    ``resume=True`` skips completed output events after checking provenance;
    partially written events are regenerated in full.
    """

    for name, value in (("n_workers", n_workers), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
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
    }
    for name in ("surface_height_m", "gradient_height_m", "land_cover_path", "mapping_path"):
        if hasattr(downscaling, name):
            provenance[name] = getattr(downscaling, name)

    root = None
    completed_ids = set()
    if resume and output is None:
        raise ValueError("resume requires a persisted output store")
    if output is not None:
        if not isinstance(output, WindFieldSet) or not output.is_persisted:
            raise ValueError("output must be an initialized Zarr WindFieldSet")
        _validate_grid(output.grid, grid)
        available = dict(zip(output.event_ids, output.data["year"].values))
        requested, years = _event_metadata(trackset)
        for event_id, year in zip(requested, years):
            if event_id not in available:
                raise ValueError(f"Output store has no events matching {event_id!r}")
            if available[event_id] != year:
                raise ValueError(f"Output store year does not match event {event_id!r}")
        indices = {event_id: index for index, event_id in enumerate(output.event_ids)}
        complete = np.asarray(output.data["computed"].values)
        completed_ids = {event_id for event_id in requested if complete[indices[event_id]]}
        if completed_ids and not resume:
            raise ValueError("Wind timesteps already exist for requested events")
        root = zarr.open_group(output.path, mode="r+")
        _set_provenance(root, provenance)
    else:
        indices = {event_id: index for index, event_id in enumerate(trackset.track_ids)}

    settings = {
        "grid": grid, "profile": profile, "factors": factors,
        "surf_to_grad": surf_to_grad, "wind_level": trackset.wind_level,
        "wind_speed_reference": reference, "evaluation_radius_m": evaluation_radius_m,
        "interpolation_frequency": interpolation_frequency,
        "interpolation_spacing_factor": interpolation_spacing_factor,
        "include_prepared": interpolated_tracks_path is not None or storm_qc_path is not None,
        "output_path": None if output is None else str(output.path),
        "attrs": {**provenance, "wind_level": "surface", "wind_speed_reference": "earth_relative"},
    }
    jobs = (
        (indices[event_id], event_id, track)
        for event_id, track in trackset.iter_tracks() if event_id not in completed_ids
    )
    events = {}
    prepared_tracks = []
    if settings["include_prepared"]:
        # QC covers all requested tracks even when completed fields are reused.
        for event_id in trackset.track_ids:
            if event_id not in completed_ids:
                continue
            prepared_tracks.append((event_id, _prepare_track_for_wind_evaluation(
                trackset.get_track(event_id), interpolation_frequency=interpolation_frequency,
                interpolation_spacing_factor=interpolation_spacing_factor,
                wind_speed_reference=reference, wind_level=trackset.wind_level,
                surf_to_grad=surf_to_grad, profile=profile,
            )))
    for batch in _event_results(jobs, settings, n_workers, batch_size):
        for index, event_id, event, prepared in batch:
            if root is not None:
                root["computed"][index] = True
            else:
                events[event_id] = event
            if prepared is not None:
                prepared_tracks.append((event_id, prepared))
    _write_qc_outputs(
        prepared_tracks, model_family=trackset.model_family,
        interpolated_tracks_path=interpolated_tracks_path, storm_qc_path=storm_qc_path,
    )
    if output is not None:
        return output
    return WindFieldSet(dataset=_catalogue(trackset, grid, provenance, complete=True), events=events)


def _event_results(
    jobs: Iterator[_EventJob], settings: dict[str, Any], n_workers: int, batch_size: int,
) -> Iterator[list[_EventResult]]:
    def batches() -> Iterator[list[_EventJob]]:
        while batch := list(islice(jobs, batch_size)):
            yield batch

    if n_workers == 1:
        for batch in batches():
            yield _compute_event_batch(batch, settings)
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as executor:
            yield from executor.map(_compute_event_batch, batches(), repeat(settings))


def _compute_event_batch(batch: list[_EventJob], settings: dict[str, Any]) -> list[_EventResult]:
    results = []
    for index, event_id, track in batch:
        prepared = _prepare_track_for_wind_evaluation(
            track, interpolation_frequency=settings["interpolation_frequency"],
            interpolation_spacing_factor=settings["interpolation_spacing_factor"],
            wind_speed_reference=settings["wind_speed_reference"],
            wind_level=settings["wind_level"], surf_to_grad=settings["surf_to_grad"],
            profile=settings["profile"],
        )
        event = _compute_event_vectors(index, event_id, prepared, settings)
        results.append((index, event_id, event, prepared if settings["include_prepared"] else None))
    return results


def _compute_event_vectors(
    index: int, event_id: str, track: pd.DataFrame, settings: dict[str, Any],
) -> xr.Dataset | None:
    grid = settings["grid"]
    times = pd.DatetimeIndex(track["time_utc"]).tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    attrs = {**settings["attrs"], "track_id": str(event_id), "year": int(track["year"].iloc[0])}
    coords = {"time": times, "lat": grid.lats, "lon": grid.lons}
    group = None
    if settings["output_path"] is not None:
        parent = zarr.open_group(settings["output_path"], mode="r+")["events"]
        # An incomplete group's previous contents can be safely replaced.
        group = parent.create_group(str(index), overwrite=True)
        group.attrs.update(attrs)
        _write_coordinate(group, "time", times.astype(np.int64), ["time"])
        group["time"].attrs.update({"units": "nanoseconds since 1970-01-01", "calendar": "proleptic_gregorian", "timezone": "UTC"})
        _write_coordinate(group, "lat", grid.lats, ["lat"])
        _write_coordinate(group, "lon", grid.lons, ["lon"])
        for name in VECTOR_VARIABLES:
            array = group.create_dataset(
                name, shape=(len(times), *grid.shape),
                chunks=(1, min(grid.nlat, 256), min(grid.nlon, 256)),
                dtype="float32", fill_value=0.0,
            )
            array.attrs.update({"_ARRAY_DIMENSIONS": ["time", "lat", "lon"], "units": "m s-1"})
    else:
        arrays = {name: np.empty((len(times), *grid.shape), dtype=np.float32) for name in VECTOR_VARIABLES}

    for timestep, (u, v) in enumerate(_iter_surface_vectors(track, settings)):
        for name, values in zip(VECTOR_VARIABLES, (u, v)):
            if group is not None:
                group[name][timestep] = values
            else:
                arrays[name][timestep] = values
    if group is not None:
        return None
    event = xr.Dataset(
        {name: (("time", "lat", "lon"), values) for name, values in arrays.items()},
        coords=coords, attrs=attrs,
    )
    event["time"].attrs["timezone"] = "UTC"
    for name in VECTOR_VARIABLES:
        event[name].attrs["units"] = "m s-1"
    return event


def _iter_surface_vectors(
    track: pd.DataFrame, settings: dict[str, Any],
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield surface vectors, substituting a zero field for any failed timestep."""

    grid = settings["grid"]
    points = grid.flat_points
    factors = settings["factors"]
    for observation in track.itertuples(index=False):
        u = np.zeros(grid.nlat * grid.nlon, dtype=np.float32)
        v = np.zeros_like(u)
        try:
            indices = points.indices_within_radius(
                observation.lat, observation.lon, settings["evaluation_radius_m"]
            )
            if len(indices):
                env_pressure = getattr(observation, "environmental_pressure_hpa", np.nan)
                if pd.isna(env_pressure):
                    env_pressure = ENV_PRESSURE[observation.basin_id]
                u[indices], v[indices] = evaluate_at_points(
                    points.lons[indices], points.lats[indices],
                    eye_lon=observation.lon, eye_lat=observation.lat,
                    max_wind_speed_ms=observation.max_wind_speed_ms,
                    radius_to_max_winds_m=observation.radius_to_max_winds_km * 1_000,
                    min_pressure_pa=observation.min_pressure_hpa * 100,
                    env_pressure_pa=float(env_pressure) * 100,
                    track_heading_deg=observation.translation_heading_deg,
                    translation_speed_ms=observation.translation_speed_ms,
                    wind_speed_reference=settings["wind_speed_reference"],
                    wind_level=settings["wind_level"], surf_to_grad=settings["surf_to_grad"],
                    surface_scale_factors=None if factors is None else factors.ravel()[indices],
                    profile=settings["profile"], return_components=True,
                )
                if not np.isfinite(u).all() or not np.isfinite(v).all():
                    raise ValueError("Wind evaluation returned non-finite surface vectors")
        except Exception as error:
            # Component assignment can fail after modifying one array, so reset both.
            u.fill(0)
            v.fill(0)
            logger.warning(
                "Wind evaluation failed for event %r at %s; using zero vectors: %s",
                observation.track_id, observation.time_utc, error,
            )
        yield u.reshape(grid.shape), v.reshape(grid.shape)


def _prepare_track_for_wind_evaluation(
    track: pd.DataFrame,
    *,
    interpolation_frequency: str,
    interpolation_spacing_factor: float | None = None,
    wind_speed_reference: WindSpeedReference,
    wind_level: WindLevel = WindLevel.SURFACE,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
    profile: WindProfile = holland_1980,
) -> pd.DataFrame:
    """Interpolate a track and add motion and wind-frame QC fields."""

    validate_surf_to_grad(surf_to_grad)
    wind_level = WindLevel(wind_level)
    interpolated = interpolate_track(
        track,
        interpolation_frequency,
        spacing_factor=interpolation_spacing_factor,
    )
    if len(interpolated) == 1:
        result = interpolated.copy()
        result["translation_heading_deg"] = 0.0
        result["translation_speed_ms"] = 0.0
        result["translation_acceleration_ms2"] = 0.0
    else:
        result = derive_track_motion(interpolated)

    advective_wind_speed = (
        result["translation_speed_ms"].to_numpy(dtype=float)
        * ADVECTIVE_SPEED_FRACTION
    )
    maximum_wind_speed = result["max_wind_speed_ms"].to_numpy(dtype=float)
    if wind_level == WindLevel.GRADIENT:
        maximum_wind_speed = maximum_wind_speed * surf_to_grad
    if wind_speed_reference == WindSpeedReference.EARTH_RELATIVE:
        rotational_wind_speed = maximum_wind_speed - advective_wind_speed
    elif wind_speed_reference == WindSpeedReference.EYE_RELATIVE:
        rotational_wind_speed = maximum_wind_speed
    else:
        raise ValueError(f"cannot interpret {wind_speed_reference=}")
    rotational_wind_nonpositive = rotational_wind_speed <= 0
    chi = np.divide(
        advective_wind_speed,
        rotational_wind_speed,
        out=np.full(len(result), np.inf, dtype=float),
        where=~rotational_wind_nonpositive,
    )
    result["surface_max_wind_speed_ms"] = maximum_wind_speed
    result["input_wind_level"] = wind_level.value
    result["profile_wind_level"] = profile.wind_level.value
    result["profile_max_wind_speed_ms"] = rotational_wind_speed / (
        surf_to_grad if profile.wind_level == WindLevel.GRADIENT else 1.0
    )
    # Existing advection/rotation QC columns are surface-level quantities.
    result["wind_level"] = WindLevel.SURFACE.value
    result["advective_wind_speed_ms"] = advective_wind_speed
    result["rotational_max_wind_speed_ms"] = rotational_wind_speed
    result["chi"] = chi
    result["rotational_wind_nonpositive"] = rotational_wind_nonpositive
    return result


def _write_qc_outputs(
    prepared_tracks: list[tuple[str, pd.DataFrame]],
    *,
    model_family: str | None,
    interpolated_tracks_path: str | Path | None,
    storm_qc_path: str | Path | None,
) -> None:
    """Optionally persist per-timestep and per-storm wind-generation QC."""

    paths = [
        Path(path)
        for path in (interpolated_tracks_path, storm_qc_path)
        if path is not None
    ]
    if not paths:
        return

    tables = [track for _, track in prepared_tracks]
    if tables:
        interpolated_tracks = pd.concat(tables, ignore_index=True)
    else:
        interpolated_tracks = pd.DataFrame()
    interpolated_tracks = interpolated_tracks.drop(columns="geometry", errors="ignore")
    interpolated_tracks["model_family"] = model_family

    if storm_qc_path is not None:
        storm_qc = _storm_qc_summary(interpolated_tracks)
        storm_qc.to_parquet(storm_qc_path, index=False)
    if interpolated_tracks_path is not None:
        interpolated_tracks.to_parquet(interpolated_tracks_path, index=False)


def _storm_qc_summary(interpolated_tracks: pd.DataFrame) -> pd.DataFrame:
    if interpolated_tracks.empty:
        return pd.DataFrame(
            columns=[
                "track_id",
                "year",
                "wind_level",
                "input_wind_level",
                "profile_wind_level",
                "max_profile_wind_speed_ms",
                "model_family",
                "max_advective_wind_speed_ms",
                "max_rotational_max_wind_speed_ms",
                "max_chi",
                "max_abs_translation_acceleration_ms2",
                "n_nonpositive_rotational_wind_observations",
            ]
        )
    summary = interpolated_tracks.assign(
        abs_translation_acceleration_ms2=interpolated_tracks[
            "translation_acceleration_ms2"
        ].abs()
    ).groupby("track_id", sort=False).agg(
        year=("year", "first"),
        wind_level=("wind_level", "first"),
        input_wind_level=("input_wind_level", "first"),
        profile_wind_level=("profile_wind_level", "first"),
        max_profile_wind_speed_ms=("profile_max_wind_speed_ms", "max"),
        model_family=("model_family", "first"),
        max_advective_wind_speed_ms=("advective_wind_speed_ms", "max"),
        max_rotational_max_wind_speed_ms=("rotational_max_wind_speed_ms", "max"),
        max_chi=("chi", "max"),
        max_abs_translation_acceleration_ms2=(
            "abs_translation_acceleration_ms2",
            "max",
        ),
        n_nonpositive_rotational_wind_observations=(
            "rotational_wind_nonpositive",
            "sum",
        ),
    )
    return summary.reset_index()

