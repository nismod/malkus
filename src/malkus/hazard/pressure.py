"""Stream Holland sea-level pressures into event minima."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import logging
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from malkus.hazard.grid.grid import PointCloud, RegularGrid
from malkus.tracks.trackset import TrackSet
from malkus.wind.env_pressure import environmental_pressure_hpa
from malkus.wind.evaluate import evaluate_pressure_at_points
from malkus.wind.interpolate import derive_track_motion, interpolate_track
from malkus.wind.levels import DEFAULT_SURF_TO_GRAD, validate_surf_to_grad

from .footprint import (
    PASCALS_PER_MILLIBAR,
    PRESSURE_VARIABLE,
    PressureFootprintSet,
    _check_worker_counts,
    _event_metadata,
    _footprint_dataset,
    _prepare_output,
)


logger = logging.getLogger(__name__)
DEFAULT_PRESSURE_SPACING_FACTOR = 0.3


def compute_pressures(
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    output: PressureFootprintSet | None = None,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
    interpolation_frequency: str | None = None,
    interpolation_spacing_factor: float | None = None,
    n_workers: int = 1,
    batch_size: int = 32,
    resume: bool = False,
) -> PressureFootprintSet:
    """Compute minimum sea-level pressure in millibars for each selected event.

    Use adaptive spacing of 0.3 times the local radius to maximum winds by
    default. Either interpolation mode also evaluates the original observations.
    Failed events stay incomplete. With resume=True, completed events in the
    specified Zarr store are reused and incomplete events are recomputed.
    """

    _check_worker_counts(n_workers, batch_size)
    validate_surf_to_grad(surf_to_grad)
    if interpolation_frequency is not None:
        if interpolation_spacing_factor is not None:
            raise ValueError("interpolation_frequency and interpolation_spacing_factor are mutually exclusive")
        if pd.tseries.frequencies.to_offset(interpolation_frequency).n <= 0:
            raise ValueError("interpolation_frequency must be positive")
    elif interpolation_spacing_factor is None:
        interpolation_spacing_factor = DEFAULT_PRESSURE_SPACING_FACTOR
    if interpolation_spacing_factor is not None and (
        not np.isfinite(interpolation_spacing_factor) or interpolation_spacing_factor <= 0
    ):
        raise ValueError("interpolation_spacing_factor must be finite and positive")
    if resume and output is None:
        raise ValueError("resume requires a persisted output store")
    if output is not None:
        if not isinstance(output, PressureFootprintSet) or not output.is_persisted:
            raise ValueError("output must be an initialized Zarr PressureFootprintSet")
        stored_bounds = output.year_bounds
        if trackset.year_bounds is not None and (
            stored_bounds is None or stored_bounds[0] > trackset.year_bounds[0]
            or stored_bounds[1] < trackset.year_bounds[1]
        ):
            raise ValueError("Output store year bounds must cover the requested catalogue exposure")

    event_ids, years = _event_metadata(trackset)
    reference = trackset.require_wind_speed_reference() if len(event_ids) else trackset.wind_speed_reference
    provenance = {
        **trackset.footprint_metadata,
        "input_wind_level": trackset.wind_level.value,
        "pressure_profile": "holland_1980",
        "surf_to_grad": float(surf_to_grad),
        "interpolation_frequency": interpolation_frequency,
        "interpolation_spacing_factor": interpolation_spacing_factor,
    }
    if reference is not None:
        provenance["input_wind_speed_reference"] = reference.value
    if output is None:
        provenance["year_bounds"] = None if trackset.year_bounds is None else list(trackset.year_bounds)

    root, indices, completed = _prepare_output(output, grid, event_ids, years, provenance, resume)
    if root is None:
        indices = {event_id: index for index, event_id in enumerate(event_ids)}
        minima = np.full((len(event_ids), *grid.shape), np.nan, dtype=np.float32)
        computed = np.zeros(len(event_ids), dtype=bool)
    worker = partial(
        _compute_pressure_event,
        points=grid.flat_points,
        grid_shape=grid.shape,
        output_path=None if output is None else output.path,
        frequency=interpolation_frequency,
        spacing_factor=interpolation_spacing_factor,
        evaluator=partial(
            evaluate_pressure_at_points, wind_level=trackset.wind_level,
            wind_speed_reference=reference, surf_to_grad=surf_to_grad,
        ),
    )
    jobs = ((event_id, track, indices[event_id]) for event_id, track in trackset.iter_tracks()
            if event_id not in completed)

    def collect(results):
        for index, succeeded, minimum in results:
            if succeeded:
                if root is None:
                    minima[index] = minimum
                    computed[index] = True
                else:
                    root["computed"][index] = True

    if n_workers == 1:
        collect(map(worker, jobs))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as executor:
            collect(executor.map(worker, jobs, chunksize=batch_size))
    if output is not None:
        return output
    return PressureFootprintSet(dataset=_footprint_dataset(
        minima, event_ids, years, grid, attrs=provenance, variable=PRESSURE_VARIABLE, computed=computed,
    ))


def _compute_pressure_event(
    job: tuple[str, pd.DataFrame, int],
    *,
    points: PointCloud,
    grid_shape: tuple[int, int],
    output_path: Path | None,
    frequency: str | None,
    spacing_factor: float | None,
    evaluator: Callable,
) -> tuple[int, bool, np.ndarray | None]:
    event_id, track, index = job
    minimum = np.full(points.lats.shape, np.inf, dtype=np.float32)
    time = None
    try:
        pressures = track.get("environmental_pressure_hpa", np.full(len(track), np.nan))
        track = track.assign(environmental_pressure_hpa=[
            environmental_pressure_hpa(basin, pressure)
            for basin, pressure in zip(track["basin_id"], pressures)
        ])
        track = derive_track_motion(interpolate_track(
            track, frequency or "1h", spacing_factor=spacing_factor,
            preserve_observations=True, extra_columns=("environmental_pressure_hpa",),
        ))
        for observation in track.itertuples(index=False):
            time = observation.time_utc
            pressure = evaluator(
                points.lons, points.lats,
                eye_lon=observation.lon, eye_lat=observation.lat,
                max_wind_speed_ms=observation.max_wind_speed_ms,
                radius_to_max_winds_m=observation.radius_to_max_winds_km * 1_000,
                min_pressure_pa=observation.min_pressure_hpa * PASCALS_PER_MILLIBAR,
                env_pressure_pa=observation.environmental_pressure_hpa * PASCALS_PER_MILLIBAR,
                track_heading_deg=observation.translation_heading_deg,
                translation_speed_ms=observation.translation_speed_ms,
            )
            if not np.isfinite(pressure).all():
                raise ValueError("Pressure evaluation returned non-finite values")
            np.minimum(minimum, pressure, out=minimum)
        minimum /= PASCALS_PER_MILLIBAR
        if not np.isfinite(minimum).all() or (minimum <= 0).any():
            raise ValueError("Event minima must contain finite positive pressures")
    except Exception as error:
        logger.warning("Pressure evaluation failed for event %r at %s: %s", event_id, time, error)
        return index, False, None

    minimum = minimum.reshape(grid_shape)
    if output_path is not None:
        zarr.open_group(output_path, mode="r+")[PRESSURE_VARIABLE][index] = minimum
        return index, True, None
    return index, True, minimum
