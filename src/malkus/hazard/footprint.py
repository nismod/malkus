"""Scalar wind and pressure event footprints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import indent
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self
from urllib.parse import quote

import numpy as np
import xarray as xr
import zarr

from malkus.hazard.geotiff import _write_grid_geotiff
from malkus.hazard.grid.grid import RegularGrid
from malkus.tracks.trackset import TrackSet

if TYPE_CHECKING:
    from .fields import WindFieldSet

@dataclass(frozen=True)
class _Quantity:
    name: str
    variable: str
    units: str
    extreme: Literal["min", "max"]
    mean_variable: str
    iqr_variable: str


_WIND = _Quantity(
    "wind", "max_wind_speed_ms", "m s-1", "max", "mean_wind_speed_ms", "iqr_wind_speed_ms",
)
_PRESSURE = _Quantity(
    "pressure", "min_sea_level_pressure_mbar", "mbar", "min",
    "mean_sea_level_pressure_mbar", "iqr_sea_level_pressure_mbar",
)
WIND_VARIABLE = _WIND.variable
PRESSURE_VARIABLE = _PRESSURE.variable
PASCALS_PER_MILLIBAR = 100
PRESSURE_ATTRS = {"units": _PRESSURE.units, "long_name": "TC-associated minimum sea-level pressure"}


@dataclass(frozen=True)
class _FootprintSet:
    """Event footprints in memory or stored in Zarr.

    The underlying dataset has dimensions ``(event, lat, lon)``. ``event`` is
    the source ``TrackSet.track_id`` and ``computed(event)`` records whether a
    worker has successfully written the event's complete footprint.
    """

    dataset: xr.Dataset | None = None
    path: Path | None = None
    _quantity: ClassVar[_Quantity]

    def __post_init__(self) -> None:
        if (self.dataset is None) == (self.path is None):
            raise ValueError("Provide exactly one of dataset or path")
        if self.dataset is not None:
            _validate_footprint_dataset(self.dataset, self._quantity.variable)

    def __repr__(self) -> str:
        """Return the backing store location and xarray dataset summary."""

        path = None if self.path is None else str(self.path)
        return (
            f"{type(self).__name__}(\n"
            f"  path={path!r},\n"
            "  data=\n"
            f"{indent(repr(self.data), '    ')}\n"
            ")"
        )

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Open an existing Zarr footprint store without loading the fields."""

        instance = cls(path=Path(path))
        _validate_footprint_dataset(instance.data, cls._quantity.variable)
        return instance

    @property
    def data(self) -> xr.Dataset:
        """Return the underlying xarray dataset."""

        if self.dataset is not None:
            return self.dataset
        assert self.path is not None
        return xr.open_zarr(self.path, consolidated=False, mask_and_scale=False)

    @property
    def is_persisted(self) -> bool:
        return self.path is not None

    @property
    def grid(self) -> RegularGrid:
        return _grid_from_dataset(self.data)

    @property
    def event_ids(self) -> np.ndarray:
        return self.data["event"].values.astype(str)

    @property
    def complete(self) -> bool:
        return bool(np.asarray(self.data["computed"].values).all())

    def require_complete(self) -> None:
        """Raise when a partial store is used as a downstream input."""

        data = self.data
        missing = data["event"].values[~np.asarray(data["computed"].values, dtype=bool)]
        if len(missing):
            preview = ", ".join(map(str, missing[:5]))
            suffix = "..." if len(missing) > 5 else ""
            kind = self._quantity.name.capitalize()
            raise ValueError(f"{kind} footprints are incomplete; missing events: {preview}{suffix}")

    def write_geotiffs(self, directory: str | Path, *, overwrite: bool = False) -> list[Path]:
        """Write one north-up EPSG:4326 GeoTIFF per event from a complete set."""

        self.require_complete()
        data = self.data
        grid = _grid_from_dataset(data)
        quantity = self._quantity
        directory = Path(directory)
        event_ids = data["event"].values.astype(str)
        paths = [directory / f"event_{quote(event_id, safe='')}.tif" for event_id in event_ids]
        if len({path.name.casefold() for path in paths}) != len(paths):
            raise ValueError("Footprint event IDs produce colliding GeoTIFF filenames")
        for path in paths:
            if path.is_dir():
                raise IsADirectoryError(path)
            if not overwrite and (path.exists() or path.is_symlink()):
                raise FileExistsError(f"GeoTIFF already exists: {path}")
        directory.mkdir(parents=True, exist_ok=True)

        for index, (event_id, year, path) in enumerate(zip(event_ids, data["year"].values, paths)):
            _write_grid_geotiff(
                path, data[quantity.variable].isel(event=index).values, grid, units=quantity.units,
                tags={**data.attrs, "event_id": event_id, "year": year, "variable": quantity.variable},
                overwrite=overwrite, nodata=np.nan, compression="deflate",
            )
        return paths


@dataclass(frozen=True, repr=False)
class WindFootprintSet(_FootprintSet):
    """Event maximum wind speeds on (event, lat, lon)."""

    _quantity = _WIND


@dataclass(frozen=True, repr=False)
class PressureFootprintSet(_FootprintSet):
    """Event minimum sea-level pressures in millibars on (event, lat, lon)."""

    _quantity = _PRESSURE

    @property
    def year_bounds(self) -> tuple[int, int] | None:
        """Inclusive exposure of the catalogue before geographic selection."""

        bounds = self.data.attrs.get("year_bounds")
        return None if bounds is None else tuple(bounds)


def initialize_wind_footprints(
    path: str | Path,
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    metadata: dict[str, Any] | None = None,
) -> WindFootprintSet:
    """Create an empty event-footprint Zarr store for external worker writes."""

    attrs = {**trackset.footprint_metadata, **(metadata or {})}
    _initialize_footprints(path, trackset, grid, WIND_VARIABLE, 0.0, attrs)
    return WindFootprintSet.open(path)


def initialize_pressure_footprints(
    path: str | Path,
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    metadata: dict[str, Any] | None = None,
) -> PressureFootprintSet:
    """Create an empty pressure-footprint store with the catalogue exposure."""

    bounds = None if trackset.year_bounds is None else list(trackset.year_bounds)
    attrs = {**trackset.footprint_metadata, **(metadata or {}), "year_bounds": bounds}
    _initialize_footprints(path, trackset, grid, PRESSURE_VARIABLE, np.nan, attrs)
    return PressureFootprintSet.open(path)


def _initialize_footprints(
    path: str | Path,
    trackset: TrackSet,
    grid: RegularGrid,
    variable: str,
    fill_value: float,
    attrs: dict[str, Any],
) -> None:
    event_ids, years = _event_metadata(trackset)
    root = zarr.open_group(Path(path), mode="w-" if variable == PRESSURE_VARIABLE else "w")
    root.attrs.update({**attrs, "grid_resolution_deg": grid.resolution})
    field = root.create_dataset(
        variable,
        shape=(len(event_ids), grid.nlat, grid.nlon),
        chunks=(1, grid.nlat, grid.nlon),
        dtype="float32",
        fill_value=fill_value,
    )
    field.attrs.update({"_ARRAY_DIMENSIONS": ["event", "lat", "lon"], "coordinates": "year"})
    if variable == PRESSURE_VARIABLE:
        field.attrs.update(PRESSURE_ATTRS)
    root.create_dataset(
        "computed",
        data=np.zeros(len(event_ids), dtype=bool),
        chunks=(1,),
    )
    root["computed"].attrs["_ARRAY_DIMENSIONS"] = ["event"]
    _write_coordinate(root, "event", _unicode_array(event_ids), ["event"])
    _write_coordinate(root, "year", years.astype(np.int64), ["event"])
    _write_coordinate(root, "lat", grid.lats, ["lat"])
    _write_coordinate(root, "lon", grid.lons, ["lon"])


def compute_footprints(
    fields: WindFieldSet,
    *,
    output: WindFootprintSet | None = None,
) -> WindFootprintSet:
    """Reduce final surface vectors using ``max_time(hypot(u, v))``.

    Persisted inputs are read one timestep at a time. Existing scalar footprint
    stores remain readable, but cannot be used as timestep input.
    """

    from .fields import WindFieldSet

    if not isinstance(fields, WindFieldSet):
        raise TypeError("fields must be a WindFieldSet of surface timesteps")
    if fields.sampled_cell_ids is not None:
        raise ValueError("Wind footprints require a full-grid timestep store")
    fields.require_complete()
    source = fields.data
    root = None
    if output is not None:
        if not output.is_persisted:
            raise ValueError("output must be an initialized Zarr WindFootprintSet")
        _validate_grid(output.grid, fields.grid)
        for name in ("event", "year"):
            if not np.array_equal(output.data[name].values, source[name].values):
                raise ValueError(f"Output store {name} coordinates must exactly match input")
        if np.asarray(output.data["computed"].values).any():
            raise ValueError("Footprints already exist in the output store")
        root = zarr.open_group(output.path, mode="r+")
        provenance = {key: value for key, value in source.attrs.items() if key != "wind_field_format"}
        _set_provenance(root, provenance)

    maxima = []
    for event_index, event_id in enumerate(fields.event_ids):
        event = fields.get_event(event_id)
        maximum = _maximum_wind(event)
        if root is None:
            maxima.append(maximum)
        else:
            root[WIND_VARIABLE][event_index] = maximum
            root["computed"][event_index] = True
    if output is not None:
        return output
    array = np.stack(maxima) if maxima else np.empty((0, *fields.grid.shape), dtype=np.float32)
    return WindFootprintSet(dataset=_footprint_dataset(
        array, fields.event_ids, source["year"].values, fields.grid,
        attrs={key: value for key, value in source.attrs.items() if key != "wind_field_format"},
    ))


def _maximum_wind(event: xr.Dataset) -> np.ndarray:
    """Reduce a saved event one timestep at a time."""

    maximum = np.zeros((event.sizes["lat"], event.sizes["lon"]), dtype=np.float32)
    for timestep in range(event.sizes["time"]):
        u = event["u_east_ms"].isel(time=timestep).values
        v = event["v_north_ms"].isel(time=timestep).values
        speed = np.hypot(u, v)
        if not np.isfinite(speed).all():
            raise ValueError(f"Non-finite wind vectors for event {event.attrs.get('track_id')!r}")
        np.maximum(maximum, speed, out=maximum)
    return maximum


def _event_metadata(trackset: TrackSet) -> tuple[np.ndarray, np.ndarray]:
    grouped = trackset.tracks.groupby("track_id", sort=False)["year"]
    unique_years = grouped.nunique()
    invalid = unique_years[unique_years != 1]
    if not invalid.empty:
        raise ValueError(f"Each track must have one year; invalid events: {invalid.index[:5].tolist()}")
    years = grouped.first().to_numpy(dtype=np.int64)
    return trackset.track_ids.to_numpy(dtype=str), years


def _check_worker_counts(n_workers: int, batch_size: int) -> None:
    for name, value in (("n_workers", n_workers), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def _prepare_output(
    output: _FootprintSet | WindFieldSet | None,
    grid: RegularGrid,
    event_ids: np.ndarray,
    years: np.ndarray,
    provenance: dict[str, Any],
    resume: bool,
) -> tuple[zarr.Group | None, dict[str, int], set[str]]:
    """Check a destination's grid, requested events, completion and settings."""

    if output is None:
        return None, {}, set()
    data = output.data
    _validate_grid(_grid_from_dataset(data), grid)
    indices = {event_id: index for index, event_id in enumerate(data["event"].values.astype(str))}
    stored_years = data["year"].values
    complete = np.asarray(data["computed"].values, dtype=bool)
    completed = set()
    for event_id, year in zip(event_ids, years):
        if event_id not in indices:
            raise ValueError(f"Output store has no events matching {event_id!r}")
        index = indices[event_id]
        if stored_years[index] != year:
            raise ValueError(f"Output store year does not match event {event_id!r}")
        if complete[index]:
            completed.add(event_id)
    if completed and not resume:
        raise ValueError("Outputs already exist for requested events")
    root = zarr.open_group(output.path, mode="r+")
    _set_provenance(root, provenance)
    return root, indices, completed


def _footprint_dataset(
    fields: np.ndarray,
    event_ids: np.ndarray,
    years: np.ndarray,
    grid: RegularGrid,
    *,
    attrs: dict[str, Any],
    variable: str = WIND_VARIABLE,
    computed: np.ndarray | None = None,
) -> xr.Dataset:
    return xr.Dataset(
        {
            variable: (("event", "lat", "lon"), fields.astype(np.float32, copy=False),
                       PRESSURE_ATTRS if variable == PRESSURE_VARIABLE else {}),
            "computed": (("event",), np.ones(len(event_ids), dtype=bool) if computed is None else computed),
        },
        coords={
            "event": _unicode_array(event_ids),
            "year": ("event", years.astype(np.int64)),
            "lat": grid.lats,
            "lon": grid.lons,
        },
        attrs={
            **attrs,
            "grid_resolution_deg": grid.resolution,
        },
    )


def _validate_footprint_dataset(dataset: xr.Dataset, variable: str) -> None:
    required = {variable, "computed", "event", "year", "lat", "lon"}
    missing = required.difference(dataset.variables)
    if missing:
        raise ValueError(f"Invalid footprint dataset; missing: {sorted(missing)}")
    if dataset[variable].dims != ("event", "lat", "lon"):
        raise ValueError(f"{variable} must have dimensions (event, lat, lon)")
    if dataset["computed"].dims != ("event",):
        raise ValueError("computed must have dimension (event,)")
    if dataset["year"].dims != ("event",):
        raise ValueError("year must have dimension (event,)")
    if "grid_resolution_deg" not in dataset.attrs:
        raise ValueError("Footprint dataset is missing grid_resolution_deg")


def _grid_from_dataset(data: xr.Dataset | xr.DataArray) -> RegularGrid:
    return RegularGrid(
        lats=data["lat"].values,
        lons=data["lon"].values,
        resolution=float(data.attrs["grid_resolution_deg"]),
    )


def _validate_grid(actual: RegularGrid, expected: RegularGrid) -> None:
    if (
        not np.isclose(actual.resolution, expected.resolution)
        or actual.shape != expected.shape
        or not np.allclose(actual.lats, expected.lats)
        or not np.allclose(actual.lons, expected.lons)
    ):
        raise ValueError("Footprint store grid does not match the requested grid")


def _set_provenance(root: zarr.Group, provenance: dict[str, Any]) -> None:
    """Reject incompatible settings before writing any event data."""

    for name, value in provenance.items():
        if name in root.attrs and root.attrs[name] != value:
            raise ValueError(
                f"Output store has {name}={root.attrs[name]!r}, not requested {value!r}"
            )
    root.attrs.update(provenance)


def _write_coordinate(root: zarr.Group, name: str, values: np.ndarray, dimensions: list[str]) -> None:
    root.create_dataset(name, data=values)
    root[name].attrs["_ARRAY_DIMENSIONS"] = dimensions


def _unicode_array(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=str)
    width = max((len(value) for value in values), default=1)
    return values.astype(f"<U{width}")
