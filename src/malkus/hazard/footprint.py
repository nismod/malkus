"""Event maximum-speed footprints reduced from surface wind timesteps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import indent
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
import zarr

from malkus.hazard.grid.grid import RegularGrid
from malkus.tracks.trackset import TrackSet

if TYPE_CHECKING:
    from .fields import WindFieldSet

WIND_VARIABLE = "max_wind_speed_ms"


@dataclass(frozen=True)
class WindFootprintSet:
    """Maximum wind footprints, either in memory or stored in Zarr.

    The underlying dataset has dimensions ``(event, lat, lon)``. ``event`` is
    the source ``TrackSet.track_id`` and ``computed(event)`` records whether a
    worker has successfully written the event's complete footprint.
    """

    dataset: xr.Dataset | None = None
    path: Path | None = None

    def __post_init__(self) -> None:
        if (self.dataset is None) == (self.path is None):
            raise ValueError("Provide exactly one of dataset or path")
        if self.dataset is not None:
            _validate_footprint_dataset(self.dataset)

    def __repr__(self) -> str:
        """Return the backing store location and xarray dataset summary."""

        path = None if self.path is None else str(self.path)
        return (
            "WindFootprintSet(\n"
            f"  path={path!r},\n"
            "  data=\n"
            f"{indent(repr(self.data), '    ')}\n"
            ")"
        )

    @classmethod
    def open(cls, path: str | Path) -> "WindFootprintSet":
        """Open an existing Zarr footprint store without loading wind fields."""

        instance = cls(path=Path(path))
        _validate_footprint_dataset(instance.data)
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
        data = self.data
        return RegularGrid(
            lats=data["lat"].values,
            lons=data["lon"].values,
            resolution=float(data.attrs["grid_resolution_deg"]),
        )

    @property
    def event_ids(self) -> np.ndarray:
        return self.data["event"].values.astype(str)

    @property
    def complete(self) -> bool:
        return bool(np.asarray(self.data["computed"].values).all())

    def require_complete(self) -> None:
        """Raise when a partial store is used as a downstream input."""

        data = self.data
        missing = data["event"].values[~np.asarray(data["computed"].values)]
        if len(missing):
            preview = ", ".join(map(str, missing[:5]))
            suffix = "..." if len(missing) > 5 else ""
            raise ValueError(f"Wind footprints are incomplete; missing events: {preview}{suffix}")


def initialize_wind_footprints(
    path: str | Path,
    trackset: TrackSet,
    grid: RegularGrid,
    *,
    metadata: dict[str, Any] | None = None,
) -> WindFootprintSet:
    """Create an empty event-footprint Zarr store for external worker writes."""

    path = Path(path)

    event_ids, years = _event_metadata(trackset)
    attrs = {**trackset.footprint_metadata, **({} if metadata is None else metadata)}
    attrs.update(
        {
            "grid_resolution_deg": grid.resolution,
        }
    )
    root = zarr.open_group(path, mode="w")
    root.attrs.update(attrs)
    root.create_dataset(
        WIND_VARIABLE,
        shape=(len(event_ids), grid.nlat, grid.nlon),
        chunks=(1, grid.nlat, grid.nlon),
        dtype="float32",
        fill_value=0.0,
    )
    root[WIND_VARIABLE].attrs["_ARRAY_DIMENSIONS"] = ["event", "lat", "lon"]
    root[WIND_VARIABLE].attrs["coordinates"] = "year"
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
    return WindFootprintSet.open(path)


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


def _footprint_dataset(
    fields: np.ndarray,
    event_ids: np.ndarray,
    years: np.ndarray,
    grid: RegularGrid,
    *,
    attrs: dict[str, Any],
) -> xr.Dataset:
    return xr.Dataset(
        {
            WIND_VARIABLE: (("event", "lat", "lon"), fields.astype(np.float32)),
            "computed": (("event",), np.ones(len(event_ids), dtype=bool)),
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


def _validate_footprint_dataset(dataset: xr.Dataset) -> None:
    required = {WIND_VARIABLE, "computed", "event", "year", "lat", "lon"}
    missing = required.difference(dataset.variables)
    if missing:
        raise ValueError(f"Invalid footprint dataset; missing: {sorted(missing)}")
    if dataset[WIND_VARIABLE].dims != ("event", "lat", "lon"):
        raise ValueError(f"{WIND_VARIABLE} must have dimensions (event, lat, lon)")
    if dataset["computed"].dims != ("event",):
        raise ValueError("computed must have dimension (event,)")
    if dataset["year"].dims != ("event",):
        raise ValueError("year must have dimension (event,)")
    if "grid_resolution_deg" not in dataset.attrs:
        raise ValueError("Footprint dataset is missing grid_resolution_deg")


def _validate_grid(actual: RegularGrid, expected: RegularGrid) -> None:
    if (
        actual.shape != expected.shape
        or not np.allclose(actual.lats, expected.lats)
        or not np.allclose(actual.lons, expected.lons)
    ):
        raise ValueError("Footprint store grid does not match the requested grid")


def _set_provenance(root: zarr.Group, provenance: dict[str, Any]) -> None:
    """Reject incompatible settings before writing any event data."""

    for name, value in provenance.items():
        if name in root.attrs and root.attrs[name] != value:
            raise ValueError(
                f"Wind store has {name}={root.attrs[name]!r}, not requested {value!r}"
            )
    root.attrs.update(provenance)


def _write_coordinate(root: zarr.Group, name: str, values: np.ndarray, dimensions: list[str]) -> None:
    root.create_dataset(name, data=values)
    root[name].attrs["_ARRAY_DIMENSIONS"] = dimensions


def _unicode_array(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=str)
    width = max((len(value) for value in values), default=1)
    return values.astype(f"<U{width}")
