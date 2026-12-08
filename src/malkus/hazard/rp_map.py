"""Empirical return-period maps derived from complete event footprints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import indent
from typing import Literal

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin

from malkus.hazard.footprint import (
    PASCALS_PER_MILLIBAR,
    PRESSURE_ATTRS,
    PressureFootprintSet,
    WindFootprintSet,
    _PRESSURE,
    _WIND,
    _Quantity,
)
from malkus.wind.env_pressure import ENV_PRESSURE


_MAP_DIMS = ("return_period", "lat", "lon")
_MAP_QUANTITIES = {quantity.variable: quantity for quantity in (_WIND, _PRESSURE)}


@dataclass(frozen=True, init=False)
class ReturnPeriodMapSet:
    """Return-period wind or pressure maps held in memory or stored in Zarr."""

    _data: xr.DataArray | None
    path: Path | None

    def __init__(
        self,
        *,
        data: xr.DataArray | None = None,
        path: str | Path | None = None,
    ) -> None:
        resolved_path = None if path is None else Path(path)
        if (data is None) == (resolved_path is None):
            raise ValueError("Provide exactly one of data or path")
        if data is not None:
            _validate_return_period_maps(data)
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "path", resolved_path)

    def __repr__(self) -> str:
        """Return the backing store location and xarray map summary."""

        path = None if self.path is None else str(self.path)
        return (
            "ReturnPeriodMapSet(\n"
            f"  path={path!r},\n"
            "  data=\n"
            f"{indent(repr(self.data), '    ')}\n"
            ")"
        )

    @classmethod
    def open(cls, path: str | Path) -> "ReturnPeriodMapSet":
        """Open an existing return-period Zarr store without loading maps."""

        instance = cls(path=path)
        _validate_return_period_maps(instance.data)
        return instance

    @property
    def data(self) -> xr.DataArray:
        """Return the underlying return-period map array."""

        if self._data is not None:
            return self._data
        assert self.path is not None
        dataset = xr.open_zarr(self.path, consolidated=False, mask_and_scale=False)
        names = _MAP_QUANTITIES.keys() & dataset.data_vars.keys()
        if len(names) != 1:
            raise ValueError("Expected one wind or pressure return-period map variable")
        return dataset[next(iter(names))]

    @property
    def is_persisted(self) -> bool:
        """Whether the maps are backed by a Zarr store."""

        return self.path is not None

    def write_geotiffs(self, directory: str | Path) -> list[Path]:
        """Write north-up EPSG:4326 GeoTIFFs, with pressure in millibars."""

        output_directory = Path(directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        data = self.data
        quantity = _MAP_QUANTITIES[data.name]
        resolution = float(data.attrs["grid_resolution_deg"])
        lats = data["lat"].values
        lons = data["lon"].values
        transform = from_origin(
            float(lons[0] - resolution / 2),
            float(lats[-1] + resolution / 2),
            resolution,
            resolution,
        )

        periods = data["return_period"].values
        paths = [output_directory / f"return_period_{period:g}_year.tif" for period in periods]
        for path in paths:
            _check_geotiff_output(path, quantity)
        for period, path in zip(periods, paths):
            north_up_values = data.sel(return_period=period).values[::-1, :]
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=len(lats),
                width=len(lons),
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=transform,
            ) as destination:
                destination.write(north_up_values.astype(np.float32), 1)
                destination.set_band_unit(1, quantity.units)
                destination.update_tags(
                    **{
                        **{key: str(value) for key, value in data.attrs.items()},
                        "return_period_years": f"{period:g}",
                        "units": quantity.units,
                        "variable": quantity.variable,
                    }
                )
        return paths


def return_period_maps(
    footprints: WindFootprintSet | PressureFootprintSet,
    return_periods: list[float] | np.ndarray,
    *,
    extreme: Literal["min", "max"] | None = None,
    background_basin: str | None = None,
    background_pressure_pa: float | None = None,
    output: str | Path | None = None,
) -> ReturnPeriodMapSet:
    """Calculate empirical annual maximum wind or minimum pressure maps.

    Rank one has return period ``n_years + 1`` and rank ``r`` has return
    period ``(n_years + 1) / r``. Requested periods between empirical ranks
    are linearly interpolated; values outside the range use the nearest rank.
    Pressure uses the full catalogue exposure and includes the fixed regional
    environmental pressure in every year's minimum. Pressure maps use millibars.
    """

    footprints.require_complete()
    quantity = footprints._quantity
    if extreme is not None and extreme != quantity.extreme:
        raise ValueError(f"{quantity.variable} requires extreme={quantity.extreme!r}")
    periods = np.asarray(return_periods, dtype=float)
    if periods.ndim != 1 or not len(periods):
        raise ValueError("return_periods must be a non-empty one-dimensional sequence")
    if not np.isfinite(periods).all() or (periods <= 0).any():
        raise ValueError("return_periods must be finite and positive")
    if len(np.unique(periods)) != len(periods):
        raise ValueError("return_periods must be unique")

    data = footprints.data
    fields = data[quantity.variable].assign_coords(year=data["year"])
    if isinstance(footprints, PressureFootprintSet):
        background = _background_pressure_mbar(background_basin, background_pressure_pa)
        annual, n_years = _annual_minimum_pressure(fields, footprints.year_bounds, background)
        metadata = {
            **PRESSURE_ATTRS,
            "annual_minima_years": n_years,
            "background_pressure_mbar": background,
            "extreme": quantity.extreme,
            "empirical_min_return_period_years": (n_years + 1) / n_years,
            "empirical_max_return_period_years": n_years + 1,
        }
        if background_basin is not None:
            metadata["background_basin"] = background_basin.upper()
    else:
        if background_basin is not None or background_pressure_pa is not None:
            raise ValueError("Background pressure applies to pressure maps")
        annual = _annual_maximum_wind(fields)
        n_years = annual.shape[0]
        metadata = {"annual_maxima_years": n_years}

    result = xr.DataArray(
        _interpolate_return_levels(annual, n_years, periods, quantity.extreme),
        dims=_MAP_DIMS,
        coords={
            "return_period": periods,
            "lat": data["lat"].values,
            "lon": data["lon"].values,
        },
        name=quantity.variable,
        attrs={
            **data.attrs,
            **metadata,
            "plotting_position": "(n_years + 1) / rank",
        },
    )
    if output is None:
        return ReturnPeriodMapSet(data=result)
    _write_zarr_maps(result.to_dataset(), Path(output), quantity)
    return ReturnPeriodMapSet.open(output)


def _background_pressure_mbar(basin: str | None, pressure_pa: float | None) -> float:
    if basin is not None and basin.upper() not in ENV_PRESSURE:
        raise ValueError(f"Unknown background pressure basin: {basin!r}")
    if pressure_pa is None:
        if basin is None:
            raise ValueError("Pressure maps require background_basin or background_pressure_pa")
        return ENV_PRESSURE[basin.upper()]
    if not np.isfinite(pressure_pa) or not 0 < pressure_pa <= np.finfo(np.float32).max:
        raise ValueError("background_pressure_pa must be finite and positive")
    return float(pressure_pa) / PASCALS_PER_MILLIBAR


def _annual_maximum_wind(fields: xr.DataArray) -> np.ndarray:
    """Reduce wind events over the years represented by the input."""

    if not fields.sizes["event"]:
        raise ValueError("Wind return periods require at least one event year")
    return fields.groupby("year").max("event").values


def _annual_minimum_pressure(
    fields: xr.DataArray, year_bounds: tuple[int, int] | None, background: float,
) -> tuple[np.ndarray, int]:
    """Reduce pressure events with background across the full catalogue exposure."""

    if year_bounds is None:
        raise ValueError("Pressure maps require catalogue year_bounds")
    first, last = year_bounds
    if first > last:
        raise ValueError("Catalogue year_bounds must be in ascending order")
    n_years = last - first + 1
    background_shape = (1, fields.sizes["lat"], fields.sizes["lon"])
    if not fields.sizes["event"]:
        return np.full(background_shape, background, dtype=np.float32), n_years
    event_years = fields["year"].values
    if not ((first <= event_years) & (event_years <= last)).all():
        raise ValueError("Catalogue year_bounds must include every pressure event year")
    annual = fields.groupby("year").min("event", skipna=False).values
    if not np.isfinite(annual).all() or (annual <= 0).any():
        raise ValueError("Completed pressure footprints must contain finite positive pressures")
    annual = np.minimum(annual, background)
    if annual.shape[0] < n_years:
        # Empty years share the highest pressure. One row fixes the interpolation
        # at that pressure while the plotting positions still count every year.
        annual = np.concatenate((annual, np.full(background_shape, background, dtype=annual.dtype)))
    return annual, n_years


def _interpolate_return_levels(
    annual: np.ndarray, n_years: int, periods: np.ndarray, extreme: Literal["min", "max"],
) -> np.ndarray:
    ranked = np.sort(annual, axis=0)
    if extreme == "max":
        ranked = ranked[::-1]
    n_ranks = ranked.shape[0]
    # Use increasing return periods and one column per grid cell for np.interp.
    empirical_periods = (n_years + 1) / np.arange(n_ranks, 0, -1)
    values = ranked.reshape(n_ranks, -1)[::-1]
    maps = np.stack(
        [np.interp(periods, empirical_periods, column) for column in values.T], axis=1,
    )
    return maps.reshape(len(periods), *annual.shape[1:]).astype(np.float32)


def pool_return_period_maps(
    maps: list[ReturnPeriodMapSet],
    *,
    weights: list[float] | np.ndarray | xr.DataArray | None = None,
    output: str | Path | None = None,
) -> xr.Dataset:
    """
    Pool compatible return-period maps and calculate weighted mean and IQR.
    
    N.B. `maps` and `weights` are mapped purely by their order.
    """

    if not maps:
        raise ValueError("At least one return-period map is required")
    members = [map_set.data for map_set in maps]
    reference = members[0]
    quantity = _MAP_QUANTITIES[reference.name]
    for index, data in enumerate(members[1:], start=2):
        if data.name != reference.name:
            raise ValueError(f"Map {index} has a different quantity from map 1")
        if data.attrs.get("wind_level") != reference.attrs.get("wind_level"):
            raise ValueError(f"Map {index} has a different wind level from map 1")
        for coordinate in ("return_period", "lat", "lon"):
            if not np.array_equal(data[coordinate].values, reference[coordinate].values):
                raise ValueError(
                    f"Map {index} has different {coordinate} coordinates from map 1"
                )
        if not np.isclose(
            float(data.attrs["grid_resolution_deg"]),
            float(reference.attrs["grid_resolution_deg"]),
        ):
            raise ValueError(f"Map {index} has a different grid resolution from map 1")

    if weights is None:
        weight_values = np.ones(len(maps), dtype=float)
    else:
        weight_values = np.asarray(weights, dtype=float)
    if weight_values.ndim != 1 or len(weight_values) != len(maps):
        raise ValueError("weights must contain one value per return-period map")
    if not np.isfinite(weight_values).all() or (weight_values < 0).any():
        raise ValueError("weights must be finite and non-negative")
    if not weight_values.any():
        raise ValueError("At least one weight must be positive")

    stacked = xr.concat(
        [data.astype(np.float32) for data in members], dim="pool_member"
    )
    pool_weights = xr.DataArray(weight_values, dims="pool_member")
    weighted = stacked.weighted(pool_weights)
    mean = weighted.mean(dim="pool_member", skipna=True)
    quantiles = weighted.quantile([0.25, 0.75], dim="pool_member", skipna=True)
    # broadcast_like to recover any dimension dropped because its length was 1
    iqr = (
        quantiles.sel(quantile=0.75) - quantiles.sel(quantile=0.25)
    ).broadcast_like(reference).transpose(*reference.dims)
    if quantity == _PRESSURE:
        mean.attrs["units"] = iqr.attrs["units"] = quantity.units
    pooled = xr.Dataset(
        data_vars={
            quantity.mean_variable: mean,
            quantity.iqr_variable: iqr,
        },
        coords={
            "return_period": reference["return_period"].values,
            "lat": reference["lat"].values,
            "lon": reference["lon"].values,
        },
        attrs={
            "grid_resolution_deg": reference.attrs["grid_resolution_deg"],
            **({"extreme": quantity.extreme} if quantity == _PRESSURE else {}),
            **({"wind_level": reference.attrs["wind_level"]} if "wind_level" in reference.attrs else {}),
            **(
                {"plotting_position": reference.attrs["plotting_position"]}
                if "plotting_position" in reference.attrs
                else {}
            ),
            "pool_size": len(maps),
            "pool_weight_sum": float(weight_values.sum()),
        },
    )
    if output is not None:
        _write_zarr_maps(pooled, Path(output), quantity)
    return pooled


def _check_geotiff_output(path: Path, quantity: _Quantity) -> None:
    if not path.exists():
        return
    with rasterio.open(path) as previous:
        tags = previous.tags()
        units = tags.get("units") or previous.units[0]
        existing = {
            spec for spec in _MAP_QUANTITIES.values()
            if spec.variable == tags.get("variable") or spec.units == units
        }
    _check_output_quantity(path, quantity, existing)


def _write_zarr_maps(dataset: xr.Dataset, path: Path, quantity: _Quantity) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        with xr.open_zarr(path, consolidated=False, mask_and_scale=False) as previous:
            existing = {
                spec for spec in _MAP_QUANTITIES.values()
                if any(
                    name in previous.data_vars and previous[name].dims == _MAP_DIMS
                    for name in (spec.variable, spec.mean_variable, spec.iqr_variable)
                )
            }
        _check_output_quantity(path, quantity, existing)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_zarr(path, mode="w", consolidated=False)


def _check_output_quantity(path: Path, quantity: _Quantity, existing: set[_Quantity]) -> None:
    if existing != {quantity}:
        names = ", ".join(sorted(spec.name for spec in existing)) or "unknown quantity"
        raise ValueError(f"Cannot replace {names} output at {path} with {quantity.name} maps")


def _validate_return_period_maps(data: xr.DataArray) -> None:
    if data.name not in _MAP_QUANTITIES:
        raise ValueError(f"Unsupported return-period map variable: {data.name!r}")
    quantity = _MAP_QUANTITIES[data.name]
    if (
        data.attrs.get("extreme", quantity.extreme) != quantity.extreme
        or data.attrs.get("units", quantity.units) != quantity.units
    ):
        raise ValueError(f"{data.name} maps require extreme={quantity.extreme!r} and units={quantity.units!r}")
    if data.dims != _MAP_DIMS:
        raise ValueError("Return-period maps must have dimensions (return_period, lat, lon)")
    for coordinate in ("return_period", "lat", "lon"):
        values = data[coordinate].values
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"{coordinate} must be a one-dimensional numeric coordinate")
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"{coordinate} must be non-empty and finite")
    periods = data["return_period"].values
    if (periods <= 0).any() or len(np.unique(periods)) != len(periods):
        raise ValueError("return_period must contain unique positive values")
    resolution = data.attrs.get("grid_resolution_deg")
    if not isinstance(resolution, (int, float)) or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Return-period maps require a positive grid_resolution_deg attribute")
    for coordinate in ("lat", "lon"):
        values = data[coordinate].values
        if len(values) > 1 and (
            not np.all(np.diff(values) > 0)
            or not np.allclose(np.diff(values), resolution)
        ):
            raise ValueError(
                f"{coordinate} must be ascending and regularly spaced at grid_resolution_deg"
            )
