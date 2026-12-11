"""Land-cover roughness preparation and power-law wind downscaling."""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio import windows
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from malkus.hazard.grid.grid import RegularGrid
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M


logger = logging.getLogger(__name__)
ROUGHNESS_MAPPING_COLUMNS = frozenset({"land_cover_category_id", "roughness_length_m"})
SOURCE_TILE_SIDE = 2048
GDAL_CACHE_BYTES = 64 * 1024**2


def power_law_scale_factors(
    z0: np.ndarray, z1: float = 10.0, z2: float = DEFAULT_GRADIENT_HEIGHT_M,
) -> np.ndarray:
    """Scale wind at height ``z2`` to height ``z1`` using Wieringa's power law."""

    z0 = np.asarray(z0, dtype=float)
    if not np.isfinite(z1) or not np.isfinite(z2) or z1 <= 0 or z2 <= 0:
        raise ValueError("Wind heights must be finite and positive")
    if not np.isfinite(z0).all() or (z0 <= 0).any():
        raise ValueError("Surface roughness lengths must be finite and positive")
    exponent = 1 / np.log(np.sqrt(z1 * z2) / z0)
    return np.power(z1 / z2, exponent)


def roughness_from_land_cover(
    land_cover_path: str | Path,
    mapping_path: str | Path,
    grid: RegularGrid,
) -> np.ndarray:
    """Map land cover classes to roughness and average it onto ``grid``.

    Read and average source pixels one destination tile at a time. Returned
    values follow ``grid.shape`` in south-to-north latitude order.
    """

    logger.info("Building surface roughness map from %s on a %d × %d grid at %g° resolution",
                land_cover_path, grid.nlat, grid.nlon, grid.resolution)
    mapping = pd.read_csv(mapping_path, comment="#")
    missing_columns = ROUGHNESS_MAPPING_COLUMNS.difference(mapping.columns)
    if missing_columns:
        raise ValueError(f"Roughness mapping is missing columns: {sorted(missing_columns)}")
    if mapping["land_cover_category_id"].duplicated().any():
        raise ValueError("Roughness mapping has duplicate land-cover class IDs")
    class_to_roughness = dict(
        zip(mapping["land_cover_category_id"].astype(int), mapping["roughness_length_m"])
    )
    if not np.isfinite(np.asarray(list(class_to_roughness.values()), dtype=float)).all() or any(
        value <= 0 for value in class_to_roughness.values()
    ):
        raise ValueError("Roughness mapping values must be finite and positive")

    west, south, east, north = grid.bbox
    destination_transform = from_bounds(west, south, east, north, grid.nlon, grid.nlat)

    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES), rasterio.open(land_cover_path) as source:
        if source.crs is None:
            raise ValueError("Land-cover raster must define a CRS")
        if source.crs.to_epsg() != 4326:
            raise ValueError("Land-cover preparation requires an EPSG:4326 raster")
        if (west >= source.bounds.right or east <= source.bounds.left
                or south >= source.bounds.top or north <= source.bounds.bottom):
            raise ValueError("Target grid does not overlap the land-cover raster")

        destination = np.empty(grid.shape, dtype=np.float32)
        tile_cols = max(1, int(SOURCE_TILE_SIDE * source.res[0] / grid.resolution))
        tile_rows = max(1, int(SOURCE_TILE_SIDE * source.res[1] / grid.resolution))
        destination_window = windows.Window(0, 0, grid.nlon, grid.nlat)
        for tile in windows.subdivide(destination_window, height=tile_rows, width=tile_cols):
            destination[tile.toslices()] = _average_tile(
                source, class_to_roughness, tile, destination_transform,
            )

    # Raster row order is north-to-south; RegularGrid coordinates are ascending.
    return np.flipud(destination)


def _average_tile(source, class_to_roughness, tile, destination_transform) -> np.ndarray:
    requested = windows.from_bounds(*windows.bounds(tile, destination_transform), source.transform)
    # Remove subpixel floating point noise, then use slices to round outward.
    window = windows.Window.from_slices(*requested.round(8).toslices()).crop(source.height, source.width)
    if window.width == 0 or window.height == 0:
        raise ValueError("Land-cover raster leaves uncovered cells in the target grid")
    classes = source.read(1, window=window)
    valid_classes = np.unique(classes)
    if source.nodata is not None:
        if np.isnan(source.nodata):
            valid_classes = valid_classes[~np.isnan(valid_classes)]
        else:
            valid_classes = valid_classes[valid_classes != source.nodata]
    unknown = set(valid_classes.tolist()).difference(class_to_roughness)
    if unknown:
        raise ValueError(f"Land-cover classes lack roughness values: {sorted(unknown)}")
    roughness = np.full(classes.shape, np.nan, dtype=np.float32)
    for class_id in valid_classes:
        roughness[classes == class_id] = class_to_roughness[class_id]
    average = np.full((tile.height, tile.width), np.nan, dtype=np.float32)
    reproject(
        source=roughness,
        destination=average,
        src_transform=source.window_transform(window),
        src_crs=source.crs,
        src_nodata=np.nan,
        dst_transform=windows.transform(tile, destination_transform),
        dst_crs=source.crs,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    if not np.isfinite(average).all():
        raise ValueError("Land-cover raster leaves uncovered cells in the target grid")
    return average


def surface_roughness_factors(
    land_cover_path: str | Path,
    mapping_path: str | Path,
    grid: RegularGrid,
    *,
    surface_height_m: float = 10.0,
    gradient_height_m: float = DEFAULT_GRADIENT_HEIGHT_M,
) -> np.ndarray:
    """Return grid-aligned factors for downscaling gradient winds to the surface."""

    roughness = roughness_from_land_cover(land_cover_path, mapping_path, grid)
    return power_law_scale_factors(roughness, surface_height_m, gradient_height_m)


class SurfaceRoughness:
    """Map land cover to gradient-to-surface factors for the total wind.

    Rotation and the gradient-equivalent Lin--Chavas background share the
    same surface factor.
    """

    def __init__(
        self,
        land_cover_path: str | Path,
        mapping_path: str | Path,
        *,
        surface_height_m: float = 10.0,
        gradient_height_m: float = DEFAULT_GRADIENT_HEIGHT_M,
    ) -> None:
        self.land_cover_path = str(land_cover_path)
        self.mapping_path = str(mapping_path)
        self.surface_height_m = surface_height_m
        self.gradient_height_m = gradient_height_m

    def __call__(self, grid: RegularGrid) -> np.ndarray:
        return surface_roughness_factors(
            self.land_cover_path,
            self.mapping_path,
            grid,
            surface_height_m=self.surface_height_m,
            gradient_height_m=self.gradient_height_m,
        )
