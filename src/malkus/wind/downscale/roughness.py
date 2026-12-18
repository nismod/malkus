"""Land-cover roughness preparation and power-law wind downscaling."""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio import windows
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import reproject

from malkus.hazard.grid.grid import PointCloud, RegularGrid
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M


logger = logging.getLogger(__name__)
ROUGHNESS_MAPPING_COLUMNS = frozenset({"land_cover_category_id", "roughness_length_m"})
SOURCE_TILE_SIDE = 2048
GDAL_CACHE_BYTES = 64 * 1024**2
DEFAULT_POINT_ROUGHNESS_WIDTH_DEG = 10 / 3600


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
    *,
    cells: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Map land cover classes to roughness and average it onto ``grid``.

    Read and average source pixels one destination tile at a time. Returned
    values follow ``grid.shape`` in south-to-north latitude order. If given,
    ``cells`` supplies paired latitude and longitude indices in the requested order.
    """

    if cells is None:
        logger.info("Roughness map from %s on a %d × %d grid at %g°",
                    land_cover_path, grid.nlat, grid.nlon, grid.resolution)
    else:
        lat_indices, lon_indices = map(np.asarray, cells)
        if (lat_indices.ndim != 1 or lat_indices.shape != lon_indices.shape
                or lat_indices.dtype.kind not in "iu" or lon_indices.dtype.kind not in "iu"
                or (lat_indices < 0).any() or (lat_indices >= grid.nlat).any()
                or (lon_indices < 0).any() or (lon_indices >= grid.nlon).any()):
            raise ValueError("Requested cells must be paired integer indices inside the grid")
        logger.info("Roughness from %s for %d cells at %g°",
                    land_cover_path, len(lat_indices), grid.resolution)
    class_to_roughness = _read_roughness_mapping(mapping_path)

    west, south, east, north = grid.bbox
    destination_transform = from_bounds(west, south, east, north, grid.nlon, grid.nlat)

    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES), rasterio.open(land_cover_path) as source:
        _validate_land_cover_crs(source)
        if (west >= source.bounds.right or east <= source.bounds.left
                or south >= source.bounds.top or north <= source.bounds.bottom):
            raise ValueError("Target grid does not overlap the land-cover raster")

        if cells is not None:
            # Raster rows start at the north edge while grid indices start at the south.
            rows = grid.nlat - 1 - lat_indices
            return np.asarray([
                _average_tile(source, class_to_roughness, windows.Window(int(col), int(row), 1, 1),
                              destination_transform)[0, 0]
                for row, col in zip(rows, lon_indices, strict=True)
            ], dtype=np.float32)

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


def roughness_at_points(
    land_cover_path: str | Path, mapping_path: str | Path, points: PointCloud, *, width_deg: float,
) -> np.ndarray:
    """Average mapped roughness over a square centred on each point."""

    if not np.isfinite(width_deg) or width_deg <= 0:
        raise ValueError("Roughness window width must be finite and positive")
    logger.info("Roughness from %s for %d points using %g° centred windows",
                Path(land_cover_path).name, len(points.lats), width_deg)
    class_to_roughness = _read_roughness_mapping(mapping_path)
    cell = windows.Window(0, 0, 1, 1)
    half = width_deg / 2
    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES), rasterio.open(land_cover_path) as source:
        _validate_land_cover_crs(source)
        return np.asarray([
            _average_tile(source, class_to_roughness, cell,
                          from_origin(lon - half, lat + half, width_deg, width_deg))[0, 0]
            for lat, lon in zip(points.lats, points.lons, strict=True)
        ], dtype=np.float32)


def _read_roughness_mapping(mapping_path: str | Path) -> dict[int, float]:
    mapping = pd.read_csv(mapping_path, comment="#")
    missing_columns = ROUGHNESS_MAPPING_COLUMNS.difference(mapping.columns)
    if missing_columns:
        raise ValueError(f"Roughness mapping is missing columns: {sorted(missing_columns)}")
    if mapping["land_cover_category_id"].duplicated().any():
        raise ValueError("Roughness mapping has duplicate land-cover class IDs")
    class_to_roughness = dict(zip(mapping["land_cover_category_id"].astype(int), mapping["roughness_length_m"]))
    values = np.asarray(list(class_to_roughness.values()), dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Roughness mapping values must be finite and positive")
    return class_to_roughness


def _validate_land_cover_crs(source) -> None:
    if source.crs is None:
        raise ValueError("Land-cover raster must define a CRS")
    if source.crs.to_epsg() != 4326:
        raise ValueError("Land-cover preparation requires an EPSG:4326 raster")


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
    cells: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Return grid-aligned factors for downscaling gradient winds to the surface."""

    roughness = roughness_from_land_cover(land_cover_path, mapping_path, grid, cells=cells)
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

    def __call__(self, grid: RegularGrid, *, cells: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        return surface_roughness_factors(
            self.land_cover_path,
            self.mapping_path,
            grid,
            surface_height_m=self.surface_height_m,
            gradient_height_m=self.gradient_height_m,
            cells=cells,
        )
