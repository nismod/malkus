"""Write north-up GeoTIFFs from regular Malkus grids."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.transform import from_origin

from malkus.hazard.grid.grid import RegularGrid


def _write_grid_geotiff(
    path: Path, values: np.ndarray, grid: RegularGrid, *, units: str, tags: Mapping[str, object],
    overwrite: bool, nodata: float | None = None, compression: str | None = None,
) -> None:
    """Write a single grid slice and publish it only once the file is complete."""

    west, _, _, north = grid.bbox
    transform = from_origin(west, north, grid.resolution, grid.resolution)
    options = {"compress": compression} if compression is not None else {}
    with TemporaryDirectory(prefix=".geotiff-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with rasterio.open(
            staged, "w", driver="GTiff", height=grid.nlat, width=grid.nlon,
            count=1, dtype="float32", crs="EPSG:4326", transform=transform,
            nodata=nodata, **options,
        ) as destination:
            destination.write(np.asarray(values, dtype=np.float32)[::-1], 1)
            destination.set_band_unit(1, units)
            destination.update_tags(**{key: str(value) for key, value in {**tags, "units": units}.items()})
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)
