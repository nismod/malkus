import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds

from malkus import RegularGrid, surface_roughness_factors
from malkus.hazard.grid.grid import PointCloud
from malkus.wind.downscale.roughness import power_law_scale_factors, roughness_at_points, roughness_from_land_cover
from malkus.wind.levels import DEFAULT_GRADIENT_HEIGHT_M


def test_land_cover_mapping_is_averaged_onto_grid(tmp_path):
    raster_path = tmp_path / "land-cover.tif"
    mapping_path = tmp_path / "roughness.csv"
    classes = np.array([[11, 11], [210, 210]], dtype=np.uint8)
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype=classes.dtype,
        crs="EPSG:4326",
        transform=from_bounds(0, 0, 2, 2, 2, 2),
    ) as dataset:
        dataset.write(classes, 1)
    pd.DataFrame(
        {
            "land_cover_category_id": [11, 210],
            "roughness_length_m": [0.1, 0.0003],
        }
    ).to_csv(mapping_path, index=False)

    grid = RegularGrid.from_bbox((0, 0, 2, 2), 1.0)
    roughness = roughness_from_land_cover(raster_path, mapping_path, grid)
    factors = surface_roughness_factors(raster_path, mapping_path, grid)

    assert roughness.shape == grid.shape
    assert roughness[0, 0] == 0.0003
    assert roughness[1, 0] == 0.1
    assert np.isfinite(factors).all()
    np.testing.assert_allclose(factors, power_law_scale_factors(roughness, z2=DEFAULT_GRADIENT_HEIGHT_M))

    finer_grid = RegularGrid.from_bbox((0, 0, 2, 2), 2 / 3)
    cells = (np.array([2, 0, 1]), np.array([1, 0, 2]))
    full_factors = surface_roughness_factors(raster_path, mapping_path, finer_grid)
    cell_factors = surface_roughness_factors(raster_path, mapping_path, finer_grid, cells=cells)
    np.testing.assert_array_equal(cell_factors, full_factors[cells])

    points = PointCloud(np.array([0.75, 0.9]), np.array([0.5, 0.5]))
    centred = roughness_at_points(raster_path, mapping_path, points, width_deg=0.4)
    np.testing.assert_allclose(centred, [0.0003, 0.75 * 0.0003 + 0.25 * 0.1])
