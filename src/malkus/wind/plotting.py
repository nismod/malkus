"""Shared helpers for surface wind plots."""

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
import pandas as pd


WIND_MAP_FIGSIZE = (12, 9)
COASTLINE_URL = "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_coastline.zip"


def load_coastlines(path: str | Path | None, bbox: tuple) -> tuple[np.ndarray, ...]:
    """Read and clip WGS84 coastline linework to the map bounds."""

    if path is None:
        data_dir = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        cached = data_dir / "cartopy/shapefiles/natural_earth/physical/ne_10m_coastline.shp"
        path = cached if cached.is_file() else COASTLINE_URL
    coast = gpd.read_file(path, bbox=bbox, columns=[])
    if coast.crs is None or coast.crs.to_epsg() != 4326:
        raise ValueError("Coastline data must use EPSG:4326")
    clipped = coast.clip(bbox).explode(index_parts=False)
    return tuple(np.asarray(line.coords) for line in clipped.geometry if line.geom_type == "LineString")


def add_map_colorbar(ax, image, label: str) -> None:
    """Align the colourbar to the displayed map edges."""

    colorbar_axis = ax.inset_axes([1.04, 0, 0.035, 1])
    ax.figure.colorbar(image, cax=colorbar_axis, label=label)


def wind_speed_style():
    """Return the colour map and normalisation for 3 m/s wind speed bands."""

    levels = np.arange(18.0, 75.0, 3.0)
    cmap = plt.get_cmap("magma_r", len(levels) - 1).copy()
    cmap.set_under("white")
    return cmap, BoundaryNorm(levels, cmap.N, clip=False)


def storm_names_by_id(tracks: pd.DataFrame) -> dict[str, str]:
    """Return the first usable name for each track ID."""

    if "name" not in tracks:
        return {}
    names = tracks["name"].astype("string").str.strip()
    placeholders = {"", "NOT_NAMED", "NOT NAMED", "UNNAMED", "NONAME", "UNKNOWN", "NAN"}
    names = names.mask(names.str.upper().isin(placeholders))
    return names.groupby(tracks["track_id"].astype(str)).first().dropna().to_dict()
