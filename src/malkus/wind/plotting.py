"""Shared helpers for surface wind plots."""

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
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


def plot_station_event_matrix(matrix, countries, station_labels, event_labels, *, title, colorbar_label):
    """Plot a signed station-by-event matrix with ordered country groups."""

    values = matrix.to_numpy()
    limit = max(float(np.nanmax(np.abs(values))), 0.1)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = LinearSegmentedColormap.from_list("purple_white_red", ["#762a83", "#f7f7f7", "#b2182b"])
    cmap.set_bad("#e6e6e6")
    cell_inches = 0.22
    width, height = matrix.shape[1] * cell_inches, matrix.shape[0] * cell_inches
    label_width = max(TextPath((0, 0), label, size=6).get_extents().width for label in station_labels) / 72
    country_font = FontProperties(size=6.5, weight="bold")
    country_width = max(TextPath((0, 0), label, prop=country_font).get_extents().width
                        for label in countries.unique()) / 72
    left = label_width + country_width + 0.65
    fig_width, fig_height = left + width + 1.0, height + 2.1
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_axes([left / fig_width, 0.5 / fig_height, width / fig_width, height / fig_height])
    mesh = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
    ax.set_xticks(np.arange(len(event_labels)), event_labels, rotation=90, fontsize=6, va="bottom")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(station_labels)), station_labels, fontsize=6)
    ax.tick_params(length=0, pad=4)
    ax.grid(False)
    ax.set_xticks(np.arange(matrix.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(matrix.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, top=False, left=False)
    group_x = -(label_width + 0.18) / width
    offset = 0
    for country, group in countries.groupby(countries, sort=False):
        stop = offset + len(group)
        ax.plot([group_x + 0.04 / width, group_x, group_x, group_x + 0.04 / width],
                [offset - 0.5, offset - 0.5, stop - 0.5, stop - 0.5],
                transform=ax.get_yaxis_transform(), color="#777777", lw=0.6, clip_on=False)
        ax.text(group_x - 0.08 / width, (offset + stop - 1) / 2, country,
                transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontproperties=country_font, clip_on=False)
        if offset:
            ax.axhline(offset - 0.5, color="#888888", lw=0.65)
        offset = stop
    ax.text(group_x - 0.08 / width, -0.8, "Country / territory",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5)
    for row, col in np.argwhere(np.isfinite(values)):
        value = values[row, col]
        rounded = round(float(value), 1)
        label = f"{rounded if rounded else 0.0:.1f}"
        ax.text(col, row, label, ha="center", va="center", fontsize=5.5,
                color="white" if abs(value) > 0.65 * limit else "#222222")
    colour_ax = fig.add_axes([(left + width + 0.18) / fig_width, 0.5 / fig_height,
                             0.12 / fig_width, height / fig_height])
    colourbar = fig.colorbar(mesh, cax=colour_ax)
    colourbar.set_label(colorbar_label, fontsize=8)
    colourbar.ax.tick_params(labelsize=7)
    fig.suptitle(title,
                 x=(left + width / 2) / fig_width, y=1 - 0.08 / fig_height, fontsize=10)
    fig.text(left / fig_width, 0.14 / fig_height,
             "Purple: underprediction · Red: overprediction · Blank: no retained pair · Values rounded to 1 decimal place",
             fontsize=7)
    return fig
