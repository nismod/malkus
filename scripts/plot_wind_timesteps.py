"""Animate winds from a timestep Zarr store with speed colours and arrows.

Examples:
    pixi run python scripts/plot_wind_timesteps.py winds.zarr storm.gif \
        --event-id 2002017S07078 --max-cpus 8
    pixi run python scripts/plot_wind_timesteps.py winds.zarr gifs/ --max-cpus 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patheffects import withStroke
import numpy as np
from PIL import Image, ImageChops
from pyarrow.dataset import dataset
from tqdm import tqdm

from malkus import WindFieldSet
from malkus.wind.plotting import (
    WIND_MAP_FIGSIZE, add_map_colorbar, load_coastlines, storm_names_by_id, wind_speed_style,
)


QUIVER_SCALE = 1500
CROP_PADDING_PX = 12
_FIELDS = None
_EVENT = None
_EVENT_ID = None
_COASTLINES = ()


def _initialise_worker(input_path: Path, coastlines: tuple[np.ndarray, ...]) -> None:
    global _FIELDS, _COASTLINES
    _FIELDS = WindFieldSet.open(input_path)
    _COASTLINES = coastlines


def _load_storm_names(path: Path | None, fields: WindFieldSet) -> dict[str, str]:
    if path is None:
        with fields.data as data:
            attrs = data.attrs
            if not {"model_family", "epoch", "scenario", "gcm"} <= attrs.keys():
                return {}
            catalogue_dir = "source-{model_family}_epoch-{epoch}_scenario-{scenario}_gcm-{gcm}".format_map(attrs)
        path = Path(__file__).resolve().parents[1] / "data/in/tracks/global" / catalogue_dir / "tracks.geoparquet"
        if not path.is_file():
            return {}
    catalogue = dataset(path, format="parquet")
    if not {"track_id", "name"} <= set(catalogue.schema.names):
        return {}
    return storm_names_by_id(catalogue.to_table(columns=["track_id", "name"]).to_pandas())


def _render_frame(index: int, *, event_id: str, title: str, quiver_step: int, directory: Path) -> Path:
    global _EVENT, _EVENT_ID
    if event_id != _EVENT_ID:
        if _EVENT is not None:
            _EVENT.close()
        _EVENT = _FIELDS.get_event(event_id)
        _EVENT_ID = event_id

    frame = _EVENT.isel(time=index)
    u = frame.u_east_ms.values
    v = frame.v_north_ms.values
    speed = np.hypot(u, v)
    grid = _FIELDS.grid
    west, south, east, north = grid.bbox
    cmap, norm = wind_speed_style()

    fig, ax = plt.subplots(figsize=WIND_MAP_FIGSIZE, layout="constrained")
    image = ax.imshow(speed, origin="lower", extent=(west, east, south, north), cmap=cmap, norm=norm)
    if _COASTLINES:
        ax.add_collection(LineCollection(
            _COASTLINES, colors="black", linewidths=0.9, zorder=2,
        ))
    sample = slice(None, None, quiver_step)
    quiver_speed = speed[sample, sample]
    invalid = ~np.isfinite(quiver_speed) | (quiver_speed == 0)
    arrows = ax.quiver(
        grid.lons[sample], grid.lats[sample],
        np.ma.array(u[sample, sample], mask=invalid), np.ma.array(v[sample, sample], mask=invalid),
        angles="uv", scale_units="width", scale=QUIVER_SCALE, pivot="tail",
        width=0.003, minlength=0, color="black", zorder=3,
    )
    ax.quiverkey(arrows, 0.08, 1.02, 30, "30 m/s", labelpos="E")
    ax.set(xlim=(west, east), ylim=(south, north), xlabel="Longitude [deg]", ylabel="Latitude [deg]",
           aspect="equal")
    timestamp = np.datetime_as_string(frame.time.values, unit="m").replace("T", " ")
    ax.set_title(f"{title} · {timestamp} UTC", pad=24)
    add_map_colorbar(ax, image, label=r"Wind speed [m s$^{-1}$]")
    path = directory / f"frame-{index:06d}.png"
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return path


def _write_gif(paths: list[Path], output: Path, fps: float) -> None:
    cmap, _ = wind_speed_style()
    wind_colours = cmap(np.arange(cmap.N), bytes=True)[:, :3]
    greys = np.linspace(0, 255, 256 - cmap.N, dtype=np.uint8)
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.vstack([wind_colours, np.repeat(greys[:, None], 3, axis=1)]).ravel().tolist())

    images = []
    content_bounds = []
    try:
        for path in paths:
            with Image.open(path) as frame, frame.convert("RGB") as rgb:
                bounds = ImageChops.invert(rgb).getbbox()
                if bounds is not None:
                    content_bounds.append(bounds)
                images.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))

        # Use one crop across the GIF so frame dimensions and alignment stay fixed.
        if content_bounds:
            left, top, right, bottom = zip(*content_bounds)
            width, height = images[0].size
            crop = (
                max(0, min(left) - CROP_PADDING_PX), max(0, min(top) - CROP_PADDING_PX),
                min(width, max(right) + CROP_PADDING_PX), min(height, max(bottom) + CROP_PADDING_PX),
            )
            for index, image in enumerate(images):
                images[index] = image.crop(crop)
                image.close()

        images[0].save(output, save_all=True, append_images=images[1:], duration=10 * round(100 / fps),
                       loop=0, optimize=False)
    finally:
        for image in images:
            image.close()
        palette.close()


def _animate_event(executor, fields, event_id, output, *, storm_name, quiver_step, frame_step, fps) -> None:
    with fields.get_event(event_id) as event:
        indices = range(0, event.sizes["time"], frame_step)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wind-frames-", dir=output.parent) as temp:
        directory = Path(temp)
        title = f"{storm_name} ({event_id})" if storm_name else event_id
        render = partial(_render_frame, event_id=event_id, title=title, quiver_step=quiver_step, directory=directory)
        paths = list(tqdm(executor.map(render, indices), total=len(indices), desc=event_id))
        staged_gif = directory / "animation.gif"
        _write_gif(paths, staged_gif, fps)
        staged_gif.replace(output)
    print(f"Saved {len(paths)} frames to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input wind timestep Zarr store")
    parser.add_argument("output", type=Path, help="GIF file with --event-id, otherwise a directory for all GIFs")
    parser.add_argument("--event-id", help="Track ID in the timestep store (default: all events)")
    parser.add_argument("--raw-tracks", type=Path, help="Track Parquet for storm names (default: matching global catalogue)")
    parser.add_argument("--coastlines", type=Path, help="EPSG:4326 coastline vector file (default: Natural Earth 1:10m)")
    parser.add_argument("--max-cpus", type=int, default=4, help="Maximum frame workers (default: 4)")
    parser.add_argument("--fps", type=float, default=8, help="GIF playback frames per second (default: 8)")
    parser.add_argument("--frame-step", type=int, default=1, help="Plot every Nth timestep (default: 1)")
    parser.add_argument("--quiver-step", type=int, help="Plot an arrow every N grid cells (default: automatic)")
    args = parser.parse_args()
    if args.event_id is not None and args.output.suffix.lower() != ".gif":
        parser.error("output must end in .gif when --event-id is given")
    if args.max_cpus < 1 or args.frame_step < 1 or (args.quiver_step is not None and args.quiver_step < 1):
        parser.error("max-cpus, frame-step and quiver-step must be positive")
    if not 0.01 <= args.fps <= 100:
        parser.error("fps must be between 0.01 and 100")

    fields = WindFieldSet.open(args.input)
    if args.event_id is None:
        if args.output.exists() and not args.output.is_dir():
            parser.error("output must be a directory when --event-id is omitted")
        try:
            fields.require_complete()
        except ValueError as error:
            parser.error(str(error))
        jobs = [(event_id, args.output / f"{quote(event_id, safe='')}.gif") for event_id in fields.event_ids]
        if not jobs:
            parser.error("the timestep store contains no events")
    else:
        jobs = [(args.event_id, args.output)]
    quiver_step = args.quiver_step or max(1, (max(fields.grid.shape) + 19) // 20)
    coastlines = load_coastlines(args.coastlines, fields.grid.bbox)
    storm_names = _load_storm_names(args.raw_tracks, fields)

    with ProcessPoolExecutor(
        max_workers=args.max_cpus, mp_context=mp.get_context("spawn"),
        initializer=_initialise_worker, initargs=(args.input, coastlines),
    ) as executor:
        for event_id, output in jobs:
            try:
                _animate_event(executor, fields, event_id, output, storm_name=storm_names.get(event_id), quiver_step=quiver_step,
                               frame_step=args.frame_step, fps=args.fps)
            except (KeyError, ValueError) as error:
                parser.error(str(error))


if __name__ == "__main__":
    main()
