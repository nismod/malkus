# malkus

`malkus` is a Python library for turning tropical-cyclone track catalogues into
wind-hazard footprints and return-period maps. It provides tools for validating
track data, interpolating storm motion, evaluating wind fields, applying
surface-roughness downscaling, and exporting hazard maps.

See the [modelling method](docs/method.md) for the equations and assumptions,
and the [implementation guide](docs/implementation.md) for the main objects,
functions and execution paths.

![rp-map-convergence](./docs/static/lesser-antilles.gif)

## Installation

To install, please clone this repository, install [pixi](https://pixi.prefix.dev/) and run:

```bash
pixi install
```

## Example

Tracks are read from Parquet or GeoParquet into a validated `TrackSet`. One can
then compute wind fields and return-period hazard maps.

Track inputs should contain the canonical fields required by `TrackSet`,
including track ID, UTC timestamp, latitude, longitude, maximum wind speed,
radius to maximum winds, and minimum pressure.

The following illustrates the core workflow:

```python
from malkus import (
    RegularGrid,
    SurfaceRoughness,
    TrackSet,
    TrackSource,
    WindLevel,
    compute_winds,
    initialize_wind_fields,
    initialize_wind_footprints,
    return_period_maps,
)

bounds = (56.2, -21.8, 59.1, -18.9)  # west, south, east, north
grid = RegularGrid.from_bbox(bounds, resolution=0.1)
trackset = TrackSet.read_parquet(
    "tracks.geoparquet",
    source=TrackSource.EMANUEL,
    wind_level=WindLevel.SURFACE,  # default; independent of earth/eye reference
)
surface_roughness = SurfaceRoughness(
    land_cover_path="land-cover.tif",
    mapping_path="roughness.csv",
    gradient_height_m=18.0,  # production default; review calibration before changing
)
wind_timesteps = initialize_wind_fields("wind-timesteps.zarr", trackset, grid)
wind_footprints = compute_winds(
    trackset,
    grid,
    interpolation_frequency="30min",
    surf_to_grad=0.9,
    downscaling=surface_roughness,
    output=initialize_wind_footprints("footprints.zarr", trackset, grid),
    timestep_output=wind_timesteps,  # optional: save vectors while computing maxima
)
```

`compute_winds` returns a `WindFootprintSet` with the maximum instantaneous
speed at each cell, `max_time(hypot(u_east_ms, v_north_ms))`. Omit `output` to
return footprints in memory. Omit `timestep_output` to compute footprints
without saving vectors.

`WindFieldSet` is disk-backed only. `wind_timesteps.data` describes its event
catalogue; `wind_timesteps.get_event(event_id)` returns an xarray Dataset with
`u_east_ms` and `v_north_ms` on `(time, lat, lon)`. Each event has its own UTC
time axis.

Holland (1980) takes gradient-level vmax and produces gradient winds. The ratio
`surf_to_grad = Vsurface / Vgradient` defaults to 0.9, so surface vmax is divided
by 0.9 before evaluating Holland. Earth-relative inputs first have surface
advection subtracted to obtain rotational vmax; eye-relative inputs skip this
subtraction. Rotational winds are then downscaled using roughness factors,
before the surface Lin–Chavas background vector is added. Without a downscaling
method, gradient winds are multiplied by the uniform `surf_to_grad` ratio.
Surface-native profiles bypass gradient conversion and downscaling.

Custom profiles must declare their native level with
`WindProfile(evaluator, WindLevel.SURFACE)` or `WindLevel.GRADIENT`. Direct
`holland_1980(...)` calls still take and return gradient quantities.

The wind calculation streams one timestep at a time, updating a running
maximum and optionally writing vectors in the same pass. Saved timesteps can
also be reduced later with `compute_footprints(WindFieldSet.open(path))`.

Wind-evaluation failures are logged with the event ID, timestamp and error, and
both vector components are set to zero for the affected timestep. Subsequent
timesteps and events continue, and these zero-filled slices can be reduced to
footprints normally.

Timestep stores use one Zarr group per event; incomplete events cannot be reduced
to footprints. Existing stores can be reopened with `WindFieldSet.open(path)`.
Initialize timestep stores at new paths; completed events cannot be overwritten.
To resume an interrupted calculation, reopen its timestep store and pass it as
`timestep_output` with `resume=True`; calculation settings must match. Existing
footprints can similarly be reopened with `WindFootprintSet.open(path)` and
passed as `output`. The catalogue script resumes matching stores automatically.

And lastly, find the annual maxima and produce wind speed exceedance maps for
given return periods. These can be written to disk as Zarr and/or sets of
GeoTIFFs.

```python
rp_maps = return_period_maps(
    wind_footprints,
    return_periods=[5, 10, 20, 50, 100],
    output="rp-maps.zarr",
)
rp_maps.write_geotiffs("rp-maps")
```

For a complete example, see [`scripts/trackset_to_rp_maps.py`](scripts/trackset_to_rp_maps.py).
It requires `--wind-fields` for footprints. Add `--wind-timesteps` with a separate
path to also save vectors. The shell runners also accept `--input-wind-level`, `--surf-to-grad`,
and `--gradient-height-m`; the bulk runner exposes these as `INPUT_WIND_LEVEL`,
`SURF_TO_GRAD`, and `GRADIENT_HEIGHT_M` environment variables.

## Historical IBTrACS tracks

IBTrACS is supported as `TrackSource.IBTRACS` (`"ibtracs"`). Its winds are
interpreted as earth-relative, and `TrackSet` assigns `is_synthetic=False`.

```python
from malkus import TrackSet, TrackSource

historical_tracks = TrackSet.read_parquet(
    "data/in/tracks/global/"
    "source-ibtracs_epoch-2020_scenario-none_gcm-none/tracks.geoparquet",
    source=TrackSource.IBTRACS,
)
```

To compute historical winds, footprints, return-period maps and plots with
hourly temporal interpolation, run from the repository root:

```bash
scripts/run_historic.sh \
  --name lesser-antilles \
  --bbox -65 10 -58 20 \
  --max-cpus 4
```

The runner defaults to the global IBTrACS catalogue, a 0.05-degree grid and
return periods of 5, 10 and 20 years. Use `--tracks` for a filtered catalogue
or `--interp-temp-freq` to change the temporal sampling. Outputs go under
`data/out/historic/`, with the interpolation frequency included in filenames.
Run `scripts/run_historic.sh --help` for the other options.

## Calibrating gradient height

Run the airport-observation calibration with:

```bash
pixi run python scripts/calibrate.py
```

This uses hourly model winds from regional IBTrACS tracks and cached NOAA ISD
observations. Shared defaults in `src/malkus/calibration/settings.py` select
passages within 200 km, a ±12-hour window and at least three valid paired observations.
Use `--max-distance-km`, `--window-hours`, `--minimum-observations` and
`--observation-floor-ms` to override the selection thresholds for a run.
Every paired hour counts equally. Both mean log bias and matched event peaks
are fitted; `--response peak` selects the peak estimate as primary.
Calibration defaults to `surf_to_grad=0.85`.
Results go to `data/out/calibration/lesser-antilles/`; fitted heights do not
automatically change production defaults.
See [calibration.md](docs/calibration.md) for settings and outputs.

Generate the diagnostic plots and selection-sensitivity checks:

```bash
pixi run python scripts/plot_calibration.py \
  data/out/calibration/lesser-antilles --run-sensitivity
```

The PNG/PDF figures and `plots.html` gallery are saved alongside the results.
Standard figures are 9 × 6 inches; plot 8 is a larger station-event residual
matrix with small square cells. Individual station-event plots use common limits
of ±30 hours and 0–30 m/s, and are saved under
`event_station_panels/`, with its own HTML index.

## Development

Run the test suite with:

```bash
pixi run python -m pytest -q tests
```

The project supports Python 3.12 and newer.
