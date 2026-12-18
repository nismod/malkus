# Usage

Run the shell commands from the repository root after `pixi install`. If you
want to follow the Python examples in order, run them in the same session using
`pixi run python`. Choose fresh output-store paths for a new run. [Installation](../README.md#installation)

## Download and prepare IBTrACS

Fetch the current NOAA IBTrACS v04r01 global CSV and convert it to Malkus
GeoParquet. [NOAA IBTrACS data access](https://www.ncei.noaa.gov/products/international-best-track-archive?name=ib-v4-access)

```bash
pixi run python scripts/prepare_ibtracs.py
```

The default destination is
`data/in/tracks/global/source-ibtracs_epoch-<UTC year>_scenario-none_gcm-none/tracks.geoparquet`.
The script prints the path when it finishes. Use `--output PATH` to choose a
different destination or `--csv PATH` to process a saved NOAA CSV. A successful
rerun replaces the destination with the new catalogue. Pass that path to
`TrackSet.read_parquet(..., source=TrackSource.IBTRACS)` or to the historical
runner with `--tracks`.

The converter keeps usable primary and provisional observations and uses
IBTrACS `SEASON` as the event year. It averages agency winds after applying
the reference parser's approximate one-minute wind adjustments. Radii are
converted to kilometres and central pressures to hPa. Coverage depends on
where all three inputs are available within the model's supported ranges.

## Load historical IBTrACS tracks and define a grid

`TrackSet.read_parquet` reads Parquet or GeoParquet catalogues. The canonical
track data include event IDs, UTC timestamps, years, basins, locations, maximum
wind speeds, radii to maximum winds, and central pressures. Set `source` to
match the input catalogue. `TrackSource.IBTRACS` uses earth-relative winds and
sets `is_synthetic=False`. The grid bounds are west, south, east, and north in
degrees. [Track catalogue details](implementation.md#trackset)

```python
from pathlib import Path

from malkus import RegularGrid, TrackSet, TrackSource

bounds = (-65, 10, -58, 20)
grid = RegularGrid.from_bbox(bounds, resolution=0.05)
tracks = TrackSet.read_parquet(
    "data/in/tracks/global/"
    "source-ibtracs_epoch-2020_scenario-none_gcm-none/tracks.geoparquet",
    source=TrackSource.IBTRACS,
    bbox=bounds,
    search_radius_deg=3.0,
)
output_dir = Path("data/out/lesser-antilles")
```

## Create time-varying wind fields

Pass an initialized `WindFieldSet` as `timestep_output` to save surface wind
vectors. This example uses hourly track interpolation and GlobCover land-cover
data for surface roughness.

```python
from malkus import SurfaceRoughness, WindFieldSet, compute_winds, initialize_wind_fields

roughness = SurfaceRoughness(
    land_cover_path="data/in/land_cover/glob_cover_2009/GLOBCOVER_L4_200901_200912_V2.3.tif",
    mapping_path="data/in/land_cover/glob_cover_2009/land_cover_to_surface_roughness.csv",
)
wind_timesteps = initialize_wind_fields(output_dir / "wind_timeseries/example.zarr", tracks, grid)
wind_footprints = compute_winds(
    tracks,
    grid,
    interpolation_frequency="1h",
    downscaling=roughness,
    timestep_output=wind_timesteps,
)
```

The store contains eastward `u_east_ms` and northward `v_north_ms` surface winds
in m/s on `(time, lat, lon)`, with a separate UTC time axis for each event.
Open the store and select a track ID to inspect one event.

```python
wind_timesteps = WindFieldSet.open(output_dir / "wind_timeseries/example.zarr")
event = wind_timesteps.get_event(wind_timesteps.event_ids[0])
```

To resume an existing store, pass it back as `timestep_output` with `resume=True`
and the same settings. Use `interpolation_spacing_factor` to sample adaptively
by a multiple of the local radius to maximum winds. For the gradient-level
profile, `surf_to_grad` converts both the rotational maximum and the reference
background wind to gradient level. `SurfaceRoughness` then scales the combined
vector to the surface. [Wind model and downscaling](method.md)

## Create wind footprints

A wind footprint contains the maximum instantaneous surface speed at each grid
cell for one cyclone. `compute_winds` calculates the maximum of
`hypot(u_east_ms, v_north_ms)` over time and returns a `WindFootprintSet`. Pass an
initialized `WindFootprintSet` as `output` to save footprints during the wind
calculation. For a footprint-only run, supply `output` as the sole destination.

To derive and save footprints from a complete timestep store, use
`compute_footprints`.

```python
from malkus import compute_footprints, initialize_wind_footprints

footprint_store = initialize_wind_footprints(output_dir / "wind_footprints/example.zarr", tracks, grid)
wind_footprints = compute_footprints(wind_timesteps, output=footprint_store)
```

Reopen saved footprints with `WindFootprintSet.open(path)`. In the map CLI,
use `--name NAME --save-wind-timeseries` to save vectors to the region's
`wind_timeseries` directory. Use `--wind-fields` or `--wind-timesteps` to specify
an explicit footprint or vector store. [Map CLI](../scripts/trackset_to_rp_maps.py)

## Create wind return-period maps

`return_period_maps` takes complete wind footprints, calculates one annual
maximum per represented year and grid cell, and ranks the maxima to estimate
wind-speed exceedance levels. Requested periods beyond the empirical range use
the nearest endpoint. The example saves a Zarr map set and one GeoTIFF per
return period, with wind speeds in m/s.

```python
from malkus import return_period_maps

wind_maps = return_period_maps(
    wind_footprints,
    [5, 10, 20],
    output=output_dir / "rp_maps/wind/example.zarr",
)
wind_maps.write_geotiffs(output_dir / "rp_maps/wind/usage")
```

## Create pressure return-period maps

`compute_pressures` calculates the minimum sea-level pressure for each cyclone
and grid cell. The Holland profile uses the track's environmental pressure where
available and the observation's basin default otherwise. It evaluates the full
output grid for each selected cyclone. Footprints and maps, including GeoTIFFs,
are written in millibars (`mbar`).

Pressure return periods use the full catalogue year range. Each annual minimum
includes a fixed regional environmental pressure. Set it with `background_basin`
or supply an override in Pa with `background_pressure_pa`. The maps describe
tropical-cyclone-associated pressure minima and use the nearest empirical level
for requested periods outside the empirical range.

```python
from malkus import compute_pressures, initialize_pressure_footprints

pressure_footprints = compute_pressures(
    tracks,
    grid,
    output=initialize_pressure_footprints(output_dir / "pressure_footprints/example.zarr", tracks, grid),
)
pressure_maps = return_period_maps(
    pressure_footprints,
    [5, 10, 20],
    background_basin="NA",
    output=output_dir / "rp_maps/pressure/example.zarr",
)
pressure_maps.write_geotiffs(output_dir / "rp_maps/pressure/usage")
```

To resume pressure footprints, open the store with `PressureFootprintSet.open`
and pass it as `output` to `compute_pressures` with `resume=True`.
`TrackSet.read_parquet` takes the inclusive year bounds from the original input
before applying the geographic filter. For an already-filtered file, pass the
original catalogue bounds with `year_bounds=(first, last)`.

The CLI can run the same workflow using the full IBTrACS catalogue and a 3°
track search buffer.

```bash
tracks=data/in/tracks/global/source-ibtracs_epoch-2020_scenario-none_gcm-none/tracks.geoparquet
pixi run python scripts/trackset_to_rp_maps.py "$tracks" \
  --name lesser-antilles --quantity pressure \
  --source ibtracs --epoch 2020 --scenario none --gcm none \
  --bbox -65 10 -58 20 --search-radius-deg 3 \
  --grid-resolution-deg 0.05 --pressure-basin NA \
  --return-periods 5 10 20
```

For prefiltered tracks, use `--regional-tracks --year-bounds FIRST LAST` in place
of `--search-radius-deg`. Use `--pressure-background-pa` to supply an explicit
background.

## Calibrate wind gradient height

The calibration uses hourly model winds from regional IBTrACS tracks and NOAA
ISD airport observations. The example uses the Lesser Antilles input tracks
and bounds and writes to `data/out/lesser-antilles/calibration/`.

```bash
pixi run python scripts/calibrate.py --name lesser-antilles
```

Set the sample selection with `--max-distance-km`, `--window-hours`,
`--minimum-observations`, and `--observation-floor-ms`. The fit gives each
paired hour equal weight and reports both hourly mean log bias and bias in
matched event peaks. Use `--response peak` to make the peak estimate primary.
Pass a chosen fitted height to a wind run with `--gradient-height-m` or
`SurfaceRoughness(gradient_height_m=...)`. [Calibration settings and output tables](calibration.md)

Generate the diagnostic plots and selection-sensitivity checks from the saved
calibration directory.

```bash
pixi run python scripts/plot_calibration.py \
  data/out/lesser-antilles/calibration --run-sensitivity
```

## Download Weather Underground station observations

Set `WU_API_KEY` in your terminal to an authorized Weather Underground API key.
The script searches each supplied bounding box for personal weather stations.
It uses the latest local global IBTrACS catalogue, or the one supplied with
`--tracks`, and requests each station's local dates when a storm was within
`--radius` kilometres (200 by default). It interpolates between consecutive
fixes up to 12 hours apart. Repeat `--bbox` to select separate areas in one
archive. Use `--discover-only` to list stations, `--station-id`
to limit them, and `--start` or `--end` to limit the dates.
[Station search API](https://www.wunderground.com/pws-api/utility/search/near)
[Station history API](https://developer.weather.com/docs/openapi/pws-historical-2-0/get-v2-pws-history-all)

```bash
pixi run python scripts/fetch_weather_underground.py \
  --name mascarenes \
  --bbox 57.28 -20.55 57.82 -19.90 \
  --bbox 55.15 -21.45 55.88 -20.81 \
  --bbox 63.30 -19.83 63.53 -19.62
```

The archive name determines the directory. This command uses
`data/in/observations/weather-underground/mascarenes/`.

Rerun the same command to resume an interrupted fetch. The output folder
records the latest settings in `fetch-args.json` and checkpoints station
discovery in `station-discovery.sqlite3` after each completed query. The script
recomputes the storm windows with the current settings and skips days already
in `station-days/`. Changing `--radius` or the dates can reuse station discovery
for the same bounds. Use `--refresh-stations` to scan those bounds again.

## Run an IBTrACS hindcast at points

Provide a CSV or Parquet table with unique `point_id` values and paired `lat`
and `lon` coordinates inside the bounding box. The output is a `WindFieldSet`
Zarr store with `(time, point)` vectors labelled by those IDs. Add `--land-cover`
and `--roughness-mapping` to downscale using land cover. The centred roughness
window defaults to 10 arcseconds and can be set with `--roughness-resolution-deg`.

```bash
pixi run python scripts/trackset_to_point_winds.py \
  --tracks data/in/tracks/global/source-ibtracs_epoch-2026_scenario-none_gcm-none/tracks.geoparquet \
  --points points.csv \
  --output data/out/mascarenes/wind_timeseries/points.zarr \
  --bbox 54.228516 -22.217920 64.973145 -18.333669 \
  --interp-temp-freq 5min
```

### Prepare Weather Underground validation points

Prepare a point table and a station-to-point mapping from the WU archive.
Use the same bounding box for preparation and wind evaluation.

```bash
pixi run python scripts/prepare_wu_points.py \
  --observations data/in/observations/weather-underground/mascarenes \
  --bbox 54.228516 -22.217920 64.973145 -18.333669 \
  --output-dir data/out/mascarenes/validation
```

Pass the resulting `points.parquet` to the point hindcast script. The
[Mascarenes notebook](../notebooks/mascarenes-wu-hindcast.ipynb) and
[Caribbean notebook](../notebooks/caribbean-wu-hindcast.ipynb) use
`points.parquet` and `station_points.parquet` under their regional
`validation/` directories. Their default Zarr stores are under
`wind_timeseries/` and named `ibtracs_none_none_2026_5min_stations.zarr`.
