# Implementation guide

This guide explains the main objects, functions and execution paths in malkus.
For the physical assumptions and implemented equations, see the
[modelling method](method.md). The [README](../README.md) gives installation
instructions and short usage examples.

The public Python API is exported from
[malkus.__init__](../src/malkus/__init__.py). Functions prefixed with an underscore
are internal implementation details.

## 1. Architecture and data flow

The wind calculation accumulates event maximum-speed footprints and optionally
saves timestep vectors during the same pass. Footprints then supply return-period
maps.

~~~mermaid
flowchart LR
    T["TrackSet"] --> C["compute_winds"]
    G["RegularGrid"] --> C
    P["WindProfile and downscaling"] --> C
    C --> E["WindFootprintSet"]
    C -. optional storage .-> V["WindFieldSet: Zarr"]
    V --> F["compute_footprints"]
    F --> E
    E --> R["return_period_maps"]
    R --> M["ReturnPeriodMapSet"]
    M --> X["Zarr and GeoTIFF"]
    M --> Q["pool_return_period_maps"]
~~~

| Object | Main data | Responsibility |
|---|---|---|
| `TrackSet` | GeoDataFrame of track observations | Normalize, validate, select and iterate tracks; carry catalogue conventions |
| `RegularGrid` | One-dimensional latitude and longitude arrays | Define cell centres, array order and evaluation points |
| `WindProfile` | Callable evaluator and native wind level | Describe how to evaluate a radial vortex profile |
| `SurfaceRoughness` | Land-cover and mapping paths, reference heights | Produce a static grid of total-wind scale factors |
| `WindFieldSet` | Per-event `(time, lat, lon)` vector datasets | Store final surface winds at each timestep on disk |
| `WindFootprintSet` | `(event, lat, lon)` scalar dataset | Store each event's maximum instantaneous wind speed |
| `ReturnPeriodMapSet` | `(return_period, lat, lon)` scalar DataArray | Hold empirical hazard maps and export GeoTIFFs |

The catalogue and hazard wrappers are frozen dataclasses. Their attributes cannot
be reassigned normally, but the DataFrames, arrays and xarray objects they contain
are still mutable.

## 2. Track catalogues and conventions

### TrackSet

[tracks/trackset.py](../src/malkus/tracks/trackset.py) contains `TrackSet`, the
main input object. Its `tracks` attribute is a GeoDataFrame with one row per
source observation. Important columns include `track_id`, `time_utc`, `year`,
`basin_id`, `lat`, `lon`, `max_wind_speed_ms`,
`radius_to_max_winds_km` and `min_pressure_hpa`.

Construction calls `normalise_track_frame` and `validate_track_frame` from
[schema.py](../src/malkus/tracks/schema.py). Normalization converts timestamps to
UTC, derives missing coordinates from point geometry when possible, wraps
out-of-range longitudes, and sorts by event ID and time. Supplied latitude and
longitude are authoritative; geometry is regenerated in EPSG:4326.

Validation checks the required columns, numeric types, coordinate ranges,
positive-value constraints and duplicate observation times. Additional physical
constraints, such as environmental pressure exceeding central pressure, are
checked during wind evaluation.

The main catalogue methods are:

| Method or property | Behaviour |
|---|---|
| `read_parquet(...)` | Read Parquet or GeoParquet, construct validated catalogues and apply optional filters |
| `track_ids`, `get_track(id)`, `iter_tracks()` | Access events in the catalogue's stable order |
| `filter_by_bbox(...)` | Keep each matching event from its first to last observation inside a buffered bbox, preserving observations between those endpoints |
| `filter_by_minimum_max_wind_speed(...)` | Select events by their peak wind, retaining their complete currently available tracks |
| `filter_first_tracks(n)` | Keep the first `n` event IDs |
| `filter_first_years(n)` | Currently keep rows with `year < n`; this is a numeric cutoff, not a count of distinct historical years |
| `with_metadata(...)` | Return another catalogue with added or replaced descriptive metadata |
| `footprint_metadata` | Assemble catalogue provenance, including `model_family` and `is_synthetic` |

The filtering methods return new `TrackSet` wrappers and preserve source
conventions and metadata. The bbox is ordered `(west, south, east, north)`;
its search radius is expressed in degrees.

`read_parquet` reads each file fully, filters it, and accumulates retained frames
for concatenation. It is not a lazy track reader. Multiple input files must have
non-overlapping event IDs and year values. Bbox filtering precedes peak-wind
filtering; the optional `n_years` cutoff is applied after concatenation.

### Source, reference frame and vertical level

Three pieces of information describe input winds:

- `TrackSource` identifies the catalogue family.
- `WindSpeedReference` distinguishes earth-relative from eye-relative vmax.
- `WindLevel` distinguishes surface from gradient-level vmax.

The first two are defined in [source.py](../src/malkus/tracks/source.py);
the vertical-level enum and default conversion ratio are in
[levels.py](../src/malkus/wind/levels.py).

| Source | Input reference frame | Synthetic |
|---|---|---|
| IBTrACS | Earth-relative | No |
| IRIS | Earth-relative | Yes |
| STORM | Earth-relative | Yes |
| CHAZ | Eye-relative | Yes |
| Emanuel | Eye-relative | Yes |

Known sources resolve these properties automatically and reject conflicting
overrides. A custom source requires an explicit boolean `is_synthetic`;
`require_wind_speed_reference()` also requires a resolved reference frame before
wind generation. Input `wind_level` defaults to surface and is independent of
the source's reference frame.

## 3. Geometry and numerical wind components

### RegularGrid and PointCloud

[grid.py](../src/malkus/hazard/grid/grid.py) defines both objects.

`RegularGrid.from_bbox(bounds, resolution)` constructs a regular EPSG:4326 grid
of cell centres. The number of cells is rounded up in each direction, so the
computed cell-edge bounds can extend beyond a requested northeast edge.
`grid.shape` is `(nlat, nlon)`; latitude increases from south to north and
longitude from west to east. `grid.bbox` returns cell-edge bounds.

`grid.flat_points` creates a `PointCloud` containing flattened coordinate pairs
in the same order as a flattened grid-shaped array. Its
`indices_within_radius(lat, lon, radius_m)` method selects points around an eye.
The wind generator fills vectors at those indices, then reshapes them back onto
the grid.

[geodesic.py](../src/malkus/hazard/grid/geodesic.py) supplies the Numba-compiled
spherical bearing and great-circle-distance calculations used for grid points.
Track interpolation and translation calculations separately use WGS84
ellipsoidal geodesics.

### Track interpolation

[interpolate.py](../src/malkus/wind/interpolate.py) exposes two main functions:

- `interpolate_track` accepts one storm's table. With `spacing_factor=None`,
  it samples at a fixed temporal frequency, defaulting to `"1h"`. With a
  positive spacing factor, it calls `_interpolate_track_by_distance` and samples
  approximately at that fraction of the local radius to maximum winds.
- `derive_track_motion` adds translation heading and speed. The final observation
  repeats the preceding segment's heading and speed. Single-observation storms
  have zero heading and speed.

The event worker calls these functions in sequence. The interpolation details
and approximations are described in [method.md](method.md).

### WindProfile and evaluate_at_points

[profiles.py](../src/malkus/wind/profiles.py) defines the callable `WindProfile`
descriptor. It carries `function`, `wind_level` and a diagnostic `name`.
Its input vmax and returned radial speeds share its declared native level.
The built-in `holland_1980` wraps the Numba-compiled `_holland_1980` kernel and
declares gradient level. It solves gradient-wind balance for the Holland pressure
profile, with air density in the pressure-gradient contribution and a separate
Coriolis-squared contribution. Its shape parameter sets the gradient wind speed
at the supplied radius `r_max_m` to `v_max_ms`. Constants, equations and the
radius normalisation are described in [method.md](method.md#4-holland-1980-radial-profile).

[evaluate.py](../src/malkus/wind/evaluate.py) contains `evaluate_at_points`, the
numerical calculation for one eye position and equal-length one-dimensional
longitude and latitude arrays. It:

1. Validates scalar inputs and the profile declaration.
2. Expresses input vmax at the surface and removes the background magnitude
   for earth-relative input winds.
3. Converts rotational vmax to the profile's native level and evaluates it.
4. Converts the reference surface background to the profile's native level
   using `surf_to_grad` for a gradient profile, and tapers it with radius.
5. Resolves tangential rotation into eastward and northward components and
   adds the background vector at the same level.
6. Applies the common surface factor to both components of the total vector.

The default return value is speed magnitude; `return_components=True` returns
`(u_east_ms, v_north_ms)`. Both are final earth-relative surface quantities.

Supporting functions and data are:

| Module | Main function or constant | Role |
|---|---|---|
| [advection.py](../src/malkus/wind/advection.py) | `lin_chavas_2012` | Return the slowed and rotated surface background as a complex east/north vector |
| [decay.py](../src/malkus/wind/decay.py) | `sigmoid_decay` | Taper background advection with radius |
| [env_pressure.py](../src/malkus/wind/env_pressure.py) | `ENV_PRESSURE` | Supply basin-specific environmental-pressure defaults |
| [levels.py](../src/malkus/wind/levels.py) | `DEFAULT_SURF_TO_GRAD`, `validate_surf_to_grad` | Define the multiplier `Vgradient / Vsurface` as `1 / 0.85` and require a finite value at least one |

The point evaluator raises on invalid inputs or non-finite results. The fields
module implements the policy of replacing a failed timestep with zeros.

### SurfaceRoughness and downscaling functions

[roughness.py](../src/malkus/wind/downscale/roughness.py) separates preparation
of a spatial factor field from evaluation of winds:

- `roughness_from_land_cover` reads the overlapping land-cover window, maps
  classes through the CSV, averages roughness onto the target grid, and fixes
  raster row order to match ascending grid latitude.
- `power_law_scale_factors` converts roughness lengths and two reference heights
  into wind-speed scale factors.
- `surface_roughness_factors` combines those operations.
- `SurfaceRoughness` stores paths and reference heights and implements the
  callable interface `method(grid) -> factors`.

`compute_winds` accepts any downscaling callable that returns finite,
non-negative factors with `grid.shape`. It computes them once before event
processing. For a gradient-native profile, explicit factors replace the uniform
`1 / surf_to_grad` fallback. A surface-native profile already returns surface speeds
and rejects an explicit gradient-to-surface downscaler.
For gradient profiles, the reference surface background is multiplied by
`surf_to_grad` before vector addition. The common surface factor then scales
both rotation and background; its value is also applied when rotation is zero.

The API and command line share `DEFAULT_GRADIENT_HEIGHT_M` from
[levels.py](../src/malkus/wind/levels.py); shell runners forward explicit
overrides and otherwise inherit that default. See the
[reference-height configuration](method.md#52-implemented-power-law).
`wind/downscale/pbl.py` is currently empty; active downscaling is implemented
in the roughness module.

## 4. Timestep fields: generation and storage

### WindFieldSet

[fields.py](../src/malkus/hazard/fields.py) owns the timestep calculation and
`WindFieldSet` container. Each collection is backed by a Zarr path; timestep
cubes are never retained in memory.

Its two access patterns serve different purposes:

~~~python
fields.data                    # Event/year catalogue, flags, grid and metadata
fields.get_event("storm-1")     # Vector dataset with dimensions (time, lat, lon)
~~~

`data` is not a single combined vector cube. Each event has its own time axis,
which accommodates different durations and adaptive sampling. `get_event`
validates the event's variable dimensions, surface/earth-relative conventions,
increasing timestamps and agreement with the catalogue grid.

`event_ids`, `grid` and `complete` provide common queries.
`require_complete()` rejects unfinished collections, and `get_event` rejects
an unfinished individual event. `WindFieldSet.open(path)` opens a persisted
catalogue without reading all of its wind arrays.
The catalogue's `wind_field_format="surface_vectors_v1"` marker identifies this
layout and prevents scalar footprint stores from being opened as timestep fields.

### compute_winds and its helpers

`compute_winds(trackset, grid, ...)` returns a `WindFootprintSet`. It resolves
conventions, validates settings and factors, and checks destination provenance.
`output` optionally selects a persisted footprint destination; otherwise the
returned footprints are in memory. `timestep_output` optionally selects an
initialized `WindFieldSet` for saving vectors during the same calculation.
`_prepare_output` checks either destination's grid, event years, completed flags
and provenance, including when processing a subset of the catalogue.

The internal call sequence is:

~~~text
compute_winds
  map / ProcessPoolExecutor.submit
    _compute_event
      interpolate_track + derive_track_motion
      _iter_surface_vectors              yield each timestep's u, v
        evaluate_at_points               perform the numerical calculation
      optional vector writes + running maximum
      optional footprint write
~~~

`_iter_surface_vectors` finds grid points within `evaluation_radius_m`, resolves
environmental pressure, converts kilometres and hPa to SI units, and supplies
point-specific roughness factors to the evaluator. Points outside the evaluation
radius retain zero vectors. Its default cutoff is 1,000 km.

With `n_workers=1`, events run through Python's `map` in the calling process.
Larger values use a process pool with the `spawn` context. Each worker
processes complete events, with up to `batch_size` outstanding events per worker
(default 32). The parent records each storm's completion as its result arrives.
Use `show_progress=True` to display a storm progress bar. The map CLI enables
the bar for wind runs and counts reused storms at startup.

For application scripts using multiprocessing, put the orchestration call
behind `if __name__ == "__main__":`. Custom profile functions passed to workers
must also be importable and picklable, typically by defining them at module
level.

### Storage layout and memory

`initialize_wind_fields(path, trackset, grid)` creates a new store and refuses
to overwrite an existing one. Its layout is approximately:

~~~text
wind-timesteps.zarr/
  event(event)
  year(event)
  computed(event)
  lat(lat)
  lon(lon)
  events/
    0/
      time(time)
      lat(lat)
      lon(lon)
      u_east_ms(time, lat, lon)
      v_north_ms(time, lat, lon)
    1/
      ...
~~~

Group names use catalogue indices, not track IDs, so IDs containing slashes
cannot accidentally create nested paths. The catalogue maps event IDs to those
indices. Event timestamps are stored as integer nanoseconds with UTC metadata
and decoded to datetimes when opened through xarray.

Wind components use float32, with chunks of one timestep and spatial tiles of
at most 256 by 256 cells. Completion flags have separate event chunks. This lets
workers write separate event groups independently.

Generation holds timestep-sized vector arrays and one running maximum per active
event. There are no whole event time cubes. Without a footprint destination, the
parent retains one footprint per event; with a destination, workers write those
footprints directly. Optional timestep storage writes the full spatial grid,
including zeros outside the evaluation radius.

### Failure handling, provenance and resuming

A wind-evaluation exception or non-finite stored vector makes
`_iter_surface_vectors` reset both components of the entire timestep to zero.
It logs the event ID, timestamp and error, then continues. These zero-filled
slices are normal stored samples for subsequent reductions; an event consisting
entirely of such slices can still be complete.

Global configuration errors, track-preparation failures and storage-write errors
propagate. A storage failure leaves the event incomplete, so a partly written
event is not exposed as a completed field.

By default, calculating an already completed requested event raises.
With `resume=True`, completed products are reused and incomplete event groups
are regenerated. If timesteps are already complete but a footprint is missing,
`_maximum_wind` reduces the saved vectors without reevaluating winds. If a
footprint is complete but its requested timesteps are missing, those timesteps
are generated. When both products are complete the event is skipped. Completion describes successful
storage, including any zero-filled evaluation failures; resume does not retry
those failures inside a completed event.

Provenance includes the input wind level and reference frame, source family,
profile name and level, conversion factor, interpolation settings, evaluation
radius and downscaling settings. A SHA-256 digest of the actual scale-factor
array detects changed factors even when the callable type is unchanged.
Conflicting settings are rejected before new event writes.

## 5. Event footprints and return-period maps

### WindFootprintSet and compute_footprints

[footprint.py](../src/malkus/hazard/footprint.py) contains the scalar event product.
A `WindFootprintSet` wraps an xarray Dataset or a Zarr path. Its dataset has:

- `max_wind_speed_ms(event, lat, lon)`;
- `computed(event)`;
- event IDs, `year(event)`, grid coordinates and calculation metadata.

`compute_winds` normally generates footprints directly. To derive footprints
from an existing timestep store, `compute_footprints(fields, output=None)`
requires a complete `WindFieldSet`.
For each event it reads one timestep at a time, forms `hypot(u, v)`, and updates
a running maximum using `_maximum_wind`. It returns an in-memory collection or writes to an initialized
`WindFootprintSet`. It does not independently maximize u and v.

For persisted output, event IDs, years and grid must match the input collection,
and the destination must contain no computed events.
`initialize_wind_footprints` creates or resets the destination with Zarr mode `"w"`;
unlike the timestep initializer, it replaces an existing store at that path.
Opening an existing footprint store uses `WindFootprintSet.open`.

The footprint module also supplies shared internal helpers:
`_event_metadata` requires one year per event, `_validate_grid` checks grid
compatibility, `_set_provenance` rejects conflicting settings, and coordinate
helpers write xarray-compatible Zarr arrays. The fields module imports these
helpers. The footprint module imports `WindFieldSet` locally inside the reducer
to avoid a runtime import cycle.

`PressureFootprintSet` uses the same event layout with
`min_sea_level_pressure_mbar`. `compute_pressures` reduces each event directly
to a minimum and records the catalogue year bounds in the footprint store.
Both drivers use the footprint module to prepare persisted destinations. It
checks the grid, event years, completion flags and calculation settings before
workers write results.

### ReturnPeriodMapSet and return_period_maps

[rp_map.py](../src/malkus/hazard/rp_map.py) defines `ReturnPeriodMapSet`, backed
by a DataArray or a Zarr path. Its `data` has dimensions
`(return_period, lat, lon)` and uses `max_wind_speed_ms` for wind or
`min_sea_level_pressure_mbar` for pressure.

`return_period_maps(footprints, return_periods, output=None)` requires complete
footprints. Wind takes annual maxima over years with events. Pressure takes
annual minima over the full catalogue exposure, including the regional
environmental pressure in every year. Both rank the annual extremes per cell
and use `(n_years + 1) / rank` to assign plotting positions. Requested periods
are linearly interpolated and clamped to the empirical endpoints. The annual
and ranked arrays are held in memory.

`ReturnPeriodMapSet.open` reopens stored maps.
`write_geotiffs(directory)` writes one EPSG:4326 GeoTIFF per return period,
flipping the internally ascending latitude axis to north-up raster order.
Raster tags include the variable name, units and dataset attributes.
GeoTIFF and Zarr writers permit replacement by maps of the same quantity.

### pool_return_period_maps

This function combines maps of the same quantity, with optional non-negative
weights in matching list order. Coordinates, grid resolution and wind level
must agree. It returns an xarray Dataset with weighted mean and IQR variables
for the input quantity, optionally persisted to Zarr.

Pooling summarizes maps at matching return periods; it does not merge event
catalogues and estimate a new return-period curve.

## 6. Putting the public API together

This example uses fresh output-store paths and hourly IBTrACS sampling:

~~~python
from malkus import (
    RegularGrid, SurfaceRoughness, TrackSet, TrackSource,
    compute_winds,
    initialize_wind_fields, initialize_wind_footprints, return_period_maps,
)

bounds = (-65, 10, -58, 20)
tracks = TrackSet.read_parquet(
    "data/in/tracks/global/"
    "source-ibtracs_epoch-2020_scenario-none_gcm-none/tracks.geoparquet",
    source=TrackSource.IBTRACS,
    bbox=bounds,
    search_radius_deg=3.0,
)
grid = RegularGrid.from_bbox(bounds, resolution=0.05)
roughness = SurfaceRoughness(
    "data/in/land_cover/glob_cover_2009/GLOBCOVER_L4_200901_200912_V2.3.tif",
    "data/in/land_cover/glob_cover_2009/land_cover_to_surface_roughness.csv",
)
footprints = compute_winds(
    tracks, grid,
    interpolation_frequency="1h",
    downscaling=roughness,
    output=initialize_wind_footprints("footprints.zarr", tracks, grid),
    timestep_output=initialize_wind_fields("wind-timesteps.zarr", tracks, grid),
)
maps = return_period_maps(footprints, [5, 10, 20], output="rp-maps.zarr")
maps.write_geotiffs("rp-geotiffs")
~~~

To resume field generation, use
`WindFieldSet.open("wind-timesteps.zarr")` as `timestep_output` and set `resume=True`
instead of calling the timestep initializer again.

## 7. Command-line workflows and plotting

Scripts under `scripts/` connect the library objects to filesystem paths and
catalogue metadata. Run the shell runners from the repository root.

| Entry point | Responsibility |
|---|---|
| [trackset_to_rp_maps.py](../scripts/trackset_to_rp_maps.py) | Load/filter tracks, compute footprints with optional timestep storage, calculate maps and export GeoTIFFs |
| [calibrate.py](../scripts/calibrate.py) | Match hourly airport winds to NOAA observations and fit gradient height |
| [plot_calibration.py](../scripts/plot_calibration.py) | Run calibration sensitivity checks and draw diagnostic figures |
| [run_historic.sh](../scripts/run_historic.sh) | Run IBTrACS with temporal interpolation, then generate track plots and an accumulation animation |
| [run_trackset.sh](../scripts/run_trackset.sh) | Run a canonical trackset using spatial interpolation, then generate the same plotting products |
| [run_all_tracksets.sh](../scripts/run_all_tracksets.sh) | Discover canonical catalogues, invoke the per-trackset runner, and pool contemporary/future maps |
| [filter_tracksets_by_bbox.py](../scripts/filter_tracksets_by_bbox.py) | Write regional track catalogues using source inference and buffered bbox filtering |
| [pool_rp_maps.py](../scripts/pool_rp_maps.py) | Select map stores from one or more input folders and optionally give each source family equal total weight |
| [plot_track_footprints.py](../scripts/plot_track_footprints.py) | Plot an event footprint with a track overlay and storm name when available |
| [plot_rp_map_accumulation.py](../scripts/plot_rp_map_accumulation.py) | Animate the change in return-period maps as catalogue years accumulate |
| [plot_pooled_rp_maps.py](../scripts/plot_pooled_rp_maps.py) | Plot pooled means and interquartile ranges |
| [plot_adaptive_interpolation_demo.py](../scripts/plot_adaptive_interpolation_demo.py) | Compare footprints under different temporal and spatial sampling choices |

The Python pipeline exposes mutually exclusive `--interp-temp-freq` and
`--interp-dist-factor` options. `--wind-fields` points to the scalar footprint
store; optional `--wind-timesteps` also saves vectors. The shell runners save
both products by default.

`run_historic.sh` defaults to the global epoch-2020 IBTrACS catalogue, hourly
sampling, a 0.05-degree grid, and return periods of 5, 10 and 20 years. It writes
under `data/out/<name>/` by default and includes frequency in product filenames.
The batch runner pools stores directly in `rp_maps/wind/`. Pass
`rp_maps/wind/historic/` as another input folder to include historical maps.
The canonical catalogue folder pattern is
`source-{source}_epoch-{epoch}_scenario-{scenario}_gcm-{gcm}`; runners extract
metadata from that name.

The track plotter reads completed scalar footprints, not timestep vectors.
Its `_raw_observations_for_field` helper uses raw observations within a
two-degree plotting buffer when available. If an event has no observations
inside that buffer, it uses the full available raw track. Ranking with
`--most-intense` and rendering use the same selected observations, so storms
admitted by a larger wind-generation buffer remain plottable.

### Airport calibration

`calibration/isd.py` discovers regional stations, caches NOAA station-years,
decodes routine sustained winds, and retains one report per UTC hour.
`calibration/settings.py` defines `CalibrationSettings` and all shared model and
sample-selection defaults. `calibrate.py` parses command-line overrides into
one instance, saved with the run. Diagnostics and plotting reconstruct that
instance from the saved settings. `calibration/height.py` holds `StationWindModel`,
which prepares hourly tracks, uses the shared timestep iterator with a
`PointCloud`, and samples model components at actual observation times.
The grid worker reshapes the same iterator's flat vectors for storage.

Calibration assigns production-cell roughness to the exact station coordinates.
By default it selects passages within 200 km and fixes ±12-hour windows from track geometry.
A common sample across candidate heights must contain at least three paired
observations per event-station. Each pair has an equal-weight mean hourly log
residual and a matched-peak log ratio.
`fit_bias` uses a crossed event/station REML model; `zero_bias_height` interpolates
a bracketed zero in log height. `calibrate` assembles the scan, peak comparison
and verification fits. There is no automatic default-height update.
See [calibration.md](calibration.md) for equations, defaults and output tables.

`calibration/diagnostics.py` loads saved cases and reuses candidate station winds
for the loss comparison. Distance, window and minimum-count checks share one
set of point evaluations covering their combined windows. `fit_calibration` fits
those cached predictions using the same common-sample and root-verification
procedure as `calibrate`.
`calibration/plots.py` renders eight diagnostic figures, individual station-event figures and an
HTML gallery. `random_effects` computes crossed-model BLUPs and their prediction
errors using the fitted covariance components. The observation-speed floor,
distance, time window, minimum paired count and surface-to-gradient multiplier have
command-line overrides backed by the shared defaults in `settings.py`.

## 8. Extending and navigating the implementation

A new radial model can be wrapped with
`WindProfile(function, WindLevel.GRADIENT)` or `WindLevel.SURFACE`.
Use the existing keyword interface for radii, vmax, radius, pressures and
latitude. Export it from `malkus.__init__` if it belongs in the public API.
A new downscaler can implement `__call__(grid)` and return a grid-shaped array;
the event scheduler and footprint reducer can remain unchanged.

To add a known catalogue source, update `TrackSource` and both source-convention
mappings in `tracks/source.py`. Keep source identity, reference frame, vertical
level and synthetic status separate.

For work on event scheduling, persistence, resuming or timestep failure handling,
start with `hazard/fields.py`. For maximum-speed reduction start with
`hazard/footprint.py`; for annual maxima, map statistics or GeoTIFF export,
start with `hazard/rp_map.py`.

Existing coverage follows these boundaries: catalogue/schema behaviour in
`tests/test_trackset.py`, numerical components in the evaluation, interpolation
and roughness tests, event storage and reduction in `test_fields.py` and
`test_footprint.py`, statistics/export in `test_rp_map.py`, and observation
matching and calibration statistics in `test_calibration.py`.
