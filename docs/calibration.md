# Gradient-height calibration

Run from the repository root after `pixi install`:

```bash
pixi run python scripts/calibrate.py
```

The defaults use the Lesser Antilles IBTrACS catalogue, bbox
`(-65, 10, -58, 20)`, GlobCover 2009 and the existing roughness mapping.
The shared defaults are defined once in
[`CalibrationSettings`](../src/malkus/calibration/settings.py). The library,
calibration script and diagnostics use this same dataclass. Command-line options
override its values for a run; the resolved settings are saved in `summary.json`
and used when replaying that run for plotting.

| Setting | Default | Command-line override |
|---|---:|---|
| `max_distance_km` | 200 | `--max-distance-km` |
| `window_hours` | 12 | `--window-hours` (half-width) |
| `minimum_observations` | 3 | `--minimum-observations` |
| `observation_floor_ms` | 1 | `--observation-floor-ms` |
| `surf_to_grad` | `1 / 0.85` ≈ 1.17647 | `--surf-to-grad` |
| `surface_height_m` | 10 | Edit the shared default |
| `evaluation_radius_m` | 1,000,000 | Edit the shared default |

For example, exclude observed winds below 2 m/s:

```bash
pixi run python scripts/calibrate.py --observation-floor-ms 2
```

The observation floor must be finite and positive because the fit uses log
ratios. It is applied before checking the minimum number of paired observations.

Selection uses track geometry and reporting availability. All retained hours
count equally. The script fits both the mean hourly log residual and the
log ratio of matched window maxima. The hourly mean is the default primary
response; to use peaks as the primary response:

```bash
pixi run python scripts/calibrate.py --response peak
```

Use `--tracks`, `--bbox`, `--land-cover`, `--roughness-mapping`, `--cache-dir`
and `--output-dir` to change inputs and destinations. `--surf-to-grad`
overrides the surface-to-gradient multiplier $V_g/V_s$, which must be finite
and at least one. The shared wind default is stored as `1 / 0.85` in
[`wind/levels.py`](../src/malkus/wind/levels.py). Surface rotational vmax is
multiplied by this factor before profile evaluation. The reference surface
background is converted with the same multiplier and combined with the
gradient-level rotation. Roughness factors for each candidate height reduce
the total vector to the surface.

A different height scan can be requested with:

```bash
pixi run python scripts/calibrate.py \
  --h-values 10 18 50 100 500 1000 2000 5000 10000 \
  --output-dir data/out/calibration/wider-height-scan
```

## Observations and wind sampling

The station inventory is NOAA's
[ISD history table](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv).
Stations must have an ICAO identifier, lie inside the bbox and have an
overlapping period of record. Identifiers combine the six-character USAF code
and five-character WBAN code, retaining leading zeros. Separate inventory
records for one airport retain their own identifiers.

For each event-station, WGS84 distances are calculated along the hourly
interpolated track. The nearest hourly position defines closest approach.
By default, pairs within 200 km qualify for a ±12-hour analysis window, clipped to the
available track and station period of record. No wind-speed prediction is
needed to select these windows.

Only station-years needed by the selected windows are fetched, with four
download threads. Complete CSVs are cached under
`data/in/observations/noaa-isd/`. Missing station-years are skipped;
other download errors stop the run and are recorded in the summary.

The loader reads routine SYNOP/METAR reports (`FM-12` and `FM-15`).
It decodes sustained wind from `WND` in tenths of m/s, removes the
`9999` missing value, and accepts speed-quality codes `0`, `1`, `4`,
`5`, `9`, denoting gross-limit or full checks in the
[NOAA format documentation](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf).
Gusts and special reports are excluded. Report and wind-type codes are saved;
report frequency is not interpreted as the wind-averaging period, and no
averaging-time conversion is applied.

One report is kept per station and UTC hour: the closest to that hour, with
ties resolved by the earlier timestamp. The wind model evaluates the exact
station coordinates with hourly temporal track interpolation. Its east/north
components are interpolated to each actual report time before taking magnitude.
Observations are never interpolated, and model values are not extrapolated.
Interpolation using a failed, zero-filled model sample is unavailable.

Station roughness is taken from the containing production-grid cell,
defaulting to 0.05 degrees. Only roughness is gridded; calibration creates no
regional wind cubes or footprints. Point and grid calculations share the same
timestep iterator, profile, surface conversion and failure handling.

## Fit

1. Evaluate 21 logarithmically spaced candidate heights from 10 to 2,000 m.
   `--h-values` replaces this grid.
2. Fix the common sample across all candidates: observations must be at least
   the configured observation floor (default 1 m/s) and model winds must be
   positive and finite at every height. Require
   at least three remaining paired observations per event-station.
3. Collapse each event-station to the arithmetic mean of hourly
   \(\ln(m/o)\), with equal weight per retained hour. Also calculate
   \(\ln[\max(m)/\max(o)]\) over exactly those same report times. The maxima
   can occur at different times within the window.
4. Fit an intercept plus crossed event and station random effects by REML
   using `statsmodels`. Estimate event, station and local variances
   separately. Pairs are not weighted by their observation count; the fitted
   covariance accounts for shared events and stations.
5. For each response, interpolate a unique zero crossing in log height and
   evaluate that height for verification. Approximate 95% height intervals
   use the intercept standard error divided by the local slope in log height.
   They are conditional on the slope and exclude bootstrap or analysis-choice
   uncertainty.

`--response mean` selects the hourly-mean estimate as primary;
`--response peak` selects the peak estimate. Both are always saved.
A disagreement between the two can reflect profile shape, timing, background
winds or sampling, rather than a uniform speed bias. Roots are never
extrapolated beyond the candidate range or replaced by a boundary minimum.

The fitted height is an effective model parameter. It is not automatically
written into production settings. Production uses the
[shared gradient-reference height](method.md#52-implemented-power-law), which
can be overridden for a run. Production and calibration share the
surface-to-gradient multiplier default of `1 / 0.85`.

## Results

Results default to `data/out/calibration/lesser-antilles/`:

| File | Contents |
|---|---|
| `summary.json` | Settings, primary response, input paths, sample counts, both estimates, intervals and verification fits |
| `stations.csv` | Station identifiers, country/territory labels, coordinates, reporting dates and assigned roughness |
| `windows.parquet` | Geometry-selected windows, closest-approach times and distances |
| `matched_hourly.parquet` | Common observations, closest approaches and model winds by candidate/verification height |
| `event_station.parquet` | `mean` and `peak` log responses, paired counts and matched maxima by height |
| `height_scan.csv` | Biases, standard errors, variance components and status for scan/verification fits |

The process exits successfully when the primary response has a verified
zero crossing. An unbracketed scan still saves its tables and summary and exits
with status 1. The summary is marked `running` during execution and records
the failure reason if preparation, downloading or fitting stops the run.

## Diagnostic plots

Generate all diagnostics, including sensitivity fits for plot 5:

```bash
pixi run python scripts/plot_calibration.py \
  data/out/calibration/lesser-antilles --run-sensitivity
```

Subsequent plotting reuses the saved sensitivity tables:

```bash
pixi run python scripts/plot_calibration.py data/out/calibration/lesser-antilles
```

Plots use the specified calibration directory. `--case-dir` explicitly selects
another case; `--output-dir` changes the plot destination. Standard figures
are 9 × 6 inches. The station-event matrix expands with the number of stations
and events, using small square cells. Figures are saved as PNG and PDF.
Open `plots.html` for the gallery.

| Prefix | Diagnostic |
|---|---|
| `02` | Hourly log residuals against time from closest approach |
| `03` | Mean and peak bias curves, standard errors and height intervals |
| `04` | Individual station-event mean-response curves behind the fitted mean |
| `05` | Sensitivity to distance, window, paired count and hourly aggregation loss |
| `07` | Event/station effects for the primary response, with prediction-error intervals and pair counts |
| `08` | Stations as rows and chronological events as columns, with one-decimal collapsed residuals and purple/white/red colours centred at zero |
| `09` | Binned residual against modelled wind, with event-cluster bootstrap intervals |
| `10` | Modelled versus observed event peaks over identical matched hours |

The diagnostic height is the primary response's fitted height, when available.
Otherwise it is the upper scan bound and is labelled explicitly as a boundary.

Individual station-event figures are separate from the numbered diagnostics.
Each is a 9 × 6-inch PNG with model and observations on the same axes,
fixed to −30 to +30 hours from closest approach and 0–30 m/s.
The configured calibration window is shaded. Model curves are replayed from
the saved settings, including hours without observations; observations and
response annotations use the calibration's matched hours. Titles identify the
storm and airport.

Files live under `event_station_panels/`, with an HTML index and CSV manifest.
The main gallery links to this index. Regeneration removes obsolete PNGs listed
in the preceding manifest.

By default, plotting regenerates all numbered diagnostics and individual
station-event figures. Use `--plots 8` to regenerate only the residual matrix.
Use `--station-events` alone for only the individual figures, or combine it
with `--plots` to choose additional diagnostics. The gallery includes all
figures present in the output directory. Plotting alone does not refit calibration.

Plot 8 uses the primary response (`mean` or `peak`) at the diagnostic height.
Stations are grouped alphabetically by country/territory, with labelled brackets
and separators, and ordered north to south within each group. Country labels
are saved with newly discovered stations; saved cases without them use regional
ICAO mappings, including airport-specific French and Dutch territory entries.
Stations are labelled with ICAO and airport names; duplicate ICAOs also show
their station IDs. Events are ordered chronologically
and labelled with storm name, year and event ID. Negative log ratios are purple
(model underprediction), positive ratios are red (overprediction), and zero is
white. The symmetric colour limits cover all residuals. Cells without a retained
pair are grey and unannotated. Full-precision values are also saved in
`08_residual_matrix.csv`. The gallery allows horizontal scrolling of this plot.

Plot 5 varies one choice at a time: distance cutoffs of 100/250/500 km,
window half-widths of 12/24/36 hours, minimum paired counts of 3/6/12, and
arithmetic mean versus Huber location (threshold 0.25 in log-speed units).
The saved baseline value is also included for each selection parameter.
The Huber check is an optional robust aggregation; it does not prioritise
higher wind speeds. REML remains Gaussian. Results and sample counts are
saved in `stability.csv`; cases live under `sensitivity/`.
Boundary triangles and failure crosses are distinct from fitted heights.

Random-effect intervals include intercept estimation with variance components
held fixed. Plot 9 averages within each pair/bin before averaging pairs and
uses 500 whole-event bootstrap draws with a fixed seed. These intervals are
conditional on the observed stations. Numeric diagnostics are also saved in
`random_effects.csv` and `residual_wind_bins.csv`.

Cross-validation, bootstrap uncertainty for the fitted height and stochastic
corrections to synthetic storms remain deferred.
