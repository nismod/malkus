"""Scientific diagnostic figures for saved airport calibrations."""

from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from textwrap import fill
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from malkus.tracks.trackset import TrackSet

from .diagnostics import CalibrationCase
from .height import PAIR, StationWindModel, fit_bias, match_observations, random_effects
from .isd import HOURLY_URL, airport_country, download, read_winds
from .settings import CalibrationSettings


BLUE, ORANGE = "#2166ac", "#c65d18"
FIGURE_SIZE = (9, 6)
STATION_EVENT_WINDOW_HOURS = (-30, 30)
CAPTIONS = {
    "02_hourly_residuals": "One line per event-station; colours identify stations. Gaps in reports break the lines. Hours within a pair are dependent.",
    "03_mean_bias": "Mean log bias with ±1 standard error. The separate strip shows approximate 95% delta-method height intervals. Curves stop at the evaluated scan limits.",
    "04_pair_cloud": "Individual event-station mean responses and the crossed-model mean. Thin curves show the scatter behind the calibration curve.",
    "05_stability": "Sensitivity to distance cutoff, time window, minimum paired observations and hourly aggregation loss. Triangles mark scan boundaries with no root; crosses mark failed fits. Huber changes the hourly collapse; REML remains Gaussian.",
    "07_random_effects": "Predicted event and station effects, with 95% prediction-error intervals. Variance components are treated as known; intercept estimation is included. Marker sizes and n show contributing pairs, not independent hours.",
    "08_residual_matrix": "Collapsed station–event log(modelled / observed) for the primary response at the diagnostic height, displayed to one decimal place. Purple indicates underprediction and red overprediction. Blank grey cells have no retained pair. Stations are grouped alphabetically by country/territory, with labelled brackets and separators; events run chronologically. Scroll horizontally or open the PNG/PDF for the full matrix. Full-precision values are saved in 08_residual_matrix.csv.",
    "09_residual_by_wind": "Within each wind bin, average log residuals within event-station pairs, then average pairs. Intervals use 500 whole-event bootstrap draws, conditional on the observed stations.",
    "10_event_peaks": "Modelled and observed maxima use identical matched hours. Colours identify stations; the dashed line is 1:1. Read alongside the residual-by-modelled-wind plot.",
}


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def _gapped(x, y):
    order = np.argsort(x)
    x, y = np.asarray(x)[order], np.asarray(y)[order]
    gaps = np.flatnonzero(np.diff(x) > 1.6) + 1
    return np.insert(x, gaps, np.nan), np.insert(y, gaps, np.nan)


def _station_style(case):
    ids = sorted(case.hourly.station_id.unique())
    colours = dict(zip(ids, plt.colormaps["turbo"](np.linspace(0.03, 0.97, len(ids)))))
    metadata = case.stations.set_index("station_id")
    labels = {station: f"{metadata.loc[station, 'icao']} · {station}" for station in ids}
    return colours, labels


def _legend(fig, colours, labels):
    fig.legend([Line2D([], [], color=colours[s], marker="o", lw=1, markersize=4) for s in colours],
               [labels[s] for s in colours], loc="outside lower center", ncol=4, fontsize=5.5, frameon=False)


def _full_event_station_curves(case, heights=None):
    """Replay saved wind settings for the individual station-event figures."""

    settings = CalibrationSettings(**case.summary["settings"])
    tracks = TrackSet.read_parquet(
        case.summary["inputs"]["tracks"], source="ibtracs",
        wind_level=case.summary.get("input_wind_level", "surface"),
        wind_speed_reference=case.summary.get("input_wind_speed_reference", "earth_relative"),
    )
    matched = case.at_height(case.hourly)
    tracks = tracks._with_tracks(tracks.tracks.loc[tracks.tracks.track_id.isin(matched.event_id.unique())])
    model = StationWindModel.from_trackset(tracks, case.stations, settings)
    heights = [case.diagnostic_height] if heights is None else np.unique(heights)
    station_indices = {station: index for index, station in enumerate(case.stations.station_id)}
    curves = {key: [] for key in matched.groupby(PAIR, sort=False).groups}
    for height in heights:
        winds = model.vectors(float(height))
        for (event, station), frames in curves.items():
            track = model.tracks[event]
            index = station_indices[station]
            frames.append(pd.DataFrame({
                "time_utc": track.time_utc.to_numpy(), "height_m": height,
                "modelled_speed_ms": np.hypot(winds[event][:, 0, index], winds[event][:, 1, index]),
            }))
    names = {}
    for event, track in model.tracks.items():
        values = track.get("name", pd.Series(dtype=str)).dropna().astype(str).str.strip()
        values = values.loc[~values.str.upper().isin(["", "NOT_NAMED", "NOT NAMED", "UNNAMED", "NONAME", "UNKNOWN", "NAN"])]
        names[event] = values.iloc[0] if len(values) else ""
    return {key: pd.concat(frames, ignore_index=True) for key, frames in curves.items()}, names


def _event_station_observations(case, hourly):
    """Load valid routine reports over the display window, without fit filters."""

    windows = hourly.groupby(PAIR, as_index=False).closest_approach_utc.first()
    windows["start"] = windows.closest_approach_utc + pd.Timedelta(hours=STATION_EVENT_WINDOW_HOURS[0])
    windows["end"] = windows.closest_approach_utc + pd.Timedelta(hours=STATION_EVENT_WINDOW_HOURS[1])
    requested = {}
    for window in windows.itertuples(index=False):
        for year in range(window.start.year, window.end.year + 1):
            requested.setdefault((window.station_id, year), []).append((window.start, window.end))
    cache = Path(case.summary["inputs"]["cache_dir"])

    def load(item):
        (station, year), intervals = item
        path = download(HOURLY_URL.format(year=year, station_id=station), cache / str(year) / f"{station}.csv")
        if path is None:
            return None
        reports = read_winds(path)
        keep = np.zeros(len(reports), dtype=bool)
        for start, end in intervals:
            keep |= reports.time_utc.between(start, end).to_numpy()
        return reports.loc[keep]

    with ThreadPoolExecutor(max_workers=4) as executor:
        tables = [table for table in executor.map(load, requested.items()) if table is not None]
    if not tables:
        return hourly.iloc[:0]
    return match_observations(windows, pd.concat(tables, ignore_index=True))


def station_event_plots(case, output):
    """Save one station-event PNG with the same fixed axes for every pair."""

    hourly = case.at_height(case.hourly)
    pairs = case.at_height(case.pairs).set_index(PAIR)
    observation_groups = dict(list(_event_station_observations(case, hourly).groupby(PAIR, sort=False)))
    fits = {
        response: estimate["height_m"] for response, estimate in case.summary["estimates"].items()
        if estimate["status"] == "ok"
    }
    heights = np.unique([*case.heights, *fits.values(), case.diagnostic_height])
    curves, storm_names = _full_event_station_curves(case, heights)
    height_colours = plt.colormaps["viridis"]
    height_norm = LogNorm(vmin=case.heights.min(), vmax=case.heights.max())
    groups = dict(list(hourly.groupby(PAIR, sort=False)))
    stations = case.stations.set_index("station_id")
    window = case.summary["settings"]["window_hours"]
    folder = output / "event_station_panels"
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / "index.csv"
    previous = pd.read_csv(index_path).filename.tolist() if index_path.exists() else []
    records, cards = [], []

    for key, data in groups.items():
        event, station = key
        data = data.sort_values("time_utc")
        display = curves[key]
        cpa = data.closest_approach_utc.iloc[0]
        row = pairs.loc[key]
        airport = stations.loc[station]
        country = airport.get("country")
        if pd.isna(country) or not str(country).strip():
            country = airport_country(airport.icao)
        airport_title = f"{country} · {airport['name']}"
        storm = f"{storm_names[event]} ({event})" if storm_names[event] else event
        observed = observation_groups.get(key, data.iloc[:0]).sort_values("time_utc")
        observed_x = (observed.time_utc - cpa).dt.total_seconds().to_numpy() / 3600

        fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
        ax.plot(*_gapped(observed_x, observed.observed_speed_ms), color="#333333",
                marker="o", markersize=3, lw=0.8, label="Observed", zorder=4)
        by_height = dict(list(display.groupby("height_m", sort=False)))
        for height in case.heights:
            curve = by_height[height]
            x = (curve.time_utc - cpa).dt.total_seconds().to_numpy() / 3600
            ax.plot(x, curve.modelled_speed_ms, color=height_colours(height_norm(height)),
                    alpha=0.5, lw=0.8)
        for response, colour, style in [("mean", BLUE, "-"), ("peak", ORANGE, "--")]:
            if response in fits:
                height = fits[response]
                curve = by_height[height]
                x = (curve.time_utc - cpa).dt.total_seconds().to_numpy() / 3600
                ax.plot(x, curve.modelled_speed_ms, color=colour, ls=style, alpha=0.5,
                        lw=2, zorder=3, label=f"Best {response} fit, h={height:,.1f} m")
        fig.colorbar(plt.cm.ScalarMappable(norm=height_norm, cmap=height_colours), ax=ax,
                     label="Candidate gradient height h [m]", fraction=0.05, pad=0.02)
        ax.axvspan(-window, window, color="#c8dbe8", alpha=0.28, zorder=-2)
        ax.axvline(0, color="#777777", lw=0.6, ls=":")
        ax.text(0.98, 0.97, f"Log ratios at h={case.diagnostic_height:,.0f} m:\n"
                f"mean {row['mean']:+.2f}; peak {row.peak:+.2f}\nn={int(row.hours)} calibration obs",
                transform=ax.transAxes, va="top", ha="right", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
        ax.set(xlabel="Hours from closest approach", ylabel="Wind speed [m/s]",
               xlim=STATION_EVENT_WINDOW_HOURS, ylim=(0, 30))
        ax.set_title(f"{storm}\n{fill(airport_title, width=60)} · {airport.icao} ({station})",
                     fontsize=10, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.tick_params(axis="both", labelsize=8)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        fig.suptitle(f"surf_to_grad={case.summary['settings']['surf_to_grad']:g}; {case.diagnostic_label}\n"
                     f"CPA {cpa:%Y-%m-%d %H:%M UTC}; distance {data.closest_distance_km.iloc[0]:.0f} km", fontsize=9)
        filename = f"{quote(str(event), safe='')}__{quote(str(station), safe='')}.png"
        fig.savefig(folder / filename, dpi=180)
        plt.close(fig)
        records.append({"event_id": event, "storm_name": storm_names[event], "station_id": station,
                        "country": country, "airport_name": airport["name"], "icao": airport.icao, "filename": filename,
                        "height_m": case.diagnostic_height, "closest_approach_utc": cpa,
                        "mean_fit_height_m": fits.get("mean"), "peak_fit_height_m": fits.get("peak"),
                        "closest_distance_km": data.closest_distance_km.iloc[0],
                        "model_height_count": len(heights), "model_hours": display.time_utc.nunique(),
                        "model_start_utc": display.time_utc.min(), "model_end_utc": display.time_utc.max(),
                        "observations": len(observed), "observation_start_utc": observed.time_utc.min(),
                        "observation_end_utc": observed.time_utc.max(),
                        "hours": int(row.hours), "mean_log_ratio": row["mean"], "peak_log_ratio": row.peak})
        cards.append(f'<article><a href="{quote(filename)}"><h2>{escape(storm)} · {escape(airport_title)} ({escape(airport.icao)})</h2>'
                     f'<img src="{quote(filename)}" loading="lazy"></a></article>')
    index = pd.DataFrame(records)
    index.to_csv(index_path, index=False)
    for filename in set(previous) - set(index.filename):
        (folder / Path(filename).name).unlink(missing_ok=True)
    (folder / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>All station-event plots</title>'
        '<style>body{font:16px system-ui;margin:25px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}'
        'img{width:100%;height:auto}h2{font-size:16px}a{color:#222}article{border:1px solid #ddd;padding:10px}</style>'
        f'<h1>All {len(index)} station–event plots</h1><p>{escape(case.diagnostic_label)}. '
        'Every figure uses −30 to +30 hours and 0–30 m/s on shared model/observation axes. '
        '<a href="../plots.html">All diagnostics</a> · <a href="index.csv">Pair index</a></p><main>'
        + "\n".join(cards) + '</main>',
    )


def hourly_residuals(case, output):
    hourly = case.at_height(case.hourly)
    colours, labels = _station_style(case)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    for (_, station), group in hourly.groupby(PAIR):
        x = (group.time_utc - group.closest_approach_utc).dt.total_seconds().to_numpy() / 3600
        residual = np.log(group.modelled_speed_ms / group.observed_speed_ms)
        ax.plot(*_gapped(x, residual), color=colours[station], alpha=0.3, lw=0.7)
    ax.axhline(0, color="black", lw=0.9)
    ax.axvline(0, color="#777777", ls=":", lw=0.8)
    ax.set(xlabel="Hours from closest approach", ylabel="Hourly log(modelled / observed)",
           title=f"2 · Persistent offsets within event–station records\n{case.diagnostic_label}")
    _legend(fig, colours, labels)
    _save(fig, output, "02_hourly_residuals")


def mean_bias(case, baseline, output):
    fig, (ax, intervals) = plt.subplots(
        2, 1, figsize=FIGURE_SIZE, sharex=True, layout="constrained", gridspec_kw={"height_ratios": [4, 1]},
    )
    notes, interval_labels = [], []
    sources = [(case, ORANGE)] if baseline.path == case.path else [(baseline, BLUE), (case, ORANGE)]
    for source, colour in sources:
        prefix = f"{source.path.name}, " if len(sources) > 1 else ""
        for response, style in [("mean", "-"), ("peak", "--")]:
            data = source.scan.loc[(source.scan.response == response) & (source.scan.stage == "scan") & (source.scan.status == "ok")]
            x, y, se = data.height_m.to_numpy(), data.mean_log_bias.to_numpy(), data.se_mean_log_bias.to_numpy()
            ax.plot(x, y, color=colour, ls=style, lw=1.6, label=f"{prefix}{response}")
            ax.fill_between(x, y - se, y + se, color=colour, alpha=0.08)
            estimate = source.summary["estimates"][response]
            if estimate["status"] == "ok":
                height = estimate["height_m"]
                low, high = estimate["confidence_interval_95_m"]
                level = len(interval_labels)
                intervals.plot([low, high], [level, level], color=colour, lw=2)
                intervals.plot(height, level, marker="o", color=colour, markersize=4)
                interval_labels.append(f"{prefix}{response}")
                ax.scatter(height, 0, color=colour, marker="o", s=22, zorder=4)
                notes.append(f"{prefix}{response}: h*={height:,.0f} m; b={estimate['slope_per_log_height']:.3f}")
            else:
                notes.append(f"{prefix}{response}: {estimate['status']} (no fitted h)")
    ax.axhline(0, color="black", lw=0.8)
    for axis in (ax, intervals):
        axis.axvline(case.heights.max(), color="#999999", ls=":", lw=0.7)
        axis.set_xscale("log")
    ax.set(ylabel="Fitted mean log(modelled / observed)",
           title="3 · Mean bias and the zero-bias height\nBands: ±1 standard error; curves stop at the scan limit")
    ax.text(0.98, 0.98, "\n".join(notes), transform=ax.transAxes, ha="right", va="top", fontsize=7,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="#dddddd"))
    ax.legend(loc="center right", fontsize=7)
    intervals.set_yticks(range(len(interval_labels)), interval_labels, fontsize=7)
    intervals.set_ylim(-0.6, max(0.6, len(interval_labels) - 0.4))
    intervals.set(xlabel="Gradient height h [m] · log scale", ylabel="Approx.\n95% interval")
    if not interval_labels:
        intervals.text(0.5, 0.5, "No bracketed zero-bias heights", transform=intervals.transAxes, ha="center")
    _save(fig, output, "03_mean_bias")


def pair_cloud(case, baseline, output):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    pairs = case.pairs.loc[case.pairs.height_m.isin(case.heights)]
    for _, group in pairs.groupby(PAIR):
        group = group.sort_values("height_m")
        ax.plot(group.height_m, group["mean"], color="#777777", alpha=0.18, lw=0.5)
    sources = [(case, ORANGE)] if baseline.path == case.path else [(baseline, BLUE), (case, ORANGE)]
    for source, colour in sources:
        scan = source.scan.loc[(source.scan.response == "mean") & (source.scan.stage == "scan") & (source.scan.status == "ok")]
        label = "Mixed-model mean" if len(sources) == 1 else f"Mixed-model mean, {source.path.name}"
        ax.plot(scan.height_m, scan.mean_log_bias, color=colour, lw=2, label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set(xlabel="Gradient height h [m] · log scale", ylabel="Mean event–station log residual",
           title=f"4 · The cloud behind the mean-bias curve\nThin curves: {case.summary['event_station_pairs']} pairs; equal-weight hours")
    ax.legend(fontsize=8)
    _save(fig, output, "04_pair_cloud")


def stability(root, output, baseline):
    data = pd.read_csv(root / "stability.csv")
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE, layout="constrained")
    dimensions = [("max_distance_km", "Closest-approach cutoff [km]"), ("window_hours", "CPA window half-width [h]"),
                  ("minimum_observations", "Minimum paired observations"), ("loss", "Hourly collapse loss")]
    for ax, (dimension, label) in zip(axes.flat, dimensions):
        selected = data.loc[data.dimension == dimension]
        values = selected.value.drop_duplicates().tolist()
        upper = max(selected.scan_max_m.max() * 1.8, selected.upper_m.max() * 1.2)
        lower = min(selected.scan_min_m.min() / 1.8, selected.lower_m.min() / 1.2)
        ax.axhspan(selected.scan_min_m.iloc[0], selected.scan_max_m.iloc[0], color="#eeeeee", zorder=-2)
        for response, offset, colour in [("mean", -0.07, ORANGE), ("peak", 0.07, BLUE)]:
            group = selected.loc[selected.response == response]
            for row in group.itertuples():
                x = values.index(row.value) + offset
                if row.status == "ok":
                    ax.errorbar(x, row.height_m, yerr=[[row.height_m - row.lower_m], [row.upper_m - row.height_m]],
                                fmt="o", color=colour, capsize=3, markersize=5)
                elif row.status == "unbracketed":
                    above = row.boundary_m == row.scan_max_m
                    ax.scatter(x, row.boundary_m, marker="^" if above else "v", s=75, facecolors="none", edgecolors=colour)
                else:
                    ax.scatter(x, row.boundary_m, marker="x", s=50, color=colour)
                    ax.annotate(row.status, (x, row.boundary_m), xytext=(0, 10), textcoords="offset points", fontsize=6)
        ax.set_xticks(range(len(values)), values)
        ax.set_yscale("log")
        ax.set_ylim(lower, upper)
        ax.set(xlabel=label, ylabel="Zero-bias height [m] · log scale")
        pairs = selected.drop_duplicates("value").set_index("value").pairs
        ax.set_title("Pairs: " + ", ".join(f"{value}: {int(pairs[value])}" for value in values), fontsize=9)
    fig.legend([Line2D([], [], color=ORANGE, marker="o"), Line2D([], [], color=BLUE, marker="o"),
                Line2D([], [], color="#555555", marker="^", markerfacecolor="none", linestyle="none"),
                Line2D([], [], color="#555555", marker="x", linestyle="none")],
               ["Mean of hourly log ratios", "Matched peaks", "No zero crossing in scan", "Failed / ambiguous fit"],
               loc="outside lower center", ncol=2, frameon=False)
    settings = baseline.summary["settings"]
    fig.suptitle(f"5 · Sensitivity to analysis choices\n"
                 f"Baseline: {settings['max_distance_km']:g} km, ±{settings['window_hours']:g} h, "
                 f"n≥{settings['minimum_observations']}; surf_to_grad={settings['surf_to_grad']:g}", fontsize=10)
    _save(fig, output, "05_stability")


def caterpillars(case, output):
    pairs = case.at_height(case.pairs)
    fit = fit_bias(pairs, case.primary_response)
    effects = random_effects(pairs, fit, case.primary_response)
    effects.assign(height_m=case.diagnostic_height, response=case.primary_response).to_csv(
        output / "random_effects.csv", index=False,
    )
    labels = case.stations.set_index("station_id").icao.to_dict()
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, layout="constrained")
    for ax, kind in zip(axes, ("event", "station")):
        group = effects.loc[effects.kind == kind].sort_values("effect")
        y = np.arange(len(group))
        ax.hlines(y, group.lower, group.upper, color="#777777", lw=0.8)
        ax.scatter(group.effect, y, s=14 + 65 * group.pairs / group.pairs.max(), color=BLUE, edgecolors="white", linewidths=0.4, zorder=3)
        names = [f"{labels.get(level, level)}  ·  {level}" if kind == "station" else level for level in group.level]
        ax.set_yticks(y, [f"{name}  [n={count}]" for name, count in zip(names, group.pairs)], fontsize=4.5 if kind == "event" else 6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(xlabel="Predicted effect [log wind ratio]", title=f"{kind.capitalize()} effects · n = contributing pairs")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"7 · Shrinkage and persistent event / station offsets\n{case.diagnostic_label}; fitted mean log bias = {fit['mean_log_bias']:+.3f}", fontsize=10)
    _save(fig, output, "07_random_effects")


def residual_matrix(case, output):
    """Plot the collapsed responses as compact, labelled station-by-event cells."""

    pairs = case.at_height(case.pairs)
    stations = case.stations.set_index("station_id").loc[pairs.station_id.unique()].copy()
    countries = stations.get("country", pd.Series(index=stations.index, dtype=str))
    stations["country"] = countries.replace("", np.nan).fillna(stations.icao.map(airport_country))
    stations = stations.sort_values(
        ["country", "lat", "lon"], ascending=[True, False, True],
    )
    tracks = TrackSet.read_parquet(case.summary["inputs"]["tracks"], source="ibtracs").tracks
    tracks = tracks.loc[tracks.track_id.isin(pairs.event_id.unique())]
    starts = tracks.groupby("track_id").time_utc.min().sort_values()
    matrix = pairs.pivot(index="station_id", columns="event_id", values=case.primary_response).reindex(
        index=stations.index, columns=starts.index,
    )
    matrix.columns.name = "event_id"
    matrix.to_csv(output / "08_residual_matrix.csv", index_label="station_id")

    station_labels = []
    duplicate_icao = stations.icao.duplicated(keep=False)
    for station_id, row in stations.iterrows():
        suffix = f" ({station_id})" if duplicate_icao.loc[station_id] else ""
        station_labels.append(f"{row.icao} · {row['name']}{suffix}")
    event_labels = []
    for event in matrix.columns:
        names = tracks.loc[tracks.track_id == event].get("name", pd.Series(dtype=str)).dropna().astype(str).str.strip()
        names = names.loc[~names.str.upper().isin(["", "NOT_NAMED", "NOT NAMED", "UNNAMED", "NONAME", "UNKNOWN", "NAN"])]
        name = names.iloc[0] if len(names) else "Unnamed"
        event_labels.append(f"{name} {starts[event].year}\n{event}")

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
                        for label in stations.country.unique()) / 72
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
    for country, group in stations.groupby("country", sort=False):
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
    colourbar.set_label("Collapsed log(modelled / observed)", fontsize=8)
    colourbar.ax.tick_params(labelsize=7)
    fig.suptitle(f"8 · Station–event residual matrix · {case.primary_response} response\n{case.diagnostic_label}",
                 x=(left + width / 2) / fig_width, y=1 - 0.08 / fig_height, fontsize=10)
    fig.text(left / fig_width, 0.14 / fig_height,
             "Purple: underprediction · Red: overprediction · Blank: no retained pair · Values rounded to 1 decimal place",
             fontsize=7)
    _save(fig, output, "08_residual_matrix")


def binned_residuals(case, output):
    data = case.at_height(case.hourly)
    data["log_ratio"] = np.log(data.modelled_speed_ms / data.observed_speed_ms)
    # Split the upper decile so the rare highest-wind hours remain visible.
    quantiles = np.r_[np.arange(0, 1, 0.1), 0.95, 0.98, 1.0]
    edges = np.unique(np.quantile(data.modelled_speed_ms, quantiles))
    data["bin"] = pd.cut(data.modelled_speed_ms, edges, include_lowest=True, labels=False)
    pairs = data.groupby(["bin", *PAIR]).agg(log_ratio=("log_ratio", "mean"), wind=("modelled_speed_ms", "mean")).reset_index()
    event_ids = sorted(pairs.event_id.unique())
    counts = pd.crosstab(pairs.event_id, pairs.bin).reindex(event_ids, fill_value=0)
    sums = pairs.pivot_table(index="event_id", columns="bin", values="log_ratio", aggfunc="sum", fill_value=0).reindex(event_ids, fill_value=0)
    rng = np.random.default_rng(20261202)
    multiplicity = rng.multinomial(len(event_ids), np.full(len(event_ids), 1 / len(event_ids)), size=500)
    denominator = multiplicity @ counts.to_numpy()
    bootstrap = np.divide(multiplicity @ sums.to_numpy(), denominator,
                          out=np.full(denominator.shape, np.nan), where=denominator > 0)
    summary = pairs.groupby("bin").agg(modelled_speed_ms=("wind", "mean"), mean_log_ratio=("log_ratio", "mean"),
                                       pairs=("log_ratio", "size"), events=("event_id", "nunique"))
    summary["lower"], summary["upper"] = np.nanquantile(bootstrap, [0.025, 0.975], axis=0)
    summary.assign(height_m=case.diagnostic_height).to_csv(output / "residual_wind_bins.csv")
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    ax.vlines(summary.modelled_speed_ms, summary.lower, summary.upper, color="black", lw=1.3)
    ax.plot(summary.modelled_speed_ms, summary.mean_log_ratio, color="black", marker="o", lw=1.8, label="Mean of event–station bin means")
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 4, 5, 6, 8)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="Modelled wind [m/s] · log scale", ylabel="Log(modelled / observed)",
           title=f"9 · Does the bias depend on wind speed?\n{case.diagnostic_label}")
    ax.legend(loc="upper right", fontsize=9)
    fig.supxlabel("95% intervals: 500 event-cluster bootstrap draws; stations held fixed", fontsize=8)
    _save(fig, output, "09_residual_by_wind")


def event_peaks(case, output):
    pairs = case.at_height(case.pairs)
    colours, labels = _station_style(case)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    for station, group in pairs.groupby("station_id"):
        ax.scatter(group.modelled_peak_ms, group.observed_peak_ms, color=colours[station], s=30, alpha=0.8, edgecolors="white", linewidths=0.35)
    low = min(pairs.modelled_peak_ms.min(), pairs.observed_peak_ms.min()) * 0.8
    high = max(pairs.modelled_peak_ms.max(), pairs.observed_peak_ms.max()) * 1.2
    ax.plot([low, high], [low, high], color="black", ls="--", lw=1)
    ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high),
           xlabel="Modelled event peak [m/s]", ylabel="Observed event peak [m/s]",
           title=f"10 · Event peaks over identical matched hours\n{case.diagnostic_label}")
    ax.set_aspect("equal", adjustable="box")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_minor_formatter(NullFormatter())
    _legend(fig, colours, labels)
    _save(fig, output, "10_event_peaks")


def make_plots(directory: str | Path, *, case_dir=None, output_dir=None, plot_types=None, station_events=False):
    root = Path(directory)
    default_plots = () if station_events else (2, 3, 4, 5, 7, 8, 9, 10)
    selected = set(plot_types if plot_types is not None else default_plots)
    if 5 in selected and not (root / "stability.csv").exists():
        raise ValueError("Generate the stability experiments first with --run-sensitivity")
    output = Path(output_dir) if output_dir is not None else root
    output.mkdir(parents=True, exist_ok=True)
    baseline = CalibrationCase.open(root)
    case = baseline if case_dir is None else CalibrationCase.open(case_dir)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.17,
                         "axes.titlepad": 7, "savefig.facecolor": "white"})
    if station_events or plot_types is None:
        station_event_plots(case, output)
    plotters = {
        2: lambda: hourly_residuals(case, output),
        3: lambda: mean_bias(case, baseline, output),
        4: lambda: pair_cloud(case, baseline, output),
        5: lambda: stability(root, output, baseline),
        7: lambda: caterpillars(case, output),
        8: lambda: residual_matrix(case, output),
        9: lambda: binned_residuals(case, output),
        10: lambda: event_peaks(case, output),
    }
    for number in sorted(selected):
        plotters[number]()
    sections = "\n".join(
        f'<section><h2>{escape(name.replace("_", " "))}</h2><p>{escape(caption)}</p>'
        f'<a href="{name}.pdf">PDF</a> · <a href="{name}.png">PNG</a>'
        + (f'<br><div class="matrix-scroll"><img src="{name}.png"></div></section>' if name.startswith("08_")
           else f'<br><img src="{name}.png"></section>')
        for name, caption in CAPTIONS.items()
        if (output / f"{name}.png").exists() and (output / f"{name}.pdf").exists()
    )
    rows = []
    sources = (baseline, case) if baseline.path != case.path else (case,)
    for source in sources:
        curve = source.scan.loc[(source.scan.response == "mean") & (source.scan.stage == "scan")]
        bias = curve.loc[curve.height_m == source.heights.max(), "mean_log_bias"].iloc[0]
        heights = []
        for response in ("mean", "peak"):
            estimate = source.summary["estimates"][response]
            heights.append(f"{estimate['height_m']:,.0f} m" if estimate["status"] == "ok" else escape(estimate["status"]))
        rows.append(f'<tr><td>{escape(source.path.name)}</td><td>{heights[0]}</td>'
                    f'<td>{100 * np.expm1(bias):+.1f}%</td><td>{heights[1]}</td></tr>')
    comparison = ('<table><tr><th>Case</th><th>Hourly-mean height</th><th>Mean bias at upper scan height</th>'
                  '<th>Peak height</th></tr>' + ''.join(rows) + '</table>'
                  '<p>All paired hours count equally within each station–event. '
                  'Both responses use identical matched hours. Standard figures are 9 × 6 inches; '
                  'the residual matrix expands to keep its cells small and square.</p>')
    panels_link = ('<p><a href="event_station_panels/index.html">All individual station–event plots</a>'
                   ' · Common axes: −30 to +30 hours; 0–30 m/s.</p>'
                   if (output / "event_station_panels/index.html").exists() else "")
    settings = case.summary["settings"]
    (output / "plots.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Airport calibration diagnostics</title>'
        '<style>body{font:16px system-ui;max-width:960px;margin:35px auto;padding:0 20px;color:#222}'
        'section{border-top:1px solid #ddd;margin-top:35px}img{width:100%;height:auto}p{line-height:1.5}'
        '.matrix-scroll{overflow-x:auto}.matrix-scroll img{width:auto;max-width:none}'
        'table{border-collapse:collapse}td,th{padding:10px 18px;border:1px solid #ddd;text-align:left}</style>'
        f'<h1>Airport calibration diagnostics</h1><p>{escape(case.diagnostic_label)}. '
        f'surf_to_grad={settings["surf_to_grad"]:g}; closest approach ≤{settings["max_distance_km"]:g} km; '
        f'window ±{settings["window_hours"]:g} h; at least {settings["minimum_observations"]} paired observations.</p>'
        + comparison + panels_link + sections,
    )
