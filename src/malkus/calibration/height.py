"""Fit an effective gradient height using matched event-station wind records."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import logging
import multiprocessing as mp
import warnings

import numpy as np
import pandas as pd
import pyproj

from malkus.hazard.fields import _iter_surface_vectors
from malkus.hazard.grid.grid import PointCloud, RegularGrid
from malkus.tracks.intensity import SAFFIR_SIMPSON_MIN_WIND_MS
from malkus.tracks.source import WindSpeedReference
from malkus.tracks.trackset import TrackSet
from malkus.wind.downscale.roughness import power_law_scale_factors
from malkus.wind.evaluate import evaluate_at_points
from malkus.wind.interpolate import derive_track_motion, interpolate_track
from malkus.wind.levels import WindLevel

from .settings import CalibrationSettings


logger = logging.getLogger(__name__)
PAIR = ["event_id", "station_id"]
RESPONSES = ("mean", "peak")


def station_roughness(stations: pd.DataFrame, grid: RegularGrid, roughness: np.ndarray) -> pd.DataFrame:
    """Assign the containing production cell's averaged roughness to each point."""

    west, south, _, _ = grid.bbox
    lat_index = np.clip(np.floor((stations.lat - south) / grid.resolution).astype(int), 0, grid.nlat - 1)
    lon_index = np.clip(np.floor((stations.lon - west) / grid.resolution).astype(int), 0, grid.nlon - 1)
    return stations.assign(
        roughness_length_m=roughness[lat_index, lon_index],
        grid_lat=grid.lats[lat_index], grid_lon=grid.lons[lon_index],
    ).reset_index(drop=True)


def _seconds(times) -> np.ndarray:
    # Explicit units avoid mixing pandas microsecond and nanosecond datetimes.
    return pd.DatetimeIndex(times).as_unit("ns").asi8 / 1e9


@dataclass
class StationWindModel:
    """Hourly tracks and fixed airport exposure, re-evaluated for each height."""

    tracks: dict[str, pd.DataFrame]
    stations: pd.DataFrame
    wind_level: WindLevel
    wind_speed_reference: WindSpeedReference
    settings: CalibrationSettings = CalibrationSettings()

    @classmethod
    def from_trackset(cls, trackset: TrackSet, stations: pd.DataFrame, settings=CalibrationSettings()):
        tracks = {
            event_id: derive_track_motion(interpolate_track(track, "1h"))
            for event_id, track in trackset.iter_tracks()
        }
        return cls(tracks, stations, trackset.wind_level, trackset.require_wind_speed_reference(), settings)

    def vectors(self, height_m: float, event_ids=None) -> dict[str, np.ndarray]:
        """Return (time, component, station) surface vectors at exact coordinates."""

        points = PointCloud(self.stations.lat.to_numpy(), self.stations.lon.to_numpy())
        factors = power_law_scale_factors(
            self.stations.roughness_length_m.to_numpy(), self.settings.surface_height_m, height_m,
        ).astype(np.float32)
        evaluator = partial(
            evaluate_at_points, wind_level=self.wind_level,
            wind_speed_reference=self.wind_speed_reference,
            surf_to_grad=self.settings.surf_to_grad, return_components=True,
        )
        return {
            event_id: np.stack(list(_iter_surface_vectors(
                self.tracks[event_id], points, evaluator, factors, self.settings.evaluation_radius_m,
            )))
            for event_id in (self.tracks if event_ids is None else event_ids)
        }

    def windows(self) -> pd.DataFrame:
        """Select nearby passages by track geometry and optional intensity at CPA."""

        geod = pyproj.Geod(ellps="WGS84")
        width = pd.Timedelta(hours=self.settings.window_hours)
        category = self.settings.min_storm_category
        min_vmax_ms = None if category is None else SAFFIR_SIMPSON_MIN_WIND_MS[category]
        excluded = 0
        rows = []
        for event_id, track in self.tracks.items():
            times = pd.DatetimeIndex(track.time_utc)
            vmax = track.max_wind_speed_ms.to_numpy()
            for station in self.stations.itertuples(index=False):
                _, _, distance = geod.inv(
                    track.lon.to_numpy(), track.lat.to_numpy(),
                    np.full(len(track), station.lon), np.full(len(track), station.lat),
                )
                closest_index = np.argmin(distance)
                closest_distance_km = distance[closest_index] / 1000
                if closest_distance_km > self.settings.max_distance_km:
                    continue
                closest = times[closest_index]
                start = max(closest - width, times[0], station.begin)
                end = min(closest + width, times[-1], station.end + pd.Timedelta(days=1))
                inside = (times >= start) & (times <= end)
                if inside.any():
                    cpa_vmax_ms = vmax[closest_index]
                    if min_vmax_ms is not None and (not np.isfinite(cpa_vmax_ms) or cpa_vmax_ms < min_vmax_ms):
                        excluded += 1
                        continue
                    rows.append((event_id, station.station_id, closest, closest_distance_km, cpa_vmax_ms, start, end))
        if min_vmax_ms is not None:
            logger.info("Minimum storm category %d at closest approach excluded %d otherwise eligible pairs",
                        category, excluded)
        return pd.DataFrame(rows, columns=[
            *PAIR, "closest_approach_utc", "closest_distance_km", "closest_approach_vmax_ms", "start", "end",
        ])

    def sample(self, vectors: dict[str, np.ndarray], samples: pd.DataFrame) -> np.ndarray:
        """Interpolate hourly components to report times, then form magnitudes."""

        positions = dict(zip(self.stations.station_id, range(len(self.stations))))
        result = np.full(len(samples), np.nan)
        for (event_id, station_id), group in samples.groupby(PAIR, sort=False):
            source_times = _seconds(self.tracks[event_id].time_utc)
            target_times = _seconds(group.time_utc)
            index = positions[station_id]
            components = [
                np.interp(target_times, source_times, vectors[event_id][:, component, index], left=np.nan, right=np.nan)
                for component in (0, 1)
            ]
            speed = np.hypot(*components)
            # Failed hourly evaluations must not become plausible winds through
            # interpolation. Remove reports whose interpolation uses a zero field.
            available = np.hypot(vectors[event_id][:, 0, index], vectors[event_id][:, 1, index]) > 0
            valid = np.interp(target_times, source_times, available.astype(float), left=0, right=0) == 1
            result[group.index] = np.where(valid, speed, np.nan)
        return result


def match_observations(windows: pd.DataFrame, observations: pd.DataFrame) -> pd.DataFrame:
    """Match existing reports without interpolating observations or filling gaps."""

    matched = observations.merge(windows, on="station_id")
    matched = matched.loc[matched.time_utc.between(matched.start, matched.end)].copy().reset_index(drop=True)
    return matched.drop(columns=["start", "end"])


def common_sample(samples: pd.DataFrame, modelled: np.ndarray, settings: CalibrationSettings):
    """Use the same positive, available hours and event-stations at every height."""

    valid = (
        samples.observed_speed_ms.ge(settings.observation_floor_ms).to_numpy()
        & np.isfinite(modelled).all(axis=0) & (modelled > 0).all(axis=0)
    )
    candidates = samples.loc[valid]
    counts = candidates.groupby(PAIR).time_utc.transform("size")
    indices = candidates.index[counts >= settings.minimum_observations]
    return samples.loc[indices].reset_index(drop=True), modelled[:, indices]


def collapse_responses(hourly: pd.DataFrame, *, loss: str = "mean", huber_delta: float = 0.25) -> pd.DataFrame:
    """One equal-weight mean log residual and matched peak ratio per pair-height."""

    if loss not in ("mean", "huber"):
        raise ValueError("loss must be mean or huber")
    data = hourly.assign(log_ratio=np.log(hourly.modelled_speed_ms / hourly.observed_speed_ms))
    groups = data.groupby(["height_m", *PAIR], sort=False)
    pairs = groups.agg(
        hours=("time_utc", "size"), mean=("log_ratio", "mean"),
        modelled_peak_ms=("modelled_speed_ms", "max"), observed_peak_ms=("observed_speed_ms", "max"),
    )
    if loss == "huber":
        pairs["mean"] = groups.log_ratio.apply(lambda values: _huber_location(values.to_numpy(), huber_delta))
    pairs["peak"] = np.log(pairs.modelled_peak_ms / pairs.observed_peak_ms)
    return pairs.reset_index()


def _huber_location(values: np.ndarray, delta: float) -> float:
    """Solve the Huber score in log-speed units by bisection."""

    low, high = values.min(), values.max()
    for _ in range(45):
        middle = (low + high) / 2
        if np.clip(values - middle, -delta, delta).sum() > 0:
            low = middle
        else:
            high = middle
    return float((low + high) / 2)


def random_effects(pairs: pd.DataFrame, fit: dict, response: str = "mean") -> pd.DataFrame:
    """BLUPs and prediction-error intervals, with variance components fixed.

    The interval calculation includes estimation of the fixed intercept, but
    does not include uncertainty in the estimated variance components.
    """

    if fit["status"] != "ok":
        raise ValueError("Random effects require a converged fit")
    events, event_index = np.unique(pairs.event_id.astype(str), return_inverse=True)
    stations, station_index = np.unique(pairs.station_id.astype(str), return_inverse=True)
    design = np.column_stack([np.eye(len(events))[event_index], np.eye(len(stations))[station_index]])
    variance = np.r_[np.full(len(events), fit["sigma_event"] ** 2),
                     np.full(len(stations), fit["sigma_station"] ** 2)]
    weighted = design * variance
    covariance = weighted @ design.T + np.eye(len(pairs)) * fit["sigma_local"] ** 2
    inverse = np.linalg.solve(covariance, np.column_stack([weighted, np.ones(len(pairs)), pairs[response]]))
    precision_one = inverse[:, -2]
    mean = inverse[:, -1].sum() / precision_one.sum()
    effect = weighted.T @ (inverse[:, -1] - mean * precision_one)
    error_variance = (variance - (weighted * inverse[:, :len(variance)]).sum(axis=0)
                      + (weighted.T @ precision_one) ** 2 / precision_one.sum())
    se = np.sqrt(np.maximum(error_variance, 0))
    result = pd.DataFrame({
        "kind": ["event"] * len(events) + ["station"] * len(stations),
        "level": np.r_[events, stations], "effect": effect, "standard_error": se,
        "lower": effect - 1.96 * se, "upper": effect + 1.96 * se,
        "pairs": design.sum(axis=0).astype(int),
    })
    return result


def fit_bias(pairs: pd.DataFrame, response: str) -> dict:
    """REML intercept with crossed event/station random intercepts, not nesting."""

    from statsmodels.regression.mixed_linear_model import MixedLM

    # If each event occurs once, its variance cannot be separated from local
    # error. Test independence of the three covariance components after REML's
    # intercept projection, rather than silently fitting a simpler model.
    count = len(pairs)
    if count < 4:
        return {"status": "unidentifiable", "error": "Fewer than four event-station pairs"}
    event = pairs.event_id.to_numpy()
    station = pairs.station_id.to_numpy()
    components = [event[:, None] == event, station[:, None] == station, np.eye(count)]
    design = np.column_stack([
        (component - component.mean(axis=0) - component.mean(axis=1)[:, None] + component.mean()).ravel()
        for component in components
    ])
    if np.linalg.matrix_rank(design) < 3:
        return {"status": "unidentifiable", "error": "Event, station and local variances cannot be separated"}
    try:
        model = MixedLM.from_formula(
            f"{response} ~ 1", groups=np.ones(count), re_formula="0",
            vc_formula={"event": "0 + C(event_id)", "station": "0 + C(station_id)"}, data=pairs,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = model.fit(reml=True, method=["lbfgs", "powell"], disp=False)
        if not fit.converged or not np.isfinite(fit.bse_fe.iloc[0]):
            return {"status": "fit_failed", "error": "No converged fit with a finite intercept standard error"}
        variances = dict(zip(model.exog_vc.names, fit.vcomp))
        return {
            "status": "ok", "mean_log_bias": float(fit.fe_params.iloc[0]),
            "se_mean_log_bias": float(fit.bse_fe.iloc[0]),
            "sigma_event": float(np.sqrt(variances["event"])),
            "sigma_station": float(np.sqrt(variances["station"])),
            "sigma_local": float(np.sqrt(fit.scale)),
            "warnings": "; ".join(dict.fromkeys(str(w.message) for w in caught)),
        }
    except (ValueError, np.linalg.LinAlgError) as error:
        return {"status": "fit_failed", "error": str(error)}


def zero_bias_height(scan: pd.DataFrame) -> dict:
    """Interpolate a unique zero crossing in log height; never extrapolate."""

    if scan.empty or not scan.status.eq("ok").all():
        return {"status": "fit_failed", "error": "The full height scan needs identifiable, converged fits"}
    scan = scan.sort_values("height_m")
    x = np.log(scan.height_m.to_numpy())
    y = scan.mean_log_bias.to_numpy()
    exact = np.flatnonzero(y == 0)
    brackets = np.flatnonzero(y[:-1] * y[1:] < 0)
    if len(exact) + len(brackets) != 1:
        return {"status": "unbracketed" if len(exact) + len(brackets) == 0 else "ambiguous",
                "error": "The scanned range does not contain a unique zero of mean log bias"}
    index = int(brackets[0]) if len(brackets) else min(int(exact[0]), len(x) - 2)
    slope = (y[index + 1] - y[index]) / (x[index + 1] - x[index])
    if slope == 0:
        return {"status": "unidentifiable", "error": "Mean bias is insensitive to height"}
    root = x[index] - y[index] / slope
    standard_error = np.interp(root, x, scan.se_mean_log_bias) / abs(slope)
    return {
        "status": "ok", "height_m": float(np.exp(root)), "slope_per_log_height": float(slope),
        "se_log_height": float(standard_error),
        "confidence_interval_95_m": np.exp(root + np.array([-1, 1]) * 1.96 * standard_error).tolist(),
    }


def _predict_height(height, *, model, samples, event_ids):
    return model.sample(model.vectors(height, event_ids), samples)


def calibrate(model: StationWindModel, samples: pd.DataFrame, heights: np.ndarray,
              *, primary_response: str = "mean", max_cpus: int = 1):
    """Scan heights, fix a common sample, fit both responses, and verify roots."""

    if max_cpus < 1:
        raise ValueError("max_cpus must be at least one")
    samples = samples.reset_index(drop=True)
    predict_height = partial(_predict_height, model=model, samples=samples, event_ids=samples.event_id.unique())
    workers = min(max_cpus, len(heights))
    if workers > 1:
        logger.info("Evaluating %d candidate heights using %d worker processes", len(heights), workers)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
            predictions = list(executor.map(predict_height, heights))
    else:
        predictions = []
        for height in heights:
            logger.info("Evaluating h=%.3f m at airport locations", height)
            predictions.append(predict_height(height))
    return fit_calibration(
        samples, heights, np.asarray(predictions), model.settings,
        primary_response=primary_response,
        predict=lambda height, sample: model.sample(model.vectors(height, sample.event_id.unique()), sample),
    )


def fit_calibration(samples, heights, predictions, settings, *, predict=None, primary_response="mean",
                    loss="mean", huber_delta=0.25):
    """Fit cached candidate winds; optional prediction verifies interpolated roots."""

    if primary_response not in RESPONSES:
        raise ValueError(f"primary_response must be one of {RESPONSES}")
    samples = samples.reset_index(drop=True)
    samples, predictions = common_sample(samples, predictions, settings)
    if samples.empty:
        raise ValueError("No event-station pairs have enough valid paired observations")
    hourly = pd.concat([
        samples.assign(height_m=height, modelled_speed_ms=prediction)
        for height, prediction in zip(heights, predictions)
    ], ignore_index=True)
    pairs = collapse_responses(hourly, loss=loss, huber_delta=huber_delta)
    scan = pd.DataFrame([
        {"height_m": float(height), "response": response, "stage": "scan", **fit_bias(group, response)}
        for height, group in pairs.groupby("height_m", sort=True) for response in RESPONSES
    ])
    estimates = {}
    for response in RESPONSES:
        estimate = zero_bias_height(scan.loc[scan.response == response])
        if estimate["status"] == "ok" and predict is not None:
            height = estimate["height_m"]
            prediction = predict(height, samples)
            if not np.isfinite(prediction).all() or (prediction <= 0).any():
                estimate = {"status": "verification_failed", "error": "Root evaluation invalid on the fixed sample"}
            else:
                verification = samples.assign(height_m=height, modelled_speed_ms=prediction)
                collapsed = collapse_responses(verification, loss=loss, huber_delta=huber_delta)
                fit = fit_bias(collapsed, response)
                estimate["verification"] = fit
                if fit["status"] != "ok":
                    estimate["status"] = "verification_failed"
                else:
                    se = fit["se_mean_log_bias"] / abs(estimate["slope_per_log_height"])
                    estimate["se_log_height"] = float(se)
                    estimate["confidence_interval_95_m"] = (height * np.exp(np.array([-1, 1]) * 1.96 * se)).tolist()
                hourly = pd.concat([hourly, verification], ignore_index=True)
                pairs = pd.concat([pairs, collapsed], ignore_index=True)
                scan = pd.concat([scan, pd.DataFrame([{
                    "height_m": height, "response": response, "stage": "verification", **fit,
                }])], ignore_index=True)
        estimates[response] = estimate
    summary = {
        "status": estimates[primary_response]["status"], "primary_response": primary_response, "estimates": estimates,
        "matched_hours": len(samples), "event_station_pairs": len(samples[PAIR].drop_duplicates()),
        "events": int(samples.event_id.nunique()), "stations": int(samples.station_id.nunique()),
    }
    return hourly, pairs, scan, summary
