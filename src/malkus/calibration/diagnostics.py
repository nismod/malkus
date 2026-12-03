"""Saved calibration cases and sensitivity to distance, time and sample size."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from malkus.tracks.trackset import TrackSet
from .height import PAIR, StationWindModel, fit_calibration, match_observations
from .isd import load_observations
from .settings import CalibrationSettings


logger = logging.getLogger(__name__)
KEY = [*PAIR, "time_utc"]


@dataclass
class CalibrationCase:
    path: Path
    summary: dict
    hourly: pd.DataFrame
    pairs: pd.DataFrame
    scan: pd.DataFrame
    stations: pd.DataFrame

    @classmethod
    def open(cls, path: str | Path):
        path = Path(path)
        return cls(
            path, json.loads((path / "summary.json").read_text()),
            pd.read_parquet(path / "matched_hourly.parquet"),
            pd.read_parquet(path / "event_station.parquet"), pd.read_csv(path / "height_scan.csv"),
            pd.read_csv(path / "stations.csv", dtype={"station_id": str}, parse_dates=["begin", "end"]),
        )

    @property
    def heights(self):
        return np.asarray(self.summary["candidate_heights_m"])

    @property
    def primary_response(self):
        return self.summary.get("primary_response", "mean")

    @property
    def diagnostic_height(self):
        estimate = self.summary["estimates"][self.primary_response]
        return estimate["height_m"] if estimate["status"] == "ok" else float(self.heights.max())

    @property
    def diagnostic_label(self):
        fitted = self.summary["estimates"][self.primary_response]["status"] == "ok"
        suffix = f"{self.primary_response} fit" if fitted else f"upper scan bound; no {self.primary_response} solution"
        return f"h = {self.diagnostic_height:,.0f} m ({suffix})"

    def at_height(self, table: pd.DataFrame, height=None):
        height = self.diagnostic_height if height is None else height
        return table.loc[np.isclose(table.height_m, height, rtol=1e-10, atol=1e-10)].copy().reset_index(drop=True)


def cached_predictions(case: CalibrationCase):
    samples = case.at_height(case.hourly, case.heights[0]).drop(columns=["height_m", "modelled_speed_ms"])
    index = pd.MultiIndex.from_frame(samples[KEY])
    predictions = np.asarray([
        case.at_height(case.hourly, height).set_index(KEY).modelled_speed_ms.reindex(index).to_numpy()
        for height in case.heights
    ])
    return samples, predictions


def run_sensitivity(directory: str | Path) -> CalibrationCase:
    """Vary one selection rule at a time, plus an unweighted Huber loss check.

    A shared wind calculation covers the union of the distance/time windows.
    Each case fixes a common sample across candidate heights. The loss check
    reuses the baseline common hours.
    """

    baseline = CalibrationCase.open(directory)
    directory = baseline.path
    settings = CalibrationSettings(**baseline.summary["settings"])
    tracks = TrackSet.read_parquet(baseline.summary["inputs"]["tracks"], source="ibtracs")
    model = StationWindModel.from_trackset(tracks, baseline.stations, settings)
    samples, predictions = cached_predictions(baseline)
    records = []

    def record(case, dimension, value):
        for response, estimate in case.summary["estimates"].items():
            curve = case.scan.loc[(case.scan.response == response) & (case.scan.stage == "scan")].sort_values("height_m")
            successful = curve.loc[curve.status == "ok"]
            bound = case.heights.max()
            if len(successful) > 1 and abs(successful.mean_log_bias.iloc[0]) < abs(successful.mean_log_bias.iloc[-1]):
                bound = case.heights.min()
            interval = estimate.get("confidence_interval_95_m", [np.nan, np.nan])
            records.append({
                "dimension": dimension, "value": value, "response": response, "status": estimate["status"],
                "height_m": estimate.get("height_m", np.nan), "lower_m": interval[0], "upper_m": interval[1],
                "scan_min_m": float(case.heights.min()), "scan_max_m": float(case.heights.max()), "boundary_m": float(bound),
                "events": case.summary["events"], "stations": case.summary["stations"],
                "pairs": case.summary["event_station_pairs"], "hours": case.summary["matched_hours"],
                "case_path": str(case.path.resolve()),
            })

    def fit_case(name, data, winds, config, windows, loss="mean"):
        path = directory / "sensitivity" / name
        path.mkdir(parents=True, exist_ok=True)
        data = data.reset_index(drop=True)
        logger.info("Sensitivity case %s: %d available reports", name, len(data))
        hourly, pairs, scan, result = fit_calibration(
            data, baseline.heights, winds, config, primary_response=baseline.primary_response,
            predict=lambda height, sample: model.sample(model.vectors(height, sample.event_id.unique()), sample),
            loss=loss,
        )
        summary = {
            **baseline.summary, **result, "settings": asdict(config), "analysis_loss": loss,
            "huber_delta": 0.25 if loss == "huber" else None,
            "available_matched_reports": len(data), "parent_case": str(directory.resolve()),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "sampling_note": "Distance, window and minimum-count cases select their own samples; the loss check uses baseline hours",
        }
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        hourly.to_parquet(path / "matched_hourly.parquet", index=False)
        pairs.to_parquet(path / "event_station.parquet", index=False)
        scan.to_csv(path / "height_scan.csv", index=False)
        baseline.stations.to_csv(path / "stations.csv", index=False)
        windows.to_parquet(path / "windows.parquet", index=False)
        (path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        logger.info("%s: %s", name, result["estimates"][baseline.primary_response])
        return CalibrationCase(path, summary, hourly, pairs, scan, baseline.stations)

    original_windows = pd.read_parquet(directory / "windows.parquet")
    robust = fit_case("huber", samples, predictions, settings, original_windows, loss="huber")
    record(baseline, "loss", "Mean")
    record(robust, "loss", "Huber δ=0.25")

    broad = replace(model, settings=replace(
        settings, window_hours=max(36, settings.window_hours), max_distance_km=max(500, settings.max_distance_km),
    ))
    broad_windows = broad.windows()
    observations = load_observations(broad_windows, Path(baseline.summary["inputs"]["cache_dir"]))
    available = match_observations(broad_windows, observations)
    logger.info("Calculating shared candidate winds for the distance/time/sample-size checks")
    event_ids = available.event_id.unique()
    broad_predictions = np.asarray([
        broad.sample(broad.vectors(height, event_ids), available) for height in baseline.heights
    ])
    for dimension, values in (("max_distance_km", (100, 250, 500)),
                              ("window_hours", (12, 24, 36)), ("minimum_observations", (3, 6, 12))):
        for value in sorted(set(values) | {getattr(settings, dimension)}):
            if value == getattr(settings, dimension):
                case = baseline
            else:
                config = replace(settings, **{dimension: value})
                windows = replace(model, settings=config).windows()
                eligible = available.assign(sample_index=np.arange(len(available))).merge(windows[[*PAIR, "start", "end"]], on=PAIR)
                eligible = eligible.loc[eligible.time_utc.between(eligible.start, eligible.end)]
                indices = eligible.sample_index.to_numpy()
                case = fit_case(f"{dimension}-{value}", available.iloc[indices], broad_predictions[:, indices], config, windows)
            record(case, dimension, value)
    pd.DataFrame(records).to_csv(directory / "stability.csv", index=False)
    return baseline
