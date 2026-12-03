"""Shared defaults for airport wind calibration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationSettings:
    """Model and sample-selection settings, saved with each calibration run."""

    surface_height_m: float = 10.0
    max_distance_km: float = 200.0
    window_hours: float = 12.0
    minimum_observations: int = 3
    observation_floor_ms: float = 1.0
    surf_to_grad: float = 0.85
    evaluation_radius_m: float = 1_000_000
