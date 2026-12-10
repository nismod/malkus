"""Shared defaults for airport wind calibration."""

from dataclasses import dataclass

from malkus.tracks.intensity import SAFFIR_SIMPSON_MIN_WIND_KT
from malkus.wind.levels import DEFAULT_SURF_TO_GRAD, validate_surf_to_grad


@dataclass(frozen=True)
class CalibrationSettings:
    """Model and sample-selection settings, saved with each calibration run."""

    surface_height_m: float = 10.0
    max_distance_km: float = 200.0
    window_hours: float = 12.0
    minimum_observations: int = 3
    observation_floor_ms: float = 1.0
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD
    evaluation_radius_m: float = 1_000_000
    min_storm_category: int | None = None

    def __post_init__(self) -> None:
        validate_surf_to_grad(self.surf_to_grad)
        if self.min_storm_category is not None and self.min_storm_category not in SAFFIR_SIMPSON_MIN_WIND_KT:
            raise ValueError("min_storm_category must be between 0 and 5")
