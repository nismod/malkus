"""Parametric wind profiles."""

from collections.abc import Callable
from dataclasses import dataclass

import numba
import numpy as np

from .levels import WindLevel


@dataclass(frozen=True)
class WindProfile:
    """Callable radial profile whose input vmax and output share ``wind_level``.

    Wrap custom evaluators with ``WindProfile(function, WindLevel.SURFACE)``
    or ``WindLevel.GRADIENT``. Evaluators use the Holland keyword interface.
    """

    function: Callable[..., np.ndarray]
    wind_level: WindLevel
    name: str | None = None

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError("A wind profile evaluator must be callable")
        object.__setattr__(self, "wind_level", WindLevel(self.wind_level))
        if self.name is None:
            object.__setattr__(self, "name", getattr(self.function, "__name__", type(self.function).__name__))

    def __call__(
        self,
        r_m: np.ndarray,
        *,
        v_max_ms: float,
        r_max_m: float,
        min_pressure_pa: float,
        env_pressure_pa: float,
        lat_deg: float,
    ) -> np.ndarray:
        return self.function(
            r_m, v_max_ms=v_max_ms, r_max_m=r_max_m,
            min_pressure_pa=min_pressure_pa, env_pressure_pa=env_pressure_pa,
            lat_deg=lat_deg,
        )


@numba.njit(error_model="numpy")
def _holland_parameters(
    v_max_ms: float,
    r_max_m: float,
    min_pressure_pa: float,
    env_pressure_pa: float,
    lat_deg: float,
) -> tuple[float, float, float, float]:
    """Return density, Coriolis magnitude, pressure deficit and Holland B."""

    molar_mass_air = 0.02897
    gas_constant = 8.314
    temperature_k = 293.0
    density = min_pressure_pa * molar_mass_air / (gas_constant * temperature_k)
    omega = 2 * np.pi / (24 * 60 * 60)
    coriolis = np.abs(2 * omega * np.sin(np.radians(lat_deg)))
    pressure_deficit = env_pressure_pa - min_pressure_pa
    beta = (
        v_max_ms**2 * np.e * density
        + coriolis * v_max_ms * r_max_m * np.e * density
    ) / pressure_deficit
    return density, coriolis, pressure_deficit, beta


@numba.njit(error_model="numpy")
def _holland_1980(
    r_m: np.ndarray,
    *,
    v_max_ms: float,
    r_max_m: float,
    min_pressure_pa: float,
    env_pressure_pa: float,
    lat_deg: float,
) -> np.ndarray:
    """Return gradient-level Holland winds normalised to vmax at r_max_m."""

    density, coriolis, pressure_deficit, beta = _holland_parameters(
        v_max_ms, r_max_m, min_pressure_pa, env_pressure_pa, lat_deg,
    )
    scaled_radius = (r_max_m / r_m) ** beta
    pressure_term = beta * pressure_deficit / density * scaled_radius * np.exp(-scaled_radius)
    half_coriolis_radius = coriolis * r_m / 2
    winds = np.sqrt(pressure_term + half_coriolis_radius**2) - half_coriolis_radius
    return np.clip(winds, 0, None)


holland_1980 = WindProfile(_holland_1980, WindLevel.GRADIENT, name="holland_1980")
