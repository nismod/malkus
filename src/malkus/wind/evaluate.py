"""Evaluate parametric tropical-cyclone winds and pressure at geographic points."""

import numpy as np

from malkus.hazard.grid.geodesic import bearing_and_great_circle_distance
from malkus.tracks.source import WindSpeedReference

from .advection import lin_chavas_2012
from .decay import sigmoid_decay
from .levels import DEFAULT_SURF_TO_GRAD, WindLevel, validate_surf_to_grad
from .profiles import WindProfile, _holland_parameters, holland_1980


def evaluate_at_points(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    eye_lon: float,
    eye_lat: float,
    max_wind_speed_ms: float,
    radius_to_max_winds_m: float,
    min_pressure_pa: float,
    env_pressure_pa: float,
    track_heading_deg: float,
    translation_speed_ms: float,
    wind_speed_reference: WindSpeedReference = WindSpeedReference.EARTH_RELATIVE,
    wind_level: WindLevel = WindLevel.SURFACE,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
    surface_scale_factors: np.ndarray | float | None = None,
    profile: WindProfile = holland_1980,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate final earth-relative surface winds at point coordinates.

    Convert rotational vmax and reference surface Lin--Chavas advection to
    the profile's native level. Combine their vectors, then scale the total
    wind to the surface. ``surf_to_grad`` is Vgradient / Vsurface. Explicit
    surface factors replace the uniform ``1 / surf_to_grad`` fallback for
    gradient profiles. Surface-native profiles use a unit surface factor.
    Components are ``(u_east_ms, v_north_ms)``. Only advection is tapered.
    """

    lons, lats = _point_coordinates(lons, lats)
    validate_surf_to_grad(surf_to_grad)
    wind_level = WindLevel(wind_level)
    wind_speed_reference = WindSpeedReference(wind_speed_reference)
    if not isinstance(profile, WindProfile):
        raise TypeError("profile must be a WindProfile declaring its wind_level")
    if surface_scale_factors is not None and profile.wind_level == WindLevel.SURFACE:
        raise ValueError("Surface-native profiles cannot use gradient-to-surface downscaling")
    factors = 1 / surf_to_grad if profile.wind_level == WindLevel.GRADIENT else 1.0
    if surface_scale_factors is not None:
        factors = np.broadcast_to(np.asarray(surface_scale_factors, dtype=float), lons.shape)
        if not np.isfinite(factors).all() or (factors < 0).any():
            raise ValueError("Surface scale factors must be finite and non-negative")
    _check_wind_parameters(max_wind_speed_ms, radius_to_max_winds_m)
    if not (75_000 < min_pressure_pa < 102_000):
        raise ValueError("min_pressure_pa must lie between 75,000 and 102,000")
    if env_pressure_pa <= min_pressure_pa:
        raise ValueError("env_pressure_pa must exceed min_pressure_pa")
    if not np.isfinite(translation_speed_ms) or translation_speed_ms < 0:
        raise ValueError("translation_speed_ms must be finite and non-negative")

    azimuth_deg, radius_m = bearing_and_great_circle_distance(lons, lats, eye_lon, eye_lat)
    hemisphere = 1 if eye_lat >= 0 else -1
    advective = lin_chavas_2012(track_heading_deg, translation_speed_ms, hemisphere)
    rotational_max = _rotational_maximum(
        max_wind_speed_ms, advective, wind_speed_reference, wind_level,
        profile.wind_level, surf_to_grad,
    )
    advective_field = advective * sigmoid_decay(radius_m / 1_000, 500, 0.004)
    if profile.wind_level == WindLevel.GRADIENT:
        advective_field *= surf_to_grad
    rotational_speed = np.zeros_like(radius_m)
    away_from_eye = radius_m > 0
    if rotational_max > 0 and away_from_eye.any():
        rotational_speed[away_from_eye] = profile(
            radius_m[away_from_eye],
            v_max_ms=rotational_max,
            r_max_m=radius_to_max_winds_m,
            min_pressure_pa=min_pressure_pa,
            env_pressure_pa=env_pressure_pa,
            lat_deg=eye_lat,
        )
    if not np.isfinite(rotational_speed).all():
        raise ValueError("Wind profile returned non-finite speeds")
    angle = np.radians(azimuth_deg + hemisphere * 90)
    u_east = (advective_field.real + rotational_speed * np.sin(angle)) * factors
    v_north = (advective_field.imag + rotational_speed * np.cos(angle)) * factors
    if not np.isfinite(u_east).all() or not np.isfinite(v_north).all():
        raise ValueError("Wind evaluation returned non-finite surface vectors")
    if return_components:
        return u_east, v_north
    return np.hypot(u_east, v_north)


def evaluate_pressure_at_points(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    eye_lon: float,
    eye_lat: float,
    max_wind_speed_ms: float,
    radius_to_max_winds_m: float,
    min_pressure_pa: float,
    env_pressure_pa: float,
    track_heading_deg: float,
    translation_speed_ms: float,
    wind_speed_reference: WindSpeedReference = WindSpeedReference.EARTH_RELATIVE,
    wind_level: WindLevel = WindLevel.SURFACE,
    surf_to_grad: float = DEFAULT_SURF_TO_GRAD,
) -> np.ndarray:
    """Evaluate Holland sea-level pressure in Pa at point coordinates."""

    lons, lats = _point_coordinates(lons, lats)
    if not np.isfinite(lons).all() or not np.isfinite(lats).all() or not np.isfinite([eye_lon, eye_lat]).all():
        raise ValueError("Point and eye coordinates must be finite")
    if not np.isfinite([min_pressure_pa, env_pressure_pa]).all() or min(min_pressure_pa, env_pressure_pa) <= 0:
        raise ValueError("Central and environmental pressure must be finite and positive")
    validate_surf_to_grad(surf_to_grad)
    wind_level = WindLevel(wind_level)
    wind_speed_reference = WindSpeedReference(wind_speed_reference)
    if min_pressure_pa >= env_pressure_pa:
        return np.full(lons.shape, env_pressure_pa, dtype=float)

    _check_wind_parameters(max_wind_speed_ms, radius_to_max_winds_m)
    if not np.isfinite(translation_speed_ms) or translation_speed_ms < 0:
        raise ValueError("translation_speed_ms must be finite and non-negative")
    hemisphere = 1 if eye_lat >= 0 else -1
    advective = lin_chavas_2012(track_heading_deg, translation_speed_ms, hemisphere)
    rotational_max = _rotational_maximum(
        max_wind_speed_ms, advective, wind_speed_reference, wind_level,
        WindLevel.GRADIENT, surf_to_grad,
    )
    if not np.isfinite(rotational_max) or rotational_max <= 0:
        raise ValueError("Holland pressure requires a finite positive rotational maximum wind speed")
    _, _, pressure_deficit, beta = _holland_parameters(
        rotational_max, radius_to_max_winds_m, min_pressure_pa, env_pressure_pa, eye_lat,
    )
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Holland pressure requires a finite positive shape parameter")
    _, radius_m = bearing_and_great_circle_distance(lons, lats, eye_lon, eye_lat)
    pressure = np.full(lons.shape, min_pressure_pa, dtype=float)
    away_from_eye = radius_m > 0
    with np.errstate(over="ignore"):
        scaled_radius = (radius_to_max_winds_m / radius_m[away_from_eye]) ** beta
    pressure[away_from_eye] += pressure_deficit * np.exp(-scaled_radius)
    return pressure


def _point_coordinates(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    if lons.ndim != 1 or lats.ndim != 1 or lons.shape != lats.shape:
        raise ValueError("lons and lats must be equal-length one-dimensional arrays")
    return lons, lats


def _check_wind_parameters(max_wind_speed_ms: float, radius_to_max_winds_m: float) -> None:
    if not 0 < max_wind_speed_ms < 130:
        raise ValueError("max_wind_speed_ms must lie between 0 and 130")
    if not 0 < radius_to_max_winds_m < 1_500_000:
        raise ValueError("radius_to_max_winds_m must lie between 0 and 1,500,000")


def _rotational_maximum(
    max_wind_speed_ms: float,
    advective: complex,
    reference: WindSpeedReference,
    input_level: WindLevel,
    profile_level: WindLevel,
    surf_to_grad: float,
) -> float:
    surface_max = max_wind_speed_ms / (surf_to_grad if input_level == WindLevel.GRADIENT else 1.0)
    if reference == WindSpeedReference.EARTH_RELATIVE:
        surface_max -= abs(advective)
    return surface_max * (surf_to_grad if profile_level == WindLevel.GRADIENT else 1.0)
