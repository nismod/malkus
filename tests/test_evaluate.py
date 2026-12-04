import numpy as np
import pytest

from malkus import WindLevel, WindProfile, WindSpeedReference, evaluate_at_points, holland_1980
from malkus.hazard.grid.geodesic import bearing_and_great_circle_distance
from malkus.wind.decay import sigmoid_decay


@pytest.fixture
def point_kwargs():
    return dict(
        eye_lon=120.0, eye_lat=10.0, max_wind_speed_ms=50.0,
        radius_to_max_winds_m=30_000.0, min_pressure_pa=94_000.0,
        env_pressure_pa=100_830.0, track_heading_deg=45.0,
        translation_speed_ms=5.0,
    )


def test_point_evaluation_exposes_speed_and_components():
    kwargs = dict(
        eye_lon=120.0,
        eye_lat=10.0,
        max_wind_speed_ms=50.0,
        radius_to_max_winds_m=30_000.0,
        min_pressure_pa=94_000.0,
        env_pressure_pa=100_830.0,
        track_heading_deg=45.0,
        translation_speed_ms=5.0,
    )
    speed = evaluate_at_points(np.array([120.2]), np.array([10.0]), **kwargs)
    u_east, v_north = evaluate_at_points(
        np.array([120.2]), np.array([10.0]), return_components=True, **kwargs
    )
    assert speed[0] > 0
    assert speed[0] == pytest.approx(np.hypot(u_east[0], v_north[0]))


@pytest.mark.parametrize("input_level", list(WindLevel))
@pytest.mark.parametrize("profile_level", list(WindLevel))
@pytest.mark.parametrize("reference", list(WindSpeedReference))
def test_vmax_conversion_happens_after_surface_advection_subtraction(
    point_kwargs, input_level, profile_level, reference,
):
    maxima = []

    def radial_profile(radius_m, *, v_max_ms, **_):
        maxima.append(v_max_ms)
        return np.full_like(radius_m, v_max_ms)

    evaluate_at_points(
        np.array([120.0]), np.array([10.2]), **point_kwargs,
        wind_level=input_level, wind_speed_reference=reference,
        profile=WindProfile(radial_profile, profile_level),
    )
    expected = 50.0 if input_level == WindLevel.SURFACE else 42.5
    if reference == WindSpeedReference.EARTH_RELATIVE:
        expected -= 2.8
    if profile_level == WindLevel.GRADIENT:
        expected /= 0.85
    assert maxima == pytest.approx([expected])


@pytest.mark.parametrize("hemisphere", [-1, 1])
def test_roughness_scales_the_combined_gradient_wind(point_kwargs, hemisphere):
    point_kwargs["eye_lat"] = 10.0 * hemisphere
    lons = np.full(3, 120.0)
    lats = np.full(3, point_kwargs["eye_lat"] + 0.2)

    def constant_profile(radius_m, *, v_max_ms, **_):
        return np.full_like(radius_m, v_max_ms)

    factors = np.array([0.0, 0.4, 1.0])
    u, v = evaluate_at_points(
        lons, lats, **point_kwargs,
        profile=WindProfile(constant_profile, WindLevel.GRADIENT),
        surface_scale_factors=factors, return_components=True,
    )
    _, radius = bearing_and_great_circle_distance(lons, lats, 120.0, point_kwargs["eye_lat"])
    phi = np.radians(45.0 - hemisphere * 19.2)
    taper = sigmoid_decay(radius / 1_000, 500, 0.004)
    expected_advection_u = 2.8 / 0.85 * np.sin(phi) * taper * factors
    expected_advection_v = 2.8 / 0.85 * np.cos(phi) * taper * factors
    np.testing.assert_allclose(u, -hemisphere * (50 - 2.8) / 0.85 * factors + expected_advection_u)
    np.testing.assert_allclose(v, expected_advection_v, atol=1e-12)
    assert u[0] == v[0] == 0
    # Height changes rescale the entire vector at a fixed station and time.
    np.testing.assert_allclose([u[1], v[1]], 0.4 * np.array([u[2], v[2]]))


@pytest.mark.parametrize("profile_level", list(WindLevel))
@pytest.mark.parametrize("input_level", list(WindLevel))
@pytest.mark.parametrize("ratio", [1 / 0.8, 1 / 0.85, 1.0])
@pytest.mark.parametrize("translation_speed", [0.0, 5.0])
def test_uniform_surface_fallback_and_surface_native_profile(
    point_kwargs, profile_level, input_level, ratio, translation_speed,
):
    point_kwargs["translation_speed_ms"] = translation_speed

    def constant_profile(radius_m, *, v_max_ms, **_):
        return np.full_like(radius_m, v_max_ms)

    speed = evaluate_at_points(
        np.array([120.0]), np.array([10.2]), **point_kwargs,
        profile=WindProfile(constant_profile, profile_level), wind_level=input_level, surf_to_grad=ratio,
    )
    surface_max = 50.0 if input_level == WindLevel.SURFACE else 50.0 / ratio
    background = 0.56 * translation_speed
    _, radius = bearing_and_great_circle_distance(np.array([120.0]), np.array([10.2]), 120.0, 10.0)
    taper = sigmoid_decay(radius / 1_000, 500, 0.004)
    heading = np.radians(45.0 - 19.2)
    expected_u = -(surface_max - background) + background * np.sin(heading) * taper
    expected_v = background * np.cos(heading) * taper
    assert speed[0] == pytest.approx(np.hypot(expected_u[0], expected_v[0]))


@pytest.mark.parametrize("ratio", [0, -0.1, 0.85, 0.99, np.nan, np.inf])
def test_invalid_conversion_ratios_are_rejected(point_kwargs, ratio):
    with pytest.raises(ValueError, match="surf_to_grad"):
        evaluate_at_points(np.array([120.0]), np.array([10.2]), **point_kwargs, surf_to_grad=ratio)


@pytest.mark.parametrize("factor", [1.0, 1 / 0.85, 1 / 0.9])
@pytest.mark.parametrize("roughness", [None, 0.65])
def test_equivalent_surface_and_gradient_inputs_give_the_same_holland_winds(point_kwargs, factor, roughness):
    points = (np.array([120.0, 120.2, 120.5]), np.array([10.0, 10.2, 10.5]))
    options = dict(surf_to_grad=factor, surface_scale_factors=roughness, return_components=True)
    surface = evaluate_at_points(*points, **point_kwargs, **options)
    gradient_kwargs = point_kwargs | {"max_wind_speed_ms": point_kwargs["max_wind_speed_ms"] * factor}
    gradient = evaluate_at_points(*points, **gradient_kwargs, **options, wind_level=WindLevel.GRADIENT)
    np.testing.assert_allclose(gradient, surface, rtol=1e-12, atol=1e-12)


def test_surface_native_profile_rejects_gradient_downscaling(point_kwargs):
    profile = WindProfile(lambda radius_m, **_: np.ones_like(radius_m), WindLevel.SURFACE)
    with pytest.raises(ValueError, match="Surface-native"):
        evaluate_at_points(
            np.array([120.0]), np.array([10.2]), **point_kwargs,
            profile=profile, surface_scale_factors=0.8,
        )


def test_profile_requires_a_level_declaration(point_kwargs):
    with pytest.raises(TypeError, match="declaring"):
        evaluate_at_points(np.array([120.0]), np.array([10.2]), **point_kwargs, profile=lambda *_: 1)


def test_eye_is_finite_and_high_vmax_conversion_is_not_capped(point_kwargs):
    point_kwargs.update(translation_speed_ms=0.0, max_wind_speed_ms=125.0)
    speeds = evaluate_at_points(np.array([120.0, 120.2]), np.array([10.0, 10.0]), **point_kwargs)
    assert speeds[0] == 0
    assert np.isfinite(speeds).all()
    assert speeds[1] > 0


@pytest.mark.parametrize("lat_deg", [-45.0, 0.0, 45.0])
@pytest.mark.parametrize("min_pressure_pa", [85_000.0, 94_000.0, 100_000.0])
def test_direct_holland_calls_are_gradient_quantities(lat_deg, min_pressure_pa):
    assert holland_1980.wind_level == WindLevel.GRADIENT
    winds = holland_1980(
        np.array([30_000.0]), v_max_ms=60.0, r_max_m=30_000.0,
        min_pressure_pa=min_pressure_pa, env_pressure_pa=100_830.0, lat_deg=lat_deg,
    )
    assert winds[0] == pytest.approx(60.0, rel=1e-12)


def test_point_evaluation_uses_input_wind_reference_for_rotational_profile():
    rotational_maxima: list[float] = []

    def profile(radius_m, *, v_max_ms, **_):
        rotational_maxima.append(v_max_ms)
        return np.full_like(radius_m, v_max_ms)

    kwargs = dict(
        eye_lon=120.0,
        eye_lat=10.0,
        max_wind_speed_ms=50.0,
        radius_to_max_winds_m=30_000.0,
        min_pressure_pa=94_000.0,
        env_pressure_pa=100_830.0,
        track_heading_deg=45.0,
        translation_speed_ms=5.0,
        profile=WindProfile(profile, WindLevel.GRADIENT),
    )
    evaluate_at_points(
        np.array([120.2]),
        np.array([10.0]),
        wind_speed_reference=WindSpeedReference.EARTH_RELATIVE,
        **kwargs,
    )
    evaluate_at_points(
        np.array([120.2]),
        np.array([10.0]),
        wind_speed_reference=WindSpeedReference.EYE_RELATIVE,
        **kwargs,
    )
    assert rotational_maxima == pytest.approx([47.2 / 0.85, 50.0 / 0.85])


@pytest.mark.parametrize("surface_factor", [None, 0.0, 0.4])
def test_point_evaluation_uses_advection_only_for_nonpositive_earth_rotation(surface_factor):
    def profile(*_, **__):
        raise AssertionError("The rotational profile should not be evaluated")

    speed = evaluate_at_points(
        np.array([120.2]),
        np.array([10.0]),
        eye_lon=120.0,
        eye_lat=10.0,
        max_wind_speed_ms=10.0,
        radius_to_max_winds_m=30_000.0,
        min_pressure_pa=94_000.0,
        env_pressure_pa=100_830.0,
        track_heading_deg=45.0,
        translation_speed_ms=20.0,
        wind_speed_reference=WindSpeedReference.EARTH_RELATIVE,
        profile=WindProfile(profile, WindLevel.GRADIENT),
        surface_scale_factors=surface_factor,
    )
    _, radius = bearing_and_great_circle_distance(np.array([120.2]), np.array([10.0]), 120.0, 10.0)
    scale = 1.0 if surface_factor is None else surface_factor / 0.85
    expected = 0.56 * 20 * sigmoid_decay(radius / 1_000, 500, 0.004) * scale
    assert speed[0] == pytest.approx(expected[0])
