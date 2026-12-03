import numpy as np
import pytest

from malkus.wind.profiles import holland_1980


@pytest.mark.parametrize("lat_deg", [-30.0, 0.0, 30.0])
@pytest.mark.parametrize("min_pressure_pa", [85_000.0, 94_000.0, 100_000.0])
def test_holland_winds_balance_the_radial_pressure_gradient(lat_deg, min_pressure_pa):
    v_max_ms = 50.0
    r_max_m = 40_000.0
    env_pressure_pa = 101_000.0
    radius_m = r_max_m * np.array([0.75, 1.0, 2.0, 5.0, 10.0])
    winds = holland_1980(
        radius_m, v_max_ms=v_max_ms, r_max_m=r_max_m,
        min_pressure_pa=min_pressure_pa, env_pressure_pa=env_pressure_pa,
        lat_deg=lat_deg,
    )

    density = min_pressure_pa * 0.02897 / (8.314 * 293.0)
    coriolis = abs(4 * np.pi / 86_400 * np.sin(np.radians(lat_deg)))
    pressure_deficit = env_pressure_pa - min_pressure_pa
    beta = np.e * density * (v_max_ms**2 + coriolis * v_max_ms * r_max_m) / pressure_deficit

    # Differentiate the pressure field independently of the wind expression.
    step_m = radius_m * 1e-5
    pressure_plus = min_pressure_pa + pressure_deficit * np.exp(
        -(r_max_m / (radius_m + step_m)) ** beta,
    )
    pressure_minus = min_pressure_pa + pressure_deficit * np.exp(
        -(r_max_m / (radius_m - step_m)) ** beta,
    )
    pressure_acceleration = (pressure_plus - pressure_minus) / (2 * step_m * density)
    wind_acceleration = winds**2 / radius_m + coriolis * winds

    assert np.isfinite(winds).all()
    assert (winds >= 0).all()
    np.testing.assert_allclose(wind_acceleration, pressure_acceleration, rtol=1e-6, atol=1e-10)
