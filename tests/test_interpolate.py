from collections.abc import Callable

import pandas as pd
import pytest

from malkus.wind.interpolate import derive_track_motion, interpolate_track


def test_hourly_interpolation_and_motion(track_frame: Callable[[], pd.DataFrame]):
    interpolated = interpolate_track(track_frame())
    assert len(interpolated) == 7
    motion = derive_track_motion(interpolated)
    assert motion.translation_speed_ms.gt(0).all()
    assert motion.translation_heading_deg.notna().all()


def test_adaptive_interpolation_retains_endpoints_and_adapts_to_rmw(
    track_frame: Callable[[], pd.DataFrame],
):
    track = track_frame().assign(radius_to_max_winds_km=[15.0, 15.0, 15.0])
    adaptive = interpolate_track(track, spacing_factor=1.5)
    assert adaptive.time_utc.iloc[0] == track.time_utc.min()
    assert adaptive.time_utc.iloc[-1] == track.time_utc.max()
    assert adaptive.time_utc.is_monotonic_increasing
    if "timestep" in track:
        assert adaptive.timestep.tolist() == list(range(len(adaptive)))

    smaller_rmw = interpolate_track(
        track.assign(radius_to_max_winds_km=7.5), spacing_factor=1.5
    )
    assert len(smaller_rmw) > len(adaptive)


def test_adaptive_interpolation_rejects_invalid_spacing(
    track_frame: Callable[[], pd.DataFrame],
):
    with pytest.raises(ValueError, match="spacing_factor"):
        interpolate_track(track_frame(), spacing_factor=0)
    with pytest.raises(ValueError, match="spacing_factor"):
        interpolate_track(track_frame(), spacing_factor=float("nan"))


@pytest.mark.parametrize("spacing_factor", [None, 0.5])
def test_interpolation_skips_gaps_longer_than_twelve_hours(track_frame, spacing_factor):
    track = track_frame().assign(
        time_utc=pd.to_datetime(["2000-01-01T00:00Z", "2000-01-01T12:00Z", "2000-01-02T00:30Z"]),
    )
    first, gap_start, gap_end = track.time_utc
    result = interpolate_track(track, "4h", spacing_factor=spacing_factor)
    assert result.time_utc.between(first, gap_start, inclusive="neither").any()
    assert not result.time_utc.between(gap_start, gap_end, inclusive="neither").any()
    assert track.time_utc.isin(result.time_utc).all()
