import pandas as pd

from scripts.prepare_wu_points import prepare_points


def test_prepares_points_for_a_station_that_moved_and_shares_a_location(tmp_path):
    source = tmp_path / "archive"
    source.mkdir()
    pd.DataFrame({
        "stationID": ["MOVED", "MOVED", "SHARED", "REJECTED"],
        "lat": [15.1, 15.2, 15.1, 15.3],
        "lon": [-61.1, -61.2, -61.1, -61.3],
        "obsTimeUtc": pd.date_range("2024-01-01", periods=4, tz="UTC"),
        "qcStatus": [1, -1, 1, 0],
        "metric.windspeedAvg": [25.0, 26.0, 27.0, 28.0],
    }).to_parquet(source / "observations.all.parquet", index=False)

    output = tmp_path / "validation"
    prepare_points(source, (-62, 14, -60, 16), output)
    points = pd.read_parquet(output / "points.parquet")
    mapping = pd.read_parquet(output / "station_points.parquet")
    assert points[["lat", "lon"]].values.tolist() == [[15.1, -61.1], [15.2, -61.2]]
    assert mapping.groupby("station_id")["point_id"].agg(list).to_dict() == {
        "MOVED": points.point_id.tolist(), "SHARED": [points.point_id.iloc[0]],
    }
