"""Tests for src.analytics.statistics med syntetiske data og kendte svar."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.statistics import (
    compute_level1_statistics,
    derive_interpretations,
    stats_to_dataframe,
    timeseries_players_per_team,
    track_summary,
)
from src.core.types import DataCategory, DataQuality, StatResult, VideoMetadata

W, H, FPS = 1920, 1080, 25.0


def _meta(frame_count: int = 250) -> VideoMetadata:
    return VideoMetadata(path="/tmp/x.mp4", width=W, height=H, fps=FPS, frame_count=frame_count,
                         duration_s=frame_count / FPS, codec="mp4v", file_size_bytes=1)


def _row(i: int, cls: str, x: float, tid: float | None, conf: float = 0.8) -> dict:
    fi = i * 5  # sample_fps 5 ved 25 fps -> hvert 5. frame
    return {"frame_index": fi, "timestamp_s": fi / FPS, "class_name": cls, "confidence": conf,
            "x1": x - 20, "y1": 500.0, "x2": x + 20, "y2": 600.0, "track_id": tid}


def make_df() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append(_row(i, "player", 190.0, 1))
    for i in range(40):
        rows.append(_row(i, "player", 200.0, 2))
        rows.append(_row(i, "player", 1730.0, 4))
    for i in range(40, 45):
        rows.append(_row(i, "player", 1700.0, 3))
    for i in range(5):
        rows.append(_row(i, "ball", 960.0, None, conf=0.4))
    return pd.DataFrame(rows)


def make_tracks() -> pd.DataFrame:
    return pd.DataFrame({"track_id": [1, 2, 3, 4], "first_s": [0.0] * 4, "last_s": [1.0] * 4,
                         "n_detections": [1] * 4, "team": ["home", "home", "away", "away"],
                         "team_confidence": [0.9] * 4})


def by_key(stats: list[StatResult]) -> dict[str, StatResult]:
    return {s.key: s for s in stats}


def test_known_values() -> None:
    s = by_key(compute_level1_statistics(make_df(), make_tracks(), _meta(), 5.0, 1.0))
    assert s["analysed_frames"].value == 50
    assert s["frames_with_players_pct"].value == pytest.approx(90.0)
    assert s["players_per_frame_mean"].value == pytest.approx(1.9)
    assert s["players_per_frame_median"].value == pytest.approx(2.0)
    assert s["players_per_frame_max"].value == 3
    assert s["tracks_total"].value == 4
    assert s["tracks_min_duration"].value == 3
    assert s["track_duration_median_s"].value == pytest.approx(4.8)
    assert s["max_simultaneous_tracks"].value == 3
    assert s["track_fragmentation_ratio"].value == pytest.approx(1.33)
    assert s["players_per_frame_mean_home"].value == pytest.approx(1.0)
    assert s["players_per_frame_mean_away"].value == pytest.approx(0.9)
    assert s["third_left_pct_home"].value == pytest.approx(100.0)
    assert s["third_right_pct_away"].value == pytest.approx(100.0)
    assert s["team_tracks_home"].value == 2
    assert s["analysed_frames"].quality == DataQuality.GOOD
    assert s["frames_with_players_pct"].category == DataCategory.OBSERVED
    # Billedpositioner er altid højst usikre
    assert s["position_mean_x_all"].quality == DataQuality.UNCERTAIN
    assert "Billedkoordinater" in s["position_mean_x_all"].note
    assert "IKKE spilletid" in s["track_duration_median_s"].note


def test_ball_insufficient_returns_none_but_rate_reported() -> None:
    s = by_key(compute_level1_statistics(make_df(), make_tracks(), _meta(), 5.0))
    assert s["ball_detected_pct"].value == pytest.approx(10.0)
    assert s["ball_confidence_mean"].value is None
    assert s["ball_confidence_mean"].quality == DataQuality.INSUFFICIENT


def test_no_team_assignment_gives_none() -> None:
    s = by_key(compute_level1_statistics(make_df(), None, _meta(), 5.0))
    for k in ("players_per_frame_mean_home", "players_per_frame_mean_away",
              "third_left_pct_home", "position_mean_x_away"):
        assert s[k].value is None
        assert s[k].quality == DataQuality.INSUFFICIENT
    assert s["third_left_pct_all"].value is not None


def test_one_track_per_team_insufficient() -> None:
    tracks = make_tracks().assign(team=["home", "other", "away", "other"])
    s = by_key(compute_level1_statistics(make_df(), tracks, _meta(), 5.0))
    assert s["players_per_frame_mean_home"].value is None


def test_few_frames_uncertain() -> None:
    df = make_df()
    df = df.loc[df["frame_index"] < 50]
    s = by_key(compute_level1_statistics(df, make_tracks(), _meta(frame_count=50), 5.0))
    assert s["analysed_frames"].value == 10
    assert s["players_per_frame_mean"].quality == DataQuality.UNCERTAIN
    assert s["analysed_frames"].quality == DataQuality.UNCERTAIN


def test_low_player_share_uncertain() -> None:
    # 50 frames med spillere ud af 250 analyserede
    s = by_key(compute_level1_statistics(make_df(), make_tracks(), _meta(frame_count=1250), 5.0))
    assert s["frames_with_players_pct"].value == pytest.approx(18.0)
    assert s["players_per_frame_mean"].quality == DataQuality.UNCERTAIN


def test_empty_detections_none_not_zero() -> None:
    s = by_key(compute_level1_statistics(pd.DataFrame(), None, _meta(), 5.0))
    assert s["analysed_frames"].value == 50
    assert s["frames_with_players_pct"].value == 0.0
    for k in ("players_per_frame_mean", "players_per_frame_median", "players_per_frame_max",
              "tracks_total", "track_duration_median_s", "track_fragmentation_ratio",
              "ball_confidence_mean", "position_mean_x_all"):
        assert s[k].value is None, k
        assert s[k].quality == DataQuality.INSUFFICIENT


def test_fragmentation_note() -> None:
    rows = [_row(i, "player", 500.0, 100 + i) for i in range(30)]  # nyt ID hvert frame
    s = by_key(compute_level1_statistics(pd.DataFrame(rows), None, _meta(frame_count=150), 5.0))
    assert s["track_fragmentation_ratio"].value == pytest.approx(30.0)
    assert "ID-skift" in s["tracks_total"].note
    assert s["tracks_total"].quality == DataQuality.UNCERTAIN


def test_track_summary() -> None:
    ts = track_summary(make_df()).set_index("track_id")
    assert list(ts.index) == [1, 2, 3, 4]
    assert ts.loc[2, "duration_s"] == pytest.approx(7.8)
    assert ts.loc[3, "n_detections"] == 5
    assert ts.loc[1, "mean_conf"] == pytest.approx(0.8)
    assert track_summary(pd.DataFrame()).empty


def test_timeseries_players_per_team() -> None:
    ts = timeseries_players_per_team(make_df(), {1: "home", 2: "home", 3: "away", 4: "away"})
    assert list(ts.columns) == ["timestamp_s", "team", "n_players"]
    first = ts.loc[ts["timestamp_s"] == 0.0].set_index("team")["n_players"]
    assert first["home"] == 2 and first["away"] == 1
    assert timeseries_players_per_team(pd.DataFrame(), {}).empty


def test_interpretations() -> None:
    stats = compute_level1_statistics(make_df(), make_tracks(), _meta(), 5.0)
    interps = {i.key: i for i in derive_interpretations(stats)}
    assert all(i.category == DataCategory.INTERPRETATION for i in interps.values())
    assert "oftere i venstre tredjedel (100 %)" in interps["interp_thirds_home"].value
    assert "ligeligt" in interps["interp_thirds_all"].value
    assert "interp_ball_coverage" in interps
    assert "interp_id_switches" not in interps


def test_interpretations_skip_insufficient() -> None:
    stats = compute_level1_statistics(pd.DataFrame(), None, _meta(), 5.0)
    keys = {i.key for i in derive_interpretations(stats)}
    assert not any(k.startswith("interp_thirds") for k in keys)
    assert derive_interpretations([]) == []


def test_stats_to_dataframe() -> None:
    stats = compute_level1_statistics(make_df(), None, _meta(), 5.0)
    df = stats_to_dataframe(stats)
    assert list(df.columns) == ["Måling", "Værdi", "Enhed", "Hold", "Niveau", "Kategori",
                                "Kvalitet", "Metode", "Note"]
    assert len(df) == len(stats)
    assert "ukendt" in set(df["Værdi"])
    assert "utilstraekkelig" in set(df["Kvalitet"])
    empty = stats_to_dataframe([])
    assert empty.empty and "Måling" in empty.columns
