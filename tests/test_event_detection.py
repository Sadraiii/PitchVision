"""Tests for src.analytics.event_detection."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.event_detection import EVENT_TYPES, detect_data_quality_events, find_gaps
from src.core.types import ValidationStatus


def _df() -> pd.DataFrame:
    rows = []
    for i in range(50):  # 5 fps, 10 s
        t = i * 0.2
        if t < 2.0 or t >= 8.0:
            rows.append({"frame_index": i * 5, "timestamp_s": t, "class_name": "player",
                         "confidence": 0.9, "x1": 0, "y1": 0, "x2": 1, "y2": 1, "track_id": 1})
        if t < 1.0:
            rows.append({"frame_index": i * 5, "timestamp_s": t, "class_name": "ball",
                         "confidence": 0.4, "x1": 0, "y1": 0, "x2": 1, "y2": 1, "track_id": None})
    return pd.DataFrame(rows)


def test_gap_intervals() -> None:
    events = detect_data_quality_events(_df(), sample_fps=5.0, video_duration_s=10.0, min_gap_s=3.0)
    players = [e for e in events if e.event_type == "datakvalitet_ingen_spillere"]
    ball = [e for e in events if e.event_type == "bold_ikke_synlig"]
    assert len(players) == 1
    assert players[0].start_s == pytest.approx(2.0) and players[0].end_s == pytest.approx(8.0)
    assert len(ball) == 1
    assert ball[0].start_s == pytest.approx(1.0) and ball[0].end_s == pytest.approx(10.0)
    assert all(e.validation_status == ValidationStatus.AUTO for e in events)
    assert all(e.confidence is None for e in events)
    assert "ikke en fodboldhændelse" in players[0].description


def test_short_gaps_ignored() -> None:
    events = detect_data_quality_events(_df(), 5.0, 10.0, min_gap_s=7.0)
    assert [e.event_type for e in events] == ["bold_ikke_synlig"]


def test_leading_and_empty() -> None:
    assert find_gaps([5.0, 5.2], 5.4, 0.2, 3.0) == [(0.0, 5.0)]
    events = detect_data_quality_events(pd.DataFrame(), 5.0, 12.0)
    assert {(e.event_type, e.start_s, e.end_s) for e in events} == {
        ("datakvalitet_ingen_spillere", 0.0, 12.0), ("bold_ikke_synlig", 0.0, 12.0)}


def test_event_types() -> None:
    for k in ("datakvalitet_ingen_spillere", "bold_ikke_synlig", "skud", "maal", "hjoernespark",
              "frispark", "indkast", "afleveringer", "boldtab", "andet"):
        assert k in EVENT_TYPES
