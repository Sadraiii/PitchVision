"""Tests for src.analytics.heatmaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics.heatmaps import compute_heatmap, positions_from_detections, render_heatmap


def _df() -> pd.DataFrame:
    return pd.DataFrame({
        "frame_index": [0, 0, 0, 1],
        "timestamp_s": [0.0, 0.0, 0.0, 0.2],
        "class_name": ["player", "player", "ball", "player"],
        "confidence": [0.9, 0.8, 0.5, 0.7],
        "x1": [0.0, 80.0, 50.0, 180.0],
        "y1": [0.0, 0.0, 50.0, 0.0],
        "x2": [20.0, 100.0, 55.0, 200.0],
        "y2": [50.0, 100.0, 55.0, 25.0],
        "track_id": [1.0, 2.0, np.nan, 1.0],
    })


def test_positions_foot_point_and_filters() -> None:
    pts = positions_from_detections(_df(), 200, 100)
    assert pts.shape == (3, 2)
    np.testing.assert_allclose(pts[0], [0.05, 0.5])
    np.testing.assert_allclose(pts[1], [0.45, 1.0])
    tr = positions_from_detections(_df(), 200, 100, track_id=1)
    assert tr.shape == (2, 2)
    home = positions_from_detections(_df(), 200, 100, team_by_track={1: "home", 2: "away"}, team="away")
    np.testing.assert_allclose(home, [[0.45, 1.0]])
    assert positions_from_detections(_df(), 200, 100, team="home").shape == (0, 2)
    assert positions_from_detections(pd.DataFrame(), 200, 100).shape == (0, 2)


def test_heatmap_normalized() -> None:
    rng = np.random.default_rng(0)
    heat = compute_heatmap(rng.random((200, 2)), bins=(64, 40), sigma=1.5)
    assert heat.shape == (40, 64)
    assert heat.sum() == pytest.approx(1.0)
    assert (heat >= 0).all()
    raw = compute_heatmap(np.array([[0.0, 0.0], [0.99, 0.99]]), bins=(4, 2), sigma=0)
    assert raw[0, 0] == pytest.approx(0.5) and raw[1, 3] == pytest.approx(0.5)


def test_heatmap_empty_zeros() -> None:
    heat = compute_heatmap(np.zeros((0, 2)), bins=(10, 5))
    assert heat.shape == (5, 10)
    assert heat.sum() == 0.0


def test_render_writes_png(tmp_path: Path) -> None:
    heat = compute_heatmap(np.array([[0.5, 0.5]] * 10), bins=(16, 9))
    out = render_heatmap(heat, tmp_path / "sub" / "heatmap_all.png", title="Test")
    assert out.exists() and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    bg = np.full((90, 160, 3), 80, dtype=np.uint8)
    out2 = render_heatmap(heat, tmp_path / "bg.png", background_bgr=bg)
    assert out2.exists()
    out3 = render_heatmap(np.zeros((9, 16)), tmp_path / "empty.png")
    assert out3.exists()
