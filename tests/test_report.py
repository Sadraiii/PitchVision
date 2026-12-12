"""Tests for src.reporting.report_generator."""

from __future__ import annotations

from pathlib import Path

from src.core.types import DataCategory, DataQuality, StatResult, VideoMetadata
from src.reporting.report_generator import generate_report

META = VideoMetadata(path="/data/videos/1/kamp.mp4", width=1920, height=1080, fps=25.0,
                     frame_count=2500, duration_s=100.0, codec="avc1", file_size_bytes=1000)
MATCH = {"id": 1, "home_team": "FC Nord", "away_team": "IF Syd", "match_date": "2026-05-01",
         "competition": "Serie 1"}
SECTIONS = ["## Kampoversigt", "## Datakvalitet", "## Observeret data", "## Beregnet statistik",
            "## Forsigtige fortolkninger", "## Hændelser", "### Afventende", "## Begrænsninger"]


def _stats() -> list[StatResult]:
    O, C = DataCategory.OBSERVED, DataCategory.COMPUTED
    return [
        StatResult("analysed_frames", "Analyserede frames", 500, "frames", 1, O, "m", DataQuality.GOOD),
        StatResult("ball_confidence_mean", "Gennemsnitlig boldconfidence", None, "", 1, C, "m",
                   DataQuality.INSUFFICIENT, "for lidt data"),
        StatResult("third_left_pct_home", "Venstre", 60.0, "%", 1, C, "m", DataQuality.UNCERTAIN, team="home"),
        StatResult("third_right_pct_home", "Højre", 20.0, "%", 1, C, "m", DataQuality.UNCERTAIN, team="home"),
    ]


def test_report_sections_and_unknown(tmp_path: Path) -> None:
    events = [
        {"event_type": "maal", "start_s": 61.0, "end_s": 63.0, "team": "home", "method": "manuel",
         "validation_status": "bekraeftet", "description": "Hovedstød"},
        {"event_type": "datakvalitet_ingen_spillere", "start_s": 10.0, "end_s": 20.0, "team": None,
         "method": "gab", "validation_status": "automatisk", "description": "Ingen spillere"},
        {"event_type": "skud", "start_s": 30.0, "end_s": 31.0, "validation_status": "afvist"},
    ]
    md = generate_report(MATCH, META, _stats(), events,
                         {"all": tmp_path / "heatmap_all.png", "home": tmp_path / "heatmap_home.png"},
                         {"home": "FC Nord", "away": "IF Syd"})
    for sec in SECTIONS:
        assert sec in md, sec
    assert "ukendt" in md
    assert "](heatmap_all.png)" in md and str(tmp_path) not in md
    assert "oftere i venstre tredjedel" in md
    assert "Mål" in md and "01:01" in md
    assert "1 hændelse(r) er afvist" in md
    assert "Billedkoordinater" in md or "billedkoordinater" in md
    assert "ikke spilletid" in md


def test_report_empty_inputs() -> None:
    md = generate_report({}, None, [], [], {}, {})
    for sec in SECTIONS:
        assert sec in md, sec
    assert "Ingen bekræftede hændelser" in md
    assert "Ingen heatmaps" in md


def test_report_accepts_db_rows() -> None:
    rows = [{"key": "analysed_frames", "label": "Analyserede frames", "value_num": None, "value_text": None,
             "unit": "frames", "level": 1, "category": "observeret", "method": "m",
             "quality": "utilstraekkelig", "note": "", "team": None}]
    md = generate_report(MATCH, META, rows, [], {}, {})
    assert "Analyserede frames:** ukendt" in md
