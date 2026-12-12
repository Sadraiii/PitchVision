"""Røgtests for Streamlit-UI'et (app.py + src/ui/*) med streamlit.testing.v1.AppTest.

Pipelinen (launcher/storage/recompute) mockes, så der aldrig køres en rigtig analyse.
Hvis ``src.pipeline``-modulerne endnu ikke findes, indsættes falske moduler i
``sys.modules`` under testen.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from config import load_settings
from src.core.types import (
    AnalysisStatus,
    DataCategory,
    DataQuality,
    Detection,
    EventSuggestion,
    StatResult,
    ValidationStatus,
    VideoMetadata,
)
from src.database import repositories as repo
from src.database.db import get_connection, init_db

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 60

PAGES = [
    "page_matches", "page_upload", "page_video", "page_teams",
    "page_statistics", "page_heatmaps", "page_events", "page_report",
]


# --------------------------------------------------------------------------- fixtures


class PipelineCalls:
    def __init__(self) -> None:
        self.started: list[tuple[int, dict | None]] = []
        self.cancelled: list[int] = []
        self.recomputed: list[int] = []
        self.deleted: list[list[str]] = []


def _ensure_module(monkeypatch: pytest.MonkeyPatch, name: str, attrs: dict) -> None:
    try:
        importlib.import_module(name)
    except ImportError:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isoleret datamappe + mocket pipeline. Returnerer (settings, calls)."""
    monkeypatch.setenv("FMA_DATA_DIR", str(tmp_path / "data"))
    settings = load_settings()
    settings.ensure_dirs()
    init_db(settings.database_path)
    calls = PipelineCalls()

    def fake_start(match_id, s, overrides=None):
        calls.started.append((match_id, overrides))
        conn = get_connection(s.database_path)
        try:
            video = repo.get_video_for_match(conn, match_id)
            run_id = repo.create_run(conn, match_id, video["id"] if video else None, overrides or {})
            repo.update_run(conn, run_id, status=AnalysisStatus.RUNNING, progress=0.1,
                            message="Analyserer …", pid=999999)
        finally:
            conn.close()
        return run_id

    def fake_cancel(run_id, s):
        calls.cancelled.append(run_id)
        return True

    def fake_recompute(run_id, s):
        calls.recomputed.append(run_id)

    def fake_delete(paths, s):
        calls.deleted.append(list(paths))
        return []

    def fake_save(match_id, filename, fileobj, s):
        dst = s.videos_dir / str(match_id) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(fileobj.read())
        return dst

    _ensure_module(monkeypatch, "src.pipeline.launcher", {
        "start_analysis_process": fake_start, "cancel_run": fake_cancel,
        "is_process_alive": lambda pid: True})
    _ensure_module(monkeypatch, "src.pipeline.storage", {
        "save_uploaded_video": fake_save, "delete_match_files": fake_delete})
    _ensure_module(monkeypatch, "src.pipeline.recompute", {
        "recompute_after_corrections": fake_recompute})

    from src.ui import page_matches, page_teams, page_upload
    monkeypatch.setattr(page_upload, "start_analysis_process", fake_start)
    monkeypatch.setattr(page_upload, "cancel_run", fake_cancel)
    monkeypatch.setattr(page_upload, "save_uploaded_video", fake_save)
    monkeypatch.setattr(page_teams, "recompute_after_corrections", fake_recompute)
    monkeypatch.setattr(page_matches, "delete_match_files", fake_delete)
    launcher = sys.modules["src.pipeline.launcher"]
    monkeypatch.setattr(launcher, "is_process_alive", lambda pid: True, raising=False)
    return settings, calls


def _write_video(path: Path, seconds: float = 2.0, fps: float = 10.0) -> VideoMetadata:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 160, 96
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(seconds * fps)
    for i in range(n):
        img = np.full((h, w, 3), (40, 140, 40), np.uint8)
        cv2.rectangle(img, (10 + i, 30), (20 + i, 60), (255, 255, 255), -1)
        writer.write(img)
    writer.release()
    return VideoMetadata(path=str(path), width=w, height=h, fps=fps, frame_count=n,
                         duration_s=n / fps, codec="mp4v", file_size_bytes=path.stat().st_size)


@pytest.fixture()
def populated(env):
    """Kamp med video og en færdig analysekørsel med alle typer resultater."""
    settings, calls = env
    conn = get_connection(settings.database_path)
    try:
        mid = repo.create_match(conn, "AGF", "FCM", "2026-05-01", competition="Superliga")
        vpath = settings.videos_dir / str(mid) / "kamp.mp4"
        meta = _write_video(vpath)
        vid = repo.add_video(conn, mid, vpath, "kamp.mp4", meta)
        run_id = repo.create_run(conn, mid, vid, {"sample_fps": 5, "imgsz": 960, "device": "cpu",
                                                  "team_colors_bgr": {"home": [255, 0, 0],
                                                                      "away": [0, 0, 255]}})
        out = settings.processed_dir / str(mid) / f"run_{run_id}"
        out.mkdir(parents=True)
        dets = []
        for f in range(10):
            t = f / 5
            for tid in range(1, 6):
                dets.append(Detection(f, t, "player", 0.8, 10 * tid, 20, 10 * tid + 8, 50, tid))
            if f % 2 == 0:
                dets.append(Detection(f, t, "ball", 0.4, 70, 70, 74, 74, None))
        repo.insert_detections(conn, run_id, dets)
        repo.upsert_tracks(conn, run_id, [
            {"track_id": tid, "first_s": 0.0, "last_s": 1.8, "n_detections": 10, "mean_conf": 0.8,
             "team": ["home", "away", "home", "away", "other"][tid - 1], "team_confidence": 0.7}
            for tid in range(1, 6)
        ])
        repo.replace_statistics(conn, run_id, [
            StatResult("frames", "Analyserede frames", 10, "frames", 1, DataCategory.OBSERVED,
                       "optælling", DataQuality.UNCERTAIN, "Få frames"),
            StatResult("avg_home", "Gns. spillere", 2.0, "spillere", 1, DataCategory.COMPUTED,
                       "gennemsnit", DataQuality.GOOD, team="home"),
            StatResult("ball_conf", "Boldconfidence", None, "", 1, DataCategory.COMPUTED,
                       "gennemsnit", DataQuality.INSUFFICIENT, "For lidt bold"),
            StatResult("left", "Oftere i venstre tredjedel", "ja", "", 1, DataCategory.INTERPRETATION,
                       "regel", DataQuality.UNCERTAIN),
        ])
        for scope, value, name in [("all", None, "heatmap_all.png"), ("team", "home", "heatmap_home.png"),
                                   ("team", "away", "heatmap_away.png"), ("track", 1, "heatmap_track_1.png")]:
            p = out / name
            cv2.imwrite(str(p), np.zeros((40, 64, 3), np.uint8))
            repo.add_heatmap(conn, run_id, scope, value, p)
        report = out / "report.md"
        report.write_text("# Rapport\n\nTekst.\n\n![Alle spillere](heatmap_all.png)\n", encoding="utf-8")
        annotated = out / "annotated.mp4"
        _write_video(annotated)
        repo.update_run(conn, run_id, status=AnalysisStatus.DONE, progress=1.0, message="Færdig",
                        output_dir=str(out), annotated_video_path=str(annotated), report_path=str(report))
        repo.add_event(conn, mid, EventSuggestion("bold_ikke_synlig", 0.2, 0.8, None, "gab_i_detektioner_v1"),
                       run_id=run_id)
        repo.add_event(conn, mid, EventSuggestion("skud", 1.0, 1.0, None, "manuel",
                                                  ValidationStatus.MANUAL, team="home",
                                                  description="Skud på mål"), run_id=run_id)
    finally:
        conn.close()
    return settings, calls, mid, run_id


def _page_script(module_name: str) -> None:
    import importlib

    from config import load_settings

    importlib.import_module(f"src.ui.{module_name}").render(load_settings())


def _run_page(module_name: str, match_id: int | None) -> AppTest:
    at = AppTest.from_function(_page_script, args=(module_name,), default_timeout=TIMEOUT)
    if match_id is not None:
        at.session_state["match_id"] = match_id
    return at.run()


def _assert_ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


# --------------------------------------------------------------------------- tests


def test_app_default_page_empty(env):
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    _assert_ok(at)
    assert any(t.value == "Kampe" for t in at.title)


def test_app_with_data(populated):
    _settings, _calls, mid, _run = populated
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    _assert_ok(at)
    assert at.session_state["match_id"] == mid


def test_create_match_via_form(env):
    settings, _calls = env
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    at.text_input[0].input("Brøndby")
    at.text_input[1].input("FCK")
    at.button[0].click().run()
    _assert_ok(at)
    conn = get_connection(settings.database_path)
    try:
        matches = repo.list_matches(conn)
    finally:
        conn.close()
    assert [(m["home_team"], m["away_team"]) for m in matches] == [("Brøndby", "FCK")]
    assert at.session_state["match_id"] == matches[0]["id"]


def test_create_match_validation_error(env):
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    at.text_input[0].input("AGF")
    at.text_input[1].input("agf")
    at.button[0].click().run()
    _assert_ok(at)
    assert any("samme navn" in e.value for e in at.error)


@pytest.mark.parametrize("module_name", PAGES)
def test_pages_without_match(env, module_name):
    at = _run_page(module_name, None)
    _assert_ok(at)


@pytest.mark.parametrize("module_name", PAGES)
def test_pages_with_match_but_no_analysis(env, module_name):
    settings, _ = env
    conn = get_connection(settings.database_path)
    try:
        mid = repo.create_match(conn, "AGF", "FCM", "2026-05-01")
    finally:
        conn.close()
    at = _run_page(module_name, mid)
    _assert_ok(at)


@pytest.mark.parametrize("module_name", PAGES)
def test_pages_with_finished_run(populated, module_name):
    _settings, _calls, mid, _run = populated
    at = _run_page(module_name, mid)
    _assert_ok(at)


def test_start_analysis_uses_launcher(populated):
    settings, calls, mid, _run = populated
    at = _run_page("page_upload", mid)
    start = next(b for b in at.button if "Start analyse" in b.label)
    start.click().run()
    _assert_ok(at)
    assert calls.started and calls.started[0][0] == mid
    assert set(calls.started[0][1]) == {"sample_fps", "imgsz", "device", "max_seconds"}
    # Nu kører en analyse: startknappen er deaktiveret, og stopknappen findes.
    start = next(b for b in at.button if "Start analyse" in b.label)
    assert start.disabled
    stop = next(b for b in at.button if "Stop analyse" in b.label)
    stop.click().run()
    _assert_ok(at)
    assert calls.cancelled


def test_recompute_button(populated):
    _settings, calls, mid, run_id = populated
    at = _run_page("page_teams", mid)
    next(b for b in at.button if "Genberegn" in b.label).click().run()
    _assert_ok(at)
    assert calls.recomputed == [run_id]


def test_swap_teams(populated):
    settings, _calls, mid, run_id = populated
    at = _run_page("page_teams", mid)
    next(b for b in at.button if "Byt" in b.label).click().run()
    _assert_ok(at)
    conn = get_connection(settings.database_path)
    try:
        tracks = repo.get_tracks_df(conn, run_id)
    finally:
        conn.close()
    assert dict(zip(tracks["track_id"], tracks["team"])) == {1: "away", 2: "home", 3: "away", 4: "home", 5: "other"}


def test_confirm_event(populated):
    settings, _calls, mid, _run = populated
    at = _run_page("page_events", mid)
    next(b for b in at.button if "Bekræft" in b.label).click().run()
    _assert_ok(at)
    conn = get_connection(settings.database_path)
    try:
        statuses = {e["event_type"]: e["validation_status"] for e in repo.list_events(conn, mid)}
    finally:
        conn.close()
    assert statuses["bold_ikke_synlig"] == ValidationStatus.CONFIRMED.value


def test_delete_match(populated):
    settings, calls, mid, _run = populated
    at = _run_page("page_matches", mid)
    at.checkbox[0].check().run()
    next(b for b in at.button if b.label == "Slet kamp").click().run()
    _assert_ok(at)
    conn = get_connection(settings.database_path)
    try:
        assert repo.get_match(conn, mid) is None
    finally:
        conn.close()
    assert calls.deleted and str(settings.videos_dir / str(mid)) in calls.deleted[0]
