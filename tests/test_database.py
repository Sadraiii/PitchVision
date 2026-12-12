"""Tests for src/database (db.py + repositories.py)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.errors import NotFoundError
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
from src.database.db import (
    SCHEMA_VERSION,
    connect,
    get_connection,
    get_schema_version,
    init_db,
)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "database" / "football.db"
    init_db(path)
    return path


@pytest.fixture()
def conn(db_path: Path):
    c = get_connection(db_path)
    yield c
    c.close()


def _meta(path: str = "/x/v.mp4") -> VideoMetadata:
    return VideoMetadata(path=path, width=1280, height=720, fps=25.0, frame_count=250,
                         duration_s=10.0, codec="avc1", file_size_bytes=12345)


def _match_with_run(conn) -> tuple[int, int, int]:
    mid = repo.create_match(conn, "AGF", "FCM", "2026-05-01")
    vid = repo.add_video(conn, mid, "/data/videos/1/kamp.mp4", "kamp.mp4", _meta())
    rid = repo.create_run(conn, mid, vid, {"sample_fps": 5.0, "path": Path("/a")})
    return mid, vid, rid


# ------------------------------------------------------------------ db


def test_connection_pragmas(conn) -> None:
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000


def test_init_db_idempotent(db_path: Path) -> None:
    init_db(db_path)
    init_db(db_path)
    with connect(db_path) as c:
        assert get_schema_version(c) == SCHEMA_VERSION
        assert c.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 1
        tables = {r["name"] for r in c.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"matches", "videos", "analysis_runs", "detections", "tracks", "events",
            "statistics", "manual_corrections", "heatmaps", "schema_version"} <= tables


def test_connect_commits_and_rolls_back(db_path: Path) -> None:
    with connect(db_path) as c:
        repo.create_match(c, "A", "B", None)
    with pytest.raises(RuntimeError):
        with connect(db_path) as c:
            repo.create_match(c, "C", "D", None)
            raise RuntimeError("boom")
    with connect(db_path) as c:
        assert [m["home_team"] for m in repo.list_matches(c)] == ["A"]


# ------------------------------------------------------------------ matches


def test_match_crud(conn) -> None:
    mid = repo.create_match(conn, "AGF", "FCM", "2026-05-01", competition="Superliga",
                            duration_min=90, notes="test")
    m = repo.get_match(conn, mid)
    assert m is not None and m["home_team"] == "AGF" and m["competition"] == "Superliga"
    assert m["created_at"].endswith("+00:00")

    repo.update_match(conn, mid, notes="ændret", away_team="Brøndby")
    m2 = repo.get_match(conn, mid)
    assert m2["notes"] == "ændret" and m2["away_team"] == "Brøndby"

    matches = repo.list_matches(conn)
    assert len(matches) == 1
    assert matches[0]["latest_run_status"] is None and matches[0]["video_filename"] is None

    with pytest.raises(NotFoundError):
        repo.update_match(conn, 999, notes="x")
    assert repo.get_match(conn, 999) is None


def test_list_matches_includes_latest_run_and_video(conn) -> None:
    mid, vid, rid1 = _match_with_run(conn)
    rid2 = repo.create_run(conn, mid, vid, {})
    repo.update_run(conn, rid2, status=AnalysisStatus.RUNNING, progress=0.4)
    m = repo.list_matches(conn)[0]
    assert m["latest_run_id"] == rid2 and rid2 > rid1
    assert m["latest_run_status"] == "i_gang"
    assert m["latest_run_progress"] == pytest.approx(0.4)
    assert m["video_filename"] == "kamp.mp4"


def test_delete_match_cascades_and_returns_paths(conn) -> None:
    mid, vid, rid = _match_with_run(conn)
    repo.update_run(conn, rid, output_dir="/data/processed/1/run_1",
                    report_path="/data/processed/1/run_1/report.md")
    repo.insert_detections(conn, rid, [Detection(0, 0.0, "player", 0.9, 1, 2, 3, 4, 7)])
    repo.upsert_tracks(conn, rid, [{"track_id": 7}])
    repo.add_event(conn, mid, EventSuggestion("skud", 1.0, 2.0, None, "manuel"), run_id=rid)
    repo.replace_statistics(conn, rid, [StatResult(
        "k", "K", 1, "", 1, DataCategory.OBSERVED, "m", DataQuality.GOOD)])
    repo.add_heatmap(conn, rid, "all", None, "/data/processed/1/run_1/heatmap_all.png")
    repo.set_track_team(conn, rid, 7, "home", mid)

    paths = repo.delete_match(conn, mid)
    assert paths == ["/data/videos/1/kamp.mp4", "/data/processed/1/run_1"]
    assert repo.get_match(conn, mid) is None
    for table in ("videos", "analysis_runs", "detections", "tracks", "events",
                  "statistics", "heatmaps", "manual_corrections"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    with pytest.raises(NotFoundError):
        repo.delete_match(conn, mid)


# ------------------------------------------------------------------ videos + runs


def test_video_roundtrip(conn) -> None:
    mid = repo.create_match(conn, "A", "B", None)
    assert repo.get_video_for_match(conn, mid) is None
    repo.add_video(conn, mid, Path("/v/1.mp4"), "1.mp4", _meta())
    v2 = repo.add_video(conn, mid, "/v/2.mp4", "2.mp4", _meta())
    v = repo.get_video_for_match(conn, mid)
    assert v["id"] == v2 and v["fps"] == 25.0 and v["frame_count"] == 250


def test_run_lifecycle(conn) -> None:
    mid, vid, rid = _match_with_run(conn)
    run = repo.get_run(conn, rid)
    assert run["status"] == "afventer" and run["progress"] == 0.0
    assert run["settings"] == {"sample_fps": 5.0, "path": "/a"}
    assert repo.get_latest_finished_run(conn, mid) is None

    repo.update_run(conn, rid, status=AnalysisStatus.RUNNING, pid=1234, message="Kører")
    run = repo.get_run(conn, rid)
    assert run["status"] == "i_gang" and run["started_at"] is not None and run["pid"] == 1234

    repo.update_run(conn, rid, progress=0.5, output_dir=Path("/out"))
    assert repo.get_run(conn, rid)["output_dir"] == "/out"

    repo.update_run(conn, rid, status=AnalysisStatus.DONE, progress=1.0)
    run = repo.get_run(conn, rid)
    assert run["status"] == "faerdig" and run["finished_at"] is not None
    assert repo.get_latest_finished_run(conn, mid)["id"] == rid

    rid2 = repo.create_run(conn, mid, vid, {})
    repo.update_run(conn, rid2, status="fejlet", error="Fejl")
    assert repo.get_latest_run(conn, mid)["id"] == rid2
    assert repo.get_latest_finished_run(conn, mid)["id"] == rid
    assert [r["id"] for r in repo.list_runs(conn, mid)] == [rid2, rid]

    with pytest.raises(NotFoundError):
        repo.update_run(conn, 999, progress=0.1)


def test_whitelist_rejects_bad_fields(conn) -> None:
    mid, _, rid = _match_with_run(conn)
    eid = repo.add_event(conn, mid, EventSuggestion("skud", 1.0, 2.0, None, "manuel"))
    with pytest.raises(ValueError):
        repo.update_run(conn, rid, **{"status = 'x'; DROP TABLE matches; --": 1})
    with pytest.raises(ValueError):
        repo.update_run(conn, rid, id=5)
    with pytest.raises(ValueError):
        repo.update_match(conn, mid, created_at="x")
    with pytest.raises(ValueError):
        repo.update_event(conn, eid, mid, created_at="x")
    assert repo.get_match(conn, mid) is not None


def test_mark_stale_runs_failed(conn) -> None:
    mid, vid, rid_dead = _match_with_run(conn)
    rid_alive = repo.create_run(conn, mid, vid, {})
    rid_nopid = repo.create_run(conn, mid, vid, {})
    rid_pending = repo.create_run(conn, mid, vid, {})
    repo.update_run(conn, rid_dead, status=AnalysisStatus.RUNNING, pid=111)
    repo.update_run(conn, rid_alive, status=AnalysisStatus.RUNNING, pid=222)
    repo.update_run(conn, rid_nopid, status=AnalysisStatus.RUNNING)

    n = repo.mark_stale_runs_failed(conn, lambda pid: pid == 222)
    assert n == 2
    dead = repo.get_run(conn, rid_dead)
    assert dead["status"] == "fejlet" and dead["error"] and dead["finished_at"]
    assert repo.get_run(conn, rid_nopid)["status"] == "fejlet"
    assert repo.get_run(conn, rid_alive)["status"] == "i_gang"
    assert repo.get_run(conn, rid_pending)["status"] == "afventer"
    assert repo.mark_stale_runs_failed(conn, lambda pid: pid == 222) == 0


# ------------------------------------------------------------------ detections


def test_detections_roundtrip(conn) -> None:
    _, _, rid = _match_with_run(conn)
    dets = [
        Detection(frame_index=f, timestamp_s=f / 25.0, class_name="player", confidence=0.8,
                  x1=10.0, y1=20.0, x2=30.0, y2=60.0, track_id=f % 3)
        for f in range(12_000, 0, -1)  # omvendt rækkefølge -> sortering testes
    ]
    dets.append(Detection(5, 0.2, "ball", 0.3, 1, 1, 2, 2, None))
    n = repo.insert_detections(conn, rid, iter(dets))
    assert n == 12_001

    df = repo.get_detections_df(conn, rid)
    assert list(df.columns) == repo.DETECTION_COLUMNS
    assert len(df) == 12_001
    assert df["frame_index"].is_monotonic_increasing
    assert df["track_id"].dtype == np.float64
    assert df["track_id"].isna().sum() == 1
    ball = df[df["class_name"] == "ball"].iloc[0]
    assert np.isnan(ball["track_id"]) and ball["frame_index"] == 5


def test_detections_empty_df(conn) -> None:
    _, _, rid = _match_with_run(conn)
    assert repo.insert_detections(conn, rid, []) == 0
    df = repo.get_detections_df(conn, rid)
    assert df.empty and list(df.columns) == repo.DETECTION_COLUMNS
    assert df["track_id"].dtype == np.float64


# ------------------------------------------------------------------ tracks


def test_tracks_upsert_and_manual_team(conn) -> None:
    mid, _, rid = _match_with_run(conn)
    repo.upsert_tracks(conn, rid, [
        {"track_id": 1, "first_s": 0.0, "last_s": 5.0, "n_detections": 20, "mean_conf": 0.7,
         "team": "home", "team_confidence": 0.8},
        {"track_id": np.int64(2), "first_s": 1.0, "last_s": 3.0, "n_detections": 8,
         "mean_conf": 0.6, "team": "away", "team_confidence": 0.6},
    ])
    df = repo.get_tracks_df(conn, rid)
    assert list(df.columns) == repo.TRACK_COLUMNS
    assert df["track_id"].tolist() == [1, 2]
    assert (df["team_source"] == "auto").all()

    repo.set_track_team(conn, rid, 2, "home", mid)
    # re-upsert (fx ved genberegning) må ikke overskrive manuel rettelse
    repo.upsert_tracks(conn, rid, [
        {"track_id": 1, "first_s": 0.0, "last_s": 6.0, "n_detections": 25, "mean_conf": 0.7,
         "team": "away", "team_confidence": 0.9},
        {"track_id": 2, "first_s": 1.0, "last_s": 4.0, "n_detections": 9, "mean_conf": 0.6,
         "team": "away", "team_confidence": 0.5},
    ])
    df = repo.get_tracks_df(conn, rid).set_index("track_id")
    assert df.loc[1, "team"] == "away" and df.loc[1, "last_s"] == 6.0
    assert df.loc[2, "team"] == "home" and df.loc[2, "team_source"] == "manuel"
    assert df.loc[2, "n_detections"] == 9

    corr = repo.list_corrections(conn, mid)
    assert len(corr) == 1
    c = corr[0]
    assert (c["entity_type"], c["entity_id"], c["field"], c["old_value"], c["new_value"],
            c["run_id"]) == ("track", 2, "team", "away", "home", rid)

    with pytest.raises(NotFoundError):
        repo.set_track_team(conn, rid, 99, "home", mid)


# ------------------------------------------------------------------ events


def test_events_add_update_reject_filter(conn) -> None:
    mid, _, rid = _match_with_run(conn)
    e_late = repo.add_event(conn, mid, EventSuggestion(
        "bold_ikke_synlig", 30.0, 40.0, 0.5, "regel", ValidationStatus.AUTO), run_id=rid)
    e_early = repo.add_event(conn, mid, EventSuggestion(
        "skud", 5.0, 6.0, None, "manuel", ValidationStatus.MANUAL, team="home", track_id=3,
        description="Skud på mål"))
    events = repo.list_events(conn, mid)
    assert [e["id"] for e in events] == [e_early, e_late]
    assert events[0]["validation_status"] == "manuel" and events[0]["team"] == "home"

    repo.update_event(conn, e_early, mid, description="Skud over mål", start_s=5.5)
    ev = repo.get_event(conn, e_early)
    assert ev["description"] == "Skud over mål" and ev["start_s"] == 5.5

    repo.update_event(conn, e_late, mid, validation_status=ValidationStatus.REJECTED)
    assert [e["id"] for e in repo.list_events(conn, mid, include_rejected=False)] == [e_early]
    assert len(repo.list_events(conn, mid, include_rejected=True)) == 2

    corr = repo.list_corrections(conn, mid)
    assert {(c["field"], c["old_value"], c["new_value"]) for c in corr} == {
        ("description", "Skud på mål", "Skud over mål"),
        ("start_s", "5.0", "5.5"),
        ("validation_status", "automatisk", "afvist"),
    }
    assert all(c["entity_type"] == "event" for c in corr)

    with pytest.raises(NotFoundError):
        repo.update_event(conn, e_early, mid + 1, description="x")

    e_auto = repo.add_event(conn, mid, EventSuggestion("bold_ikke_synlig", 50, 60, None, "r"),
                            run_id=rid)
    assert repo.delete_auto_events_for_run(conn, rid) == 1
    assert repo.get_event(conn, e_auto) is None
    assert repo.get_event(conn, e_late) is not None  # afvist bevares
    repo.delete_event(conn, e_early)
    assert repo.get_event(conn, e_early) is None


# ------------------------------------------------------------------ statistics + heatmaps


def test_statistics_roundtrip(conn) -> None:
    _, _, rid = _match_with_run(conn)
    stats = [
        StatResult("frames", "Analyserede frames", 50, "frames", 1, DataCategory.OBSERVED,
                   "optælling", DataQuality.GOOD),
        StatResult("ball_share", "Boldandel", np.float64(0.123), "%", 1, DataCategory.COMPUTED,
                   "andel", DataQuality.UNCERTAIN, note="lav", team="home"),
        StatResult("possession", "Boldbesiddelse", None, "%", 2, DataCategory.COMPUTED,
                   "n/a", DataQuality.INSUFFICIENT),
        StatResult("side", "Side", "venstre", "", 1, DataCategory.INTERPRETATION,
                   "regel", DataQuality.UNCERTAIN),
    ]
    repo.replace_statistics(conn, rid, stats)
    repo.replace_statistics(conn, rid, stats)  # erstatter, dublerer ikke
    rows = repo.get_statistics(conn, rid)
    assert [r["key"] for r in rows] == ["frames", "ball_share", "possession", "side"]
    assert rows[0]["value"] == 50.0
    assert rows[1]["value"] == pytest.approx(0.123) and rows[1]["team"] == "home"
    assert rows[2]["value"] is None and rows[2]["quality"] == "utilstraekkelig"
    assert rows[3]["value"] == "venstre" and rows[3]["value_num"] is None
    assert rows[3]["category"] == "fortolkning"
    repo.replace_statistics(conn, rid, [])
    assert repo.get_statistics(conn, rid) == []


def test_heatmaps(conn) -> None:
    _, _, rid = _match_with_run(conn)
    repo.add_heatmap(conn, rid, "all", None, Path("/o/heatmap_all.png"))
    repo.add_heatmap(conn, rid, "track", 7, "/o/heatmap_track_7.png")
    hms = repo.list_heatmaps(conn, rid)
    assert [(h["scope"], h["scope_value"]) for h in hms] == [("all", None), ("track", "7")]
    assert repo.delete_heatmaps_for_run(conn, rid) == 2


# ------------------------------------------------------------------ concurrency


def test_concurrent_connections_write(db_path: Path) -> None:
    c1 = get_connection(db_path)
    c2 = get_connection(db_path)
    try:
        mid, vid, rid = _match_with_run(c1)
        # c2 (fx UI) læser mens c1 (fx pipeline) skriver i en åben transaktion
        c1.execute("BEGIN")
        repo.update_run(c1, rid, progress=0.3)
        assert repo.get_run(c2, rid)["progress"] == 0.0  # WAL: læser ser commit'et snapshot
        c1.commit()
        assert repo.get_run(c2, rid)["progress"] == pytest.approx(0.3)
        repo.update_match(c2, mid, notes="fra UI")
        assert repo.get_match(c1, mid)["notes"] == "fra UI"
    finally:
        c1.close()
        c2.close()

    errors: list[BaseException] = []

    def writer(prefix: str) -> None:
        try:
            c = get_connection(db_path)
            try:
                for i in range(50):
                    with connect(db_path) as tx:
                        repo.create_match(tx, f"{prefix}{i}", "X", None)
                    repo.update_run(c, rid, progress=i / 50)
            finally:
                c.close()
        except BaseException as exc:  # pragma: no cover - fejl rapporteres nedenfor
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(p,)) for p in ("a", "b", "c")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    with connect(db_path) as c:
        assert len(repo.list_matches(c)) == 151
