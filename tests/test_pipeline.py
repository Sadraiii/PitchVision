"""Tests for src/pipeline (storage, launcher, analysis_runner, recompute, run_analysis).

Ingen YOLO-vægte eller netværk: trackeren erstattes af en falsk klasse, der
returnerer de kendte rektangler fra en syntetisk video.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import signal
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import load_settings
from src.core.errors import NotFoundError, VideoValidationError
from src.core.types import (
    CLASS_BALL,
    CLASS_PLAYER,
    TEAM_AWAY,
    TEAM_HOME,
    AnalysisStatus,
    Detection,
)
from src.database import repositories as repo
from src.database.db import get_connection, init_db
from src.pipeline import analysis_runner, launcher, storage
from src.pipeline.recompute import recompute_after_corrections
from src.video.video_loader import read_metadata

# ---------------------------------------------------------------------- syntetisk video

W, H, FPS, N_FRAMES = 320, 240, 25, 75
BOX_W, BOX_H = 18, 36
GREEN = (40, 140, 40)
RED = (30, 30, 220)
BLUE = (220, 60, 30)
# (track_id, farve, start-x, start-y, dx pr. frame)
PLAYERS = [
    (1, RED, 20, 30, 1.0),
    (2, RED, 60, 120, 0.8),
    (3, RED, 100, 180, 0.6),
    (4, BLUE, 200, 40, -1.0),
    (5, BLUE, 240, 110, -0.8),
    (6, BLUE, 280, 170, -0.6),
]


def player_boxes(frame_index: int) -> list[tuple[int, tuple[int, int, int], int, int, int, int]]:
    out = []
    for tid, color, x0, y0, dx in PLAYERS:
        x1 = int(round(x0 + dx * frame_index * 0.5))
        y1 = y0
        out.append((tid, color, x1, y1, x1 + BOX_W, y1 + BOX_H))
    return out


def ball_box(frame_index: int) -> tuple[int, int, int, int]:
    cx = 40 + 3 * frame_index
    return (cx - 3, 100, cx + 3, 106)


def make_video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened()
    for i in range(N_FRAMES):
        img = np.full((H, W, 3), GREEN, dtype=np.uint8)
        for _tid, color, x1, y1, x2, y2 in player_boxes(i):
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            # mørke shorts nederst
            cv2.rectangle(img, (x1, y2 - 8), (x2, y2), (20, 20, 20), -1)
        bx1, by1, bx2, by2 = ball_box(i)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (255, 255, 255), -1)
        writer.write(img)
    writer.release()
    return path


class FakeTracker:
    """Erstatning for PlayerTracker: returnerer de kendte bokse med stabile ID'er."""

    instances: list["FakeTracker"] = []

    def __init__(self, model_path, device="auto", **kwargs) -> None:  # noqa: ANN001
        self.model_path = model_path
        self.device = "cpu"
        self.kwargs = kwargs
        self.calls = 0
        FakeTracker.instances.append(self)

    def update(self, frame) -> list[Detection]:  # noqa: ANN001
        self.calls += 1
        fi, ts = int(frame.frame_index), float(frame.timestamp_s)
        dets = [
            Detection(fi, ts, CLASS_PLAYER, 0.9, float(x1), float(y1), float(x2), float(y2), tid)
            for tid, _c, x1, y1, x2, y2 in player_boxes(fi)
        ]
        if self.calls % 2 == 0:
            bx1, by1, bx2, by2 = ball_box(fi)
            dets.append(Detection(fi, ts, CLASS_BALL, 0.5, float(bx1), float(by1), float(bx2),
                                  float(by2), None))
        return dets


# ---------------------------------------------------------------------- fixtures


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FMA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FMA_MODELS_DIR", str(tmp_path / "models"))
    s = load_settings(tmp_path)
    s.ensure_dirs()
    init_db(s.database_path)
    return s


@pytest.fixture()
def conn(settings):
    c = get_connection(settings.database_path)
    yield c
    c.close()


@pytest.fixture()
def fake_tracker(monkeypatch: pytest.MonkeyPatch):
    FakeTracker.instances = []
    monkeypatch.setattr(analysis_runner, "PlayerTracker", FakeTracker)
    return FakeTracker


def _register_match_with_video(conn, settings) -> tuple[int, int, Path]:
    match_id = repo.create_match(conn, "Rød FC", "Blå IF", "2026-05-01")
    video_path = make_video(settings.videos_dir / str(match_id) / "kamp.mp4")
    meta = read_metadata(video_path)
    video_id = repo.add_video(conn, match_id, str(video_path), "kamp.mp4", meta)
    return match_id, video_id, video_path


def _create_run(conn, settings, match_id: int, video_id: int, overrides=None) -> int:
    run_id = repo.create_run(conn, match_id, video_id,
                             launcher.build_run_settings(settings, overrides or {"sample_fps": 5}))
    out = settings.processed_dir / str(match_id) / f"run_{run_id}"
    repo.update_run(conn, run_id, output_dir=str(out))
    return run_id


@pytest.fixture()
def finished_run(settings, conn, fake_tracker):
    match_id, video_id, video_path = _register_match_with_video(conn, settings)
    run_id = _create_run(conn, settings, match_id, video_id)
    analysis_runner.run_analysis(run_id, settings)
    return {"match_id": match_id, "video_id": video_id, "run_id": run_id, "video_path": video_path}


def _stat_value(conn, run_id: int, key: str):
    for row in repo.get_statistics(conn, run_id):
        if row["key"] == key:
            return row["value"]
    raise KeyError(key)


# ---------------------------------------------------------------------- storage


class TestSaveUploadedVideo:
    def test_writes_into_match_dir(self, settings):
        p = storage.save_uploaded_video(7, "Min Kamp.mp4", io.BytesIO(b"abc123"), settings)
        assert p.parent == settings.videos_dir / "7"
        assert p.read_bytes() == b"abc123"

    def test_never_overwrites(self, settings):
        p1 = storage.save_uploaded_video(1, "kamp.mp4", io.BytesIO(b"first"), settings)
        p2 = storage.save_uploaded_video(1, "kamp.mp4", io.BytesIO(b"second"), settings)
        assert p1 != p2
        assert p2.name == "kamp_1.mp4"
        assert p1.read_bytes() == b"first"
        assert p2.read_bytes() == b"second"

    def test_rejects_bad_extension(self, settings):
        with pytest.raises(VideoValidationError):
            storage.save_uploaded_video(1, "virus.exe", io.BytesIO(b"x"), settings)
        with pytest.raises(VideoValidationError):
            storage.save_uploaded_video(1, "../../etc/passwd", io.BytesIO(b"x"), settings)
        assert not any((settings.videos_dir / "1").glob("*"))

    def test_path_traversal_name_stays_inside_match_dir(self, settings):
        p = storage.save_uploaded_video(3, "../../../evil.mp4", io.BytesIO(b"x"), settings)
        assert p.resolve().parent == (settings.videos_dir / "3").resolve()
        assert ".." not in p.name
        p2 = storage.save_uploaded_video(3, "..\\..\\windows\\evil2.mp4", io.BytesIO(b"x"), settings)
        assert p2.resolve().parent == (settings.videos_dir / "3").resolve()
        assert not (settings.data_dir.parent / "evil.mp4").exists()

    def test_enforces_max_upload_and_removes_partial(self, settings, monkeypatch):
        small = dataclasses.replace(settings, max_upload_mb=1)
        monkeypatch.setattr(storage, "CHUNK_SIZE", 256 * 1024)
        data = b"\0" * (2 * 1024 * 1024)
        with pytest.raises(VideoValidationError, match="for stor"):
            storage.save_uploaded_video(2, "stor.mp4", io.BytesIO(data), small)
        assert list((settings.videos_dir / "2").glob("*")) == []

    def test_removes_partial_file_on_read_error(self, settings):
        class Broken(io.BytesIO):
            def __init__(self) -> None:
                super().__init__(b"")
                self.n = 0

            def read(self, size=-1):  # noqa: ANN001
                self.n += 1
                if self.n == 1:
                    return b"partial"
                raise OSError("disk fejl")

        with pytest.raises(VideoValidationError):
            storage.save_uploaded_video(4, "kamp.mp4", Broken(), settings)
        assert list((settings.videos_dir / "4").glob("*")) == []

    def test_empty_file_rejected(self, settings):
        with pytest.raises(VideoValidationError, match="tom"):
            storage.save_uploaded_video(5, "tom.mp4", io.BytesIO(b""), settings)
        assert list((settings.videos_dir / "5").glob("*")) == []


class TestDeleteMatchFiles:
    def test_deletes_files_and_dirs_inside_data_dir(self, settings):
        f = settings.videos_dir / "1" / "a.mp4"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        d = settings.processed_dir / "1" / "run_1"
        d.mkdir(parents=True)
        (d / "report.md").write_text("r")
        deleted = storage.delete_match_files([str(f), str(d), "", str(settings.videos_dir / "nope")], settings)
        assert set(deleted) == {str(f), str(d)}
        assert not f.exists() and not d.exists()

    def test_refuses_outside_and_data_dir_itself(self, settings, tmp_path_factory):
        outside_dir = tmp_path_factory.mktemp("outside")
        outside = outside_dir / "keep.txt"
        outside.write_text("keep")
        traversal = settings.data_dir / ".." / outside_dir.name / "keep.txt"
        deleted = storage.delete_match_files(
            [str(outside), str(traversal), str(settings.data_dir), str(settings.data_dir) + "/"], settings)
        assert deleted == []
        assert outside.exists()
        assert settings.data_dir.exists() and settings.videos_dir.exists()


# ---------------------------------------------------------------------- launcher


class TestLauncher:
    def test_build_run_settings_defaults_and_overrides(self, settings):
        rs = launcher.build_run_settings(settings)
        assert rs["model_name"] == settings.model_name
        assert rs["sample_fps"] == settings.sample_fps
        assert rs["imgsz"] == settings.imgsz
        assert rs["max_seconds"] is None
        rs2 = launcher.build_run_settings(settings, {"sample_fps": 2, "max_seconds": 10, "bogus": 1})
        assert rs2["sample_fps"] == 2 and rs2["max_seconds"] == 10
        assert "bogus" not in rs2
        assert set(rs2) == set(rs)

    def test_is_process_alive(self):
        import os

        assert launcher.is_process_alive(os.getpid())
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        assert not launcher.is_process_alive(proc.pid)
        assert not launcher.is_process_alive(0)
        assert not launcher.is_process_alive(-5)

    def test_start_without_video_raises(self, settings, conn):
        match_id = repo.create_match(conn, "A", "B", "2026-01-01")
        with pytest.raises(NotFoundError):
            launcher.start_analysis_process(match_id, settings)
        assert repo.get_latest_run(conn, match_id) is None

    def test_start_and_cancel_with_fake_popen(self, settings, conn, monkeypatch):
        match_id, video_id, _ = _register_match_with_video(conn, settings)
        calls: list[tuple] = []

        class FakePopen:
            pid = 987654

            def __init__(self, cmd, **kwargs) -> None:  # noqa: ANN001
                calls.append((cmd, kwargs))
                self.terminated = False

            def poll(self):
                return 0 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

        monkeypatch.setattr(launcher.subprocess, "Popen", FakePopen)
        monkeypatch.setattr(launcher, "_PROCESSES", {})
        run_id = launcher.start_analysis_process(match_id, settings, {"sample_fps": 2, "imgsz": 640})

        assert len(calls) == 1
        cmd, kwargs = calls[0]
        assert "src.pipeline.run_analysis" in cmd and str(run_id) in cmd
        assert kwargs["env"]["FMA_DATA_DIR"] == str(settings.data_dir)

        run = repo.get_run(conn, run_id)
        assert run["video_id"] == video_id
        assert run["settings"]["sample_fps"] == 2
        assert run["settings"]["imgsz"] == 640
        assert run["settings"]["model_name"] == settings.model_name
        assert run["pid"] == FakePopen.pid
        out = Path(run["output_dir"])
        assert out.is_dir() and out == settings.processed_dir / str(match_id) / f"run_{run_id}"

        assert launcher.cancel_run(run_id, settings) is True
        run = repo.get_run(conn, run_id)
        assert run["status"] == AnalysisStatus.FAILED.value == "fejlet"
        assert "afbrudt" in run["error"]
        assert launcher._PROCESSES[FakePopen.pid].terminated
        # En allerede afbrudt kørsel kan ikke afbrydes igen
        assert launcher.cancel_run(run_id, settings) is False


# ---------------------------------------------------------------------- analysis_runner


class TestRunAnalysis:
    def test_end_to_end_with_fake_tracker(self, settings, conn, finished_run):
        run_id = finished_run["run_id"]
        run = repo.get_run(conn, run_id)
        assert run["status"] == "faerdig", run.get("error")
        assert run["progress"] == pytest.approx(1.0)
        assert run["settings"]["device_used"] == "cpu"
        assert run["settings"]["frames_analysed"] == 15

        df = repo.get_detections_df(conn, run_id)
        assert len(df) > 0
        assert set(df["class_name"]) == {CLASS_PLAYER, CLASS_BALL}

        tracks = repo.get_tracks_df(conn, run_id).set_index("track_id")
        assert len(tracks) == 6
        red_teams = {tracks.loc[t, "team"] for t in (1, 2, 3)}
        blue_teams = {tracks.loc[t, "team"] for t in (4, 5, 6)}
        assert len(red_teams) == 1 and len(blue_teams) == 1
        assert red_teams | blue_teams == {TEAM_HOME, TEAM_AWAY}

        out = Path(run["output_dir"])
        colors = json.loads((out / "team_colors.json").read_text(encoding="utf-8"))
        assert set(colors["team_colors_bgr"]) == {TEAM_HOME, TEAM_AWAY}

        annotated = Path(run["annotated_video_path"])
        assert annotated.exists()
        cap = cv2.VideoCapture(str(annotated))
        ok, frame = cap.read()
        cap.release()
        assert ok and frame.shape == (H, W, 3)

        report = Path(run["report_path"])
        assert report.exists()
        assert "Begrænsninger" in report.read_text(encoding="utf-8")

        assert len(repo.get_statistics(conn, run_id)) > 0
        assert _stat_value(conn, run_id, "team_tracks_home") == 3
        assert _stat_value(conn, run_id, "team_tracks_away") == 3
        heatmaps = repo.list_heatmaps(conn, run_id)
        assert {h["scope"] for h in heatmaps} >= {"all", "team", "track"}
        assert all(Path(h["file_path"]).exists() for h in heatmaps)
        # Originalvideoen er urørt
        assert finished_run["video_path"].exists()

    def test_missing_video_file_marks_failed(self, settings, conn, fake_tracker):
        match_id, video_id, video_path = _register_match_with_video(conn, settings)
        run_id = _create_run(conn, settings, match_id, video_id)
        video_path.unlink()
        analysis_runner.run_analysis(run_id, settings)  # må ikke rejse
        run = repo.get_run(conn, run_id)
        assert run["status"] == "fejlet"
        assert run["error"] and run["error"].strip()
        assert not run["error"].startswith("Uventet fejl"), run["error"]
        assert fake_tracker.instances == []

    def test_unknown_run_raises(self, settings):
        with pytest.raises(ValueError):
            analysis_runner.run_analysis(9999, settings)


# ---------------------------------------------------------------------- recompute


class TestRecompute:
    def test_recompute_after_team_correction(self, settings, conn, finished_run):
        run_id, match_id = finished_run["run_id"], finished_run["match_id"]
        tracks = repo.get_tracks_df(conn, run_id).set_index("track_id")
        old_team = tracks.loc[1, "team"]
        new_team = TEAM_AWAY if old_team == TEAM_HOME else TEAM_HOME
        before = {t: _stat_value(conn, run_id, f"team_tracks_{t}") for t in (TEAM_HOME, TEAM_AWAY)}

        repo.set_track_team(conn, run_id, 1, new_team, match_id)
        recompute_after_corrections(run_id, settings)

        after = {t: _stat_value(conn, run_id, f"team_tracks_{t}") for t in (TEAM_HOME, TEAM_AWAY)}
        assert after[old_team] == before[old_team] - 1
        assert after[new_team] == before[new_team] + 1
        assert repo.get_run(conn, run_id)["status"] == "faerdig"

    def test_recompute_requires_finished_run(self, settings, conn):
        match_id, video_id, _ = _register_match_with_video(conn, settings)
        run_id = _create_run(conn, settings, match_id, video_id)
        with pytest.raises(ValueError):
            recompute_after_corrections(run_id, settings)
        with pytest.raises(ValueError):
            recompute_after_corrections(12345, settings)


# ---------------------------------------------------------------------- CLI


class TestCli:
    def test_main_with_video(self, settings, fake_tracker, tmp_path_factory, capsys):
        from src.pipeline import run_analysis as cli

        src_dir = tmp_path_factory.mktemp("kilde")
        src = make_video(src_dir / "lokal_kamp.mp4")
        before = (src.read_bytes(), src.stat().st_mtime)

        old_handler = signal.getsignal(signal.SIGTERM)
        root = logging.getLogger()
        old_handlers, old_level = list(root.handlers), root.level
        try:
            rc = cli.main(["--video", str(src), "--home", "Rød", "--away", "Blå", "--sample-fps", "5"])
        finally:
            signal.signal(signal.SIGTERM, old_handler)
            # main() kalder setup_logging; fjern handlers så de ikke lækker til andre tests.
            for h in list(root.handlers):
                if h not in old_handlers:
                    root.removeHandler(h)
                    h.close()
            root.setLevel(old_level)
        assert rc == 0, capsys.readouterr().err
        assert (src.read_bytes(), src.stat().st_mtime) == before
        assert list(src_dir.iterdir()) == [src]

        conn = get_connection(settings.database_path)
        try:
            match = repo.list_matches(conn)[0]
            run = repo.get_latest_run(conn, int(match["id"]))
            video = repo.get_video_for_match(conn, int(match["id"]))
        finally:
            conn.close()
        assert run["status"] == "faerdig"
        assert Path(video["file_path"]).parent == settings.videos_dir / str(match["id"])
        assert Path(video["file_path"]) != src
        assert len(fake_tracker.instances) == 1
