"""Tests for src.video.frame_extractor og src.video.clip_exporter (syntetiske videoer)."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.video.clip_exporter as ce
from src.core.types import CLASS_BALL, CLASS_PLAYER, Detection, VideoMetadata
from src.video.clip_exporter import (
    AnnotatedVideoWriter,
    draw_detections,
    export_clip,
    ffmpeg_available,
    track_color,
)
from src.video.frame_extractor import compute_frame_step, count_sampled_frames, iter_frames
from src.video.video_loader import read_metadata

HAS_FFMPEG = shutil.which("ffmpeg") is not None or Path("/usr/bin/ffmpeg").exists()


def make_video(path: Path, n_frames: int = 50, fps: float = 25.0, size: tuple[int, int] = (64, 48)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(n_frames):
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[:, :, 1] = (i * 5) % 255
        writer.write(img)
    writer.release()
    return path


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    return make_video(tmp_path / "kamp.mp4", n_frames=50, fps=25.0)


@pytest.fixture()
def no_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ce, "find_ffmpeg", lambda: None)


# ---------- frame step ----------

@pytest.mark.parametrize(
    "video_fps,sample_fps,expected",
    [(25, None, 1), (25, 5, 5), (30, 5, 6), (25, 25, 1), (25, 50, 1), (25, 0, 1), (29.97, 10, 3), (0, 5, 1)],
)
def test_compute_frame_step(video_fps: float, sample_fps: float | None, expected: int) -> None:
    assert compute_frame_step(video_fps, sample_fps) == expected


def test_count_sampled_frames() -> None:
    meta = VideoMetadata("x", 10, 10, 25.0, 50, 2.0, "mp4v", 1)
    assert count_sampled_frames(meta, 5) == 10
    assert count_sampled_frames(meta, None) == 50
    meta2 = VideoMetadata("x", 10, 10, 25.0, 51, 2.04, "mp4v", 1)
    assert count_sampled_frames(meta2, 5) == 11


# ---------- iter_frames ----------

def test_iter_frames_all(video: Path) -> None:
    frames = list(iter_frames(video))
    assert len(frames) == 50
    assert frames[0].image.shape == (48, 64, 3)
    assert frames[0].image.dtype == np.uint8


def test_iter_frames_sampling(video: Path) -> None:
    frames = list(iter_frames(video, sample_fps=5))
    assert len(frames) == 10
    assert [f.frame_index for f in frames] == list(range(0, 50, 5))
    assert [f.timestamp_s for f in frames] == pytest.approx([i / 25 for i in range(0, 50, 5)])
    assert len(frames) == count_sampled_frames(read_metadata(video), 5)


def test_iter_frames_content_matches_index(video: Path) -> None:
    for f in iter_frames(video, sample_fps=5):
        # grøn kanal blev sat til i*5 – mp4v er tabsgivende, så tillad tolerance
        assert abs(int(f.image[:, :, 1].mean()) - (f.frame_index * 5) % 255) <= 6


def test_iter_frames_start_end(video: Path) -> None:
    frames = list(iter_frames(video, sample_fps=5, start_s=0.4, end_s=1.2))
    assert [f.frame_index for f in frames] == [10, 15, 20, 25]
    assert frames[0].timestamp_s == pytest.approx(0.4)
    assert all(0.4 <= f.timestamp_s < 1.2 for f in frames)


def test_iter_frames_max_frames(video: Path) -> None:
    frames = list(iter_frames(video, sample_fps=5, start_s=0.2, max_frames=3))
    assert [f.frame_index for f in frames] == [5, 10, 15]


def test_iter_frames_edge_cases(video: Path) -> None:
    assert list(iter_frames(video, end_s=0.0)) == []
    assert list(iter_frames(video, max_frames=0)) == []
    assert list(iter_frames(video, start_s=100.0)) == []


def test_iter_frames_unreadable(tmp_path: Path) -> None:
    from src.core.errors import VideoValidationError

    p = tmp_path / "x.mp4"
    p.write_bytes(b"ikke video")
    with pytest.raises(VideoValidationError):
        list(iter_frames(p))


# ---------- draw_detections ----------

def _dets() -> list[Detection]:
    return [
        Detection(0, 0.0, CLASS_PLAYER, 0.87, 10, 10, 60, 120, track_id=3),
        Detection(0, 0.0, CLASS_PLAYER, 0.55, 100, 20, 140, 110, track_id=None),
        Detection(0, 0.0, CLASS_BALL, 0.40, 150, 150, 160, 160, track_id=None),
        Detection(0, 0.0, CLASS_PLAYER, 0.9, -20, -20, 500, 500, track_id=7),  # uden for billedet
    ]


def test_draw_detections_returns_copy() -> None:
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    out = draw_detections(img, _dets())
    assert out is not img
    assert out.shape == img.shape and out.dtype == img.dtype
    assert img.sum() == 0  # original uændret
    assert out.sum() > 0


def test_draw_detections_track_colors_and_no_conf() -> None:
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    det = [Detection(0, 0.0, CLASS_PLAYER, 0.87, 10, 50, 60, 150, track_id=3)]
    out = draw_detections(img, det, track_colors={3: (255, 0, 0)}, show_conf=False)
    # venstre kant af boksen skal være blå (BGR)
    assert tuple(out[100, 10]) == (255, 0, 0)
    assert draw_detections(img, []).sum() == 0


def test_track_color_deterministic() -> None:
    assert track_color(5) == track_color(5)
    assert all(0 <= c <= 255 for c in track_color(5))


# ---------- AnnotatedVideoWriter ----------

def _write_frames(path: Path, n: int = 12, size: tuple[int, int] = (64, 48), **kw: object) -> AnnotatedVideoWriter:
    with AnnotatedVideoWriter(path, 10.0, size, **kw) as w:  # type: ignore[arg-type]
        for i in range(n):
            w.write(np.full((size[1], size[0], 3), i * 10, dtype=np.uint8))
    return w


def test_writer_without_ffmpeg(tmp_path: Path, no_ffmpeg: None) -> None:
    out = tmp_path / "out" / "annotated.mp4"
    w = _write_frames(out)
    assert out.exists() and not w.transcoded
    meta = read_metadata(out)
    assert meta.frame_count == 12 and (meta.width, meta.height) == (64, 48)
    assert meta.codec.lower() in ("mp4v", "fmp4")
    assert not list(out.parent.glob(".*tmp*"))


def test_writer_ffmpeg_failure_keeps_mp4v(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ce, "find_ffmpeg", lambda: "/nonexistent/ffmpeg")
    out = tmp_path / "annotated.mp4"
    w = _write_frames(out)
    assert not w.transcoded
    assert read_metadata(out).frame_count == 12


def test_writer_use_ffmpeg_false(tmp_path: Path) -> None:
    out = tmp_path / "a.mp4"
    w = _write_frames(out, use_ffmpeg=False)
    assert not w.transcoded and read_metadata(out).codec.lower() in ("mp4v", "fmp4")


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg ikke installeret")
def test_writer_with_ffmpeg(tmp_path: Path) -> None:
    assert ffmpeg_available()
    out = tmp_path / "annotated.mp4"
    w = _write_frames(out)
    assert w.transcoded
    meta = read_metadata(out)
    assert meta.codec in ("avc1", "h264")
    assert meta.frame_count == 12
    assert not list(tmp_path.glob(".*tmp*"))


def test_writer_resizes_mismatched_frames(tmp_path: Path, no_ffmpeg: None) -> None:
    out = tmp_path / "r.mp4"
    with AnnotatedVideoWriter(out, 10.0, (64, 48)) as w:
        w.write(np.zeros((100, 30, 3), dtype=np.uint8))
        w.write(np.zeros((48, 64), dtype=np.uint8))
    meta = read_metadata(out)
    assert (meta.width, meta.height) == (64, 48) and meta.frame_count == 2


def test_writer_invalid_args(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AnnotatedVideoWriter(tmp_path / "x.mp4", 0, (64, 48))
    w = AnnotatedVideoWriter(tmp_path / "y.mp4", 10, (64, 48), use_ffmpeg=False)
    w.write(np.zeros((48, 64, 3), dtype=np.uint8))
    assert w.close() == w.close()
    with pytest.raises(RuntimeError):
        w.write(np.zeros((48, 64, 3), dtype=np.uint8))


# ---------- export_clip ----------

def test_export_clip_opencv(video: Path, tmp_path: Path, no_ffmpeg: None) -> None:
    dst = tmp_path / "klip" / "klip.mp4"
    assert export_clip(video, dst, 0.4, 1.2) == dst
    meta = read_metadata(dst)
    assert meta.duration_s == pytest.approx(0.8, abs=0.05)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg ikke installeret")
def test_export_clip_ffmpeg(video: Path, tmp_path: Path) -> None:
    dst = tmp_path / "klip.mp4"
    export_clip(video, dst, 0.4, 1.2)
    meta = read_metadata(dst)
    assert meta.duration_s == pytest.approx(0.8, abs=0.15)
    assert meta.codec in ("avc1", "h264")


def test_export_clip_invalid_interval(video: Path, tmp_path: Path) -> None:
    from src.core.errors import VideoValidationError

    with pytest.raises(VideoValidationError, match="Sluttiden"):
        export_clip(video, tmp_path / "k.mp4", 1.0, 0.5)
    with pytest.raises(VideoValidationError, match="ikke fundet"):
        export_clip(tmp_path / "nej.mp4", tmp_path / "k.mp4", 0, 1)
