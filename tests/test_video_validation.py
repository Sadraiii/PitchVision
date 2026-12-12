"""Tests for src.utils.validators, src.utils.logging_config og video-validering."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.errors import VideoValidationError
from src.utils.logging_config import setup_logging
from src.utils.validators import (
    ALLOWED_EXTENSIONS,
    sanitize_filename,
    validate_file_size,
    validate_match_input,
    validate_upload_filename,
)
from src.video.video_loader import read_metadata, validate_video


def make_video(path: Path, n_frames: int = 20, fps: float = 10.0, size: tuple[int, int] = (64, 48)) -> Path:
    """Skriv en lille syntetisk mp4v-video."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(n_frames):
        img = np.full((size[1], size[0], 3), (i * 10) % 255, dtype=np.uint8)
        writer.write(img)
    writer.release()
    return path


# ---------- validators ----------

@pytest.mark.parametrize(
    "raw",
    ["../../x.mp4", "..\\..\\x.mp4", "/etc/x.mp4", "C:\\Users\\a\\x.mp4", "sub/dir/x.mp4"],
)
def test_sanitize_removes_paths(raw: str) -> None:
    safe = sanitize_filename(raw)
    assert safe == "x.mp4"
    assert "/" not in safe and "\\" not in safe and ".." not in safe


def test_sanitize_special_chars_and_danish() -> None:
    assert sanitize_filename("Brøndby mod FCK (1. halvleg).MP4") == "Broendby_mod_FCK_1._halvleg.mp4"
    assert sanitize_filename("") == "video"
    assert sanitize_filename("...") == "video"
    assert sanitize_filename("con.mp4") == "con_fil.mp4"
    assert not sanitize_filename(".hidden.mp4").startswith(".")
    assert len(sanitize_filename("a" * 500 + ".mp4")) <= 150


def test_validate_upload_filename_ok() -> None:
    assert validate_upload_filename("../../kamp.mp4") == "kamp.mp4"
    assert validate_upload_filename("Kamp.MP4") == "Kamp.mp4"
    assert ".mp4" in ALLOWED_EXTENSIONS


@pytest.mark.parametrize("name", ["kamp.avi", "kamp", "kamp.mp4.exe", ""])
def test_validate_upload_filename_wrong_extension(name: str) -> None:
    with pytest.raises(VideoValidationError) as exc:
        validate_upload_filename(name)
    msg = str(exc.value)
    assert "understøttes ikke" in msg or "tomt" in msg


def test_validate_upload_filename_custom_allowed() -> None:
    assert validate_upload_filename("a.mov", allowed=(".mp4", ".mov")) == "a.mov"


def test_validate_file_size() -> None:
    validate_file_size(1024, max_mb=1)
    validate_file_size(1024 * 1024, max_mb=1)
    with pytest.raises(VideoValidationError, match="for stor"):
        validate_file_size(1024 * 1024 + 1, max_mb=1)
    with pytest.raises(VideoValidationError, match="tom"):
        validate_file_size(0, max_mb=1)


def test_validate_match_input() -> None:
    assert validate_match_input("AGF", "FCM", date(2024, 5, 1)) == []
    assert validate_match_input("AGF", "FCM", "2024-05-01") == []
    assert validate_match_input("AGF", "FCM", "01-05-2024") == []
    assert validate_match_input("AGF", "FCM", None) == []
    errs = validate_match_input("", "  ", None)
    assert any("Hjemmeholdets" in e for e in errs) and any("Udeholdets" in e for e in errs)
    assert validate_match_input("AGF", "agf", None) == ["Hjemmehold og udehold kan ikke have samme navn."]
    assert any("ugyldig" in e for e in validate_match_input("AGF", "FCM", "ikke-en-dato"))
    assert any("interval" in e for e in validate_match_input("AGF", "FCM", "1800-01-01"))
    assert any("højst" in e for e in validate_match_input("A" * 101, "FCM", None))


# ---------- logging ----------

def test_setup_logging_idempotent(tmp_path: Path) -> None:
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        setup_logging(tmp_path)
        n = len(root.handlers)
        setup_logging(tmp_path)
        assert len(root.handlers) == n
        logging.getLogger("pitchvision.test").info("hej")
        for h in root.handlers:
            h.flush()
        assert "hej" in (tmp_path / "app.log").read_text(encoding="utf-8")
    finally:
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)
                h.close()


# ---------- video-validering ----------

def test_read_metadata(tmp_path: Path) -> None:
    p = make_video(tmp_path / "v.mp4", n_frames=20, fps=10.0, size=(64, 48))
    meta = read_metadata(p)
    assert (meta.width, meta.height) == (64, 48)
    assert meta.fps == pytest.approx(10.0)
    assert meta.frame_count == 20
    assert meta.duration_s == pytest.approx(2.0)
    assert meta.codec.lower() in ("mp4v", "fmp4")
    assert meta.file_size_bytes == p.stat().st_size


def test_read_metadata_missing(tmp_path: Path) -> None:
    with pytest.raises(VideoValidationError, match="ikke fundet"):
        read_metadata(tmp_path / "findes_ikke.mp4")


def test_read_metadata_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "tom.mp4"
    p.write_bytes(b"")
    with pytest.raises(VideoValidationError, match="tom"):
        read_metadata(p)


def test_read_metadata_not_a_video(tmp_path: Path) -> None:
    p = tmp_path / "tekst.mp4"
    p.write_bytes(b"dette er ikke en video " * 200)
    with pytest.raises(VideoValidationError) as exc:
        read_metadata(p)
    assert any(w in str(exc.value) for w in ("kunne ikke", "ingen billeder", "fps"))


def test_validate_video_ok(tmp_path: Path) -> None:
    meta = validate_video(make_video(tmp_path / "v.mp4"), (".mp4",), 10)
    assert meta.frame_count == 20


def test_validate_video_wrong_extension(tmp_path: Path) -> None:
    p = make_video(tmp_path / "v.mp4")
    q = p.rename(tmp_path / "v.avi")
    with pytest.raises(VideoValidationError, match="understøttes ikke"):
        validate_video(q, (".mp4",), 10)


def test_validate_video_too_large(tmp_path: Path) -> None:
    p = make_video(tmp_path / "v.mp4", size=(320, 240), n_frames=50)
    with pytest.raises(VideoValidationError, match="for stor"):
        validate_video(p, (".mp4",), 0)


def test_validate_video_garbage(tmp_path: Path) -> None:
    p = tmp_path / "skrald.mp4"
    p.write_bytes(np.random.default_rng(0).integers(0, 255, 5000, dtype=np.uint8).tobytes())
    with pytest.raises(VideoValidationError):
        validate_video(p, (".mp4",), 10)
