"""Tegning af detektioner, skrivning af annoteret video og eksport af klip.

Videoer skrives først med OpenCV (``mp4v``) og transkodes derefter til H.264
med ffmpeg (hvis tilgængelig), så de kan afspilles direkte i browseren.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
from pathlib import Path
from types import TracebackType
from typing import Sequence

import cv2
import numpy as np

from src.core.errors import VideoValidationError
from src.core.types import CLASS_BALL, CLASS_PLAYER, CLASS_REFEREE, Detection

logger = logging.getLogger(__name__)

FFMPEG_TIMEOUT_S = 3600
H264_ARGS: tuple[str, ...] = (
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-preset", "veryfast",
)

NO_TRACK_COLOR: tuple[int, int, int] = (160, 160, 160)   # grå (BGR)
BALL_COLOR: tuple[int, int, int] = (0, 255, 255)        # gul (BGR)
REFEREE_COLOR: tuple[int, int, int] = (0, 0, 0)


def find_ffmpeg() -> str | None:
    """Find ffmpeg-binæren (``FMA_FFMPEG`` eller PATH). Kan monkeypatches i tests."""
    env = os.environ.get("FMA_FFMPEG")
    if env:
        return env if Path(env).exists() or shutil.which(env) else None
    found = shutil.which("ffmpeg")
    if found:
        return found
    if Path("/usr/bin/ffmpeg").exists():
        return "/usr/bin/ffmpeg"
    return None


def ffmpeg_available() -> bool:
    """True hvis ffmpeg kan findes."""
    return find_ffmpeg() is not None


def _run_ffmpeg(ffmpeg: str, args: Sequence[str]) -> bool:
    """Kør ffmpeg med givne argumenter. Returnerer True ved succes."""
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *args]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("ffmpeg kunne ikke køres: %s", exc)
        return False
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", "replace").strip()
        logger.warning("ffmpeg fejlede (kode %s): %s", result.returncode, stderr[-1000:])
        return False
    return True


def track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministisk, klar BGR-farve for et track-ID."""
    digest = hashlib.md5(str(int(track_id)).encode("ascii")).digest()
    hue = digest[0] % 180  # OpenCV hue 0..179
    hsv = np.uint8([[[hue, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def _draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Tegn en tekstlabel med farvet baggrund over punktet (x, y)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, min(img.shape[0], img.shape[1]) / 1400.0)
    thickness = 1 if scale < 0.8 else 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = img.shape[:2]
    x = int(np.clip(x, 0, max(0, w - tw - 2)))
    top = y - th - baseline - 2
    if top < 0:
        top = min(h - th - baseline - 2, y + 2)
        top = max(0, top)
    cv2.rectangle(img, (x, top), (x + tw + 2, top + th + baseline + 2), color, -1)
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if luminance > 140 else (255, 255, 255)
    cv2.putText(img, text, (x + 1, top + th + 1), font, scale, text_color, thickness, cv2.LINE_AA)


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    track_colors: dict[int, tuple[int, int, int]] | None = None,
    show_conf: bool = True,
) -> np.ndarray:
    """Tegn detektioner på en kopi af billedet.

    Spillere tegnes som boks i track-farven med label ``"#<id> 0.87"``; bolden
    som cirkel med label ``"bold"``.

    Args:
        image: BGR-billede (ændres ikke).
        detections: Detektioner for dette frame.
        track_colors: Valgfri farve pr. track_id (fx holdfarve). Ellers deterministisk farve.
        show_conf: Vis confidence i label.

    Returns:
        Nyt annoteret billede med samme shape som input.
    """
    out = image.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(h, w) / 400)))
    colors = track_colors or {}

    for det in detections:
        x1 = int(round(np.clip(det.x1, 0, w - 1)))
        y1 = int(round(np.clip(det.y1, 0, h - 1)))
        x2 = int(round(np.clip(det.x2, 0, w - 1)))
        y2 = int(round(np.clip(det.y2, 0, h - 1)))
        conf_txt = f" {det.confidence:.2f}" if show_conf else ""

        if det.class_name == CLASS_BALL:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            radius = max(4, int(round(max(x2 - x1, y2 - y1) / 2)) + 2)
            overlay = out.copy()
            cv2.circle(overlay, (cx, cy), radius, BALL_COLOR, -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.4, out, 0.6, 0, dst=out)
            cv2.circle(out, (cx, cy), radius, BALL_COLOR, thickness + 1, cv2.LINE_AA)
            _draw_label(out, f"bold{conf_txt}", cx - radius, cy - radius - 2, BALL_COLOR)
            continue

        if det.track_id is not None:
            color = colors.get(int(det.track_id)) or track_color(int(det.track_id))
            label = f"#{int(det.track_id)}{conf_txt}"
        elif det.class_name == CLASS_REFEREE:
            color = REFEREE_COLOR
            label = f"dommer{conf_txt}"
        else:
            color = NO_TRACK_COLOR
            label = conf_txt.strip() or ("spiller" if det.class_name == CLASS_PLAYER else det.class_name)
        color = tuple(int(c) for c in color)  # type: ignore[assignment]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_8)
        _draw_label(out, label, x1, y1, color)  # type: ignore[arg-type]
    return out


class AnnotatedVideoWriter:
    """Skriver frames til MP4 og transkoder til H.264 ved ``close()``.

    Bruges som context manager::

        with AnnotatedVideoWriter(path, fps, (w, h)) as writer:
            writer.write(img)

    Args:
        path: Målfil (.mp4).
        fps: Billedhastighed for output.
        frame_size: (bredde, højde).
        use_ffmpeg: Sæt False for at springe H.264-transkodning over.
        ffmpeg_path: Eksplicit ffmpeg-sti (ellers :func:`find_ffmpeg`).
    """

    def __init__(
        self,
        path: Path,
        fps: float,
        frame_size: tuple[int, int],
        use_ffmpeg: bool = True,
        ffmpeg_path: str | None = None,
    ) -> None:
        if fps is None or fps <= 0:
            raise ValueError("fps skal være større end 0")
        width, height = int(frame_size[0]), int(frame_size[1])
        if width <= 0 or height <= 0:
            raise ValueError("frame_size skal være positiv")
        # libx264 + yuv420p kræver lige dimensioner.
        self.frame_size: tuple[int, int] = (width - width % 2 or 2, height - height % 2 or 2)
        self.path = Path(path)
        self.fps = float(fps)
        self.use_ffmpeg = use_ffmpeg
        self.ffmpeg_path = ffmpeg_path
        self.frames_written = 0
        self.transcoded = False
        self._closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.path.with_name(f".{self.path.stem}.mp4v.tmp.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self._tmp_path), fourcc, self.fps, self.frame_size)
        if not self._writer.isOpened():
            raise VideoValidationError(f"Kunne ikke oprette videofilen: {self.path.name}")

    def write(self, image: np.ndarray) -> None:
        """Skriv ét BGR-frame (resizes hvis størrelsen ikke passer)."""
        if self._closed:
            raise RuntimeError("AnnotatedVideoWriter er allerede lukket")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        h, w = image.shape[:2]
        if (w, h) != self.frame_size:
            image = cv2.resize(image, self.frame_size, interpolation=cv2.INTER_AREA)
        self._writer.write(image)
        self.frames_written += 1

    def close(self) -> Path:
        """Afslut skrivning, transkod til H.264 hvis muligt og returnér stien."""
        if self._closed:
            return self.path
        self._closed = True
        self._writer.release()

        ffmpeg = None
        if self.use_ffmpeg:
            ffmpeg = self.ffmpeg_path or find_ffmpeg()
        if ffmpeg and self.frames_written > 0:
            h264_tmp = self.path.with_name(f".{self.path.stem}.h264.tmp.mp4")
            ok = _run_ffmpeg(ffmpeg, ["-i", str(self._tmp_path), *H264_ARGS, "-an", str(h264_tmp)])
            if ok and h264_tmp.exists() and h264_tmp.stat().st_size > 0:
                os.replace(h264_tmp, self.path)
                self._tmp_path.unlink(missing_ok=True)
                self.transcoded = True
                logger.info("Annoteret video skrevet som H.264: %s", self.path)
                return self.path
            h264_tmp.unlink(missing_ok=True)
            logger.warning("H.264-transkodning fejlede – beholder mp4v-video: %s", self.path)
        elif self.use_ffmpeg and not ffmpeg:
            logger.warning(
                "ffmpeg ikke fundet – annoteret video gemmes som mp4v og kan muligvis ikke "
                "afspilles i browseren: %s", self.path,
            )
        os.replace(self._tmp_path, self.path)
        return self.path

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _export_clip_opencv(src: Path, dst: Path, start_s: float, end_s: float) -> Path:
    """Fallback-eksport af klip med OpenCV (uden lyd, mp4v)."""
    from src.video.frame_extractor import iter_frames  # lokal import undgår cyklus

    cap = cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():
            raise VideoValidationError(f"Videofilen kunne ikke åbnes: {src.name}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0 or width <= 0 or height <= 0:
        raise VideoValidationError("Videoens metadata kunne ikke aflæses.")
    writer = AnnotatedVideoWriter(dst, fps, (width, height), use_ffmpeg=False)
    try:
        for sample in iter_frames(src, None, start_s=start_s, end_s=end_s):
            writer.write(sample.image)
    finally:
        writer.close()
    if writer.frames_written == 0:
        dst.unlink(missing_ok=True)
        raise VideoValidationError("Klippet indeholder ingen billeder – kontrollér start- og sluttid.")
    return dst


def export_clip(src: Path, dst: Path, start_s: float, end_s: float) -> Path:
    """Eksportér et klip ``[start_s, end_s]`` fra ``src`` til ``dst``.

    Bruger ffmpeg (H.264 + AAC, genkodet for præcise klip) hvis tilgængelig,
    ellers OpenCV (mp4v, uden lyd).

    Raises:
        VideoValidationError: Ved ugyldigt tidsinterval eller ulæselig kilde.
    """
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise VideoValidationError(f"Videofilen blev ikke fundet: {src.name}")
    start_s = max(0.0, float(start_s))
    if end_s is None or float(end_s) <= start_s:
        raise VideoValidationError("Sluttiden skal være efter starttiden.")
    end_s = float(end_s)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        tmp = dst.with_name(f".{dst.stem}.clip.tmp.mp4")
        args = [
            "-ss", f"{start_s:.3f}", "-i", str(src), "-t", f"{end_s - start_s:.3f}",
            *H264_ARGS, "-c:a", "aac", "-b:a", "128k", str(tmp),
        ]
        if _run_ffmpeg(ffmpeg, args) and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dst)
            return dst
        tmp.unlink(missing_ok=True)
        logger.warning("ffmpeg-klipeksport fejlede – bruger OpenCV i stedet")
    return _export_clip_opencv(src, dst, start_s, end_s)
