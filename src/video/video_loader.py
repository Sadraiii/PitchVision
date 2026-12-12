"""Indlæsning og validering af videofiler (metadata via OpenCV)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from src.core.errors import VideoValidationError
from src.core.types import VideoMetadata
from src.utils.validators import ALLOWED_EXTENSIONS, validate_file_size

logger = logging.getLogger(__name__)


def _fourcc_to_str(fourcc_value: float) -> str:
    """Konvertér OpenCV's fourcc-tal til en kode på 4 tegn (fx ``avc1``)."""
    code = int(fourcc_value)
    if code <= 0:
        return "ukendt"
    chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    chars = "".join(c for c in chars if c.isprintable()).strip()
    return chars or "ukendt"


def _count_frames_manually(cap: cv2.VideoCapture) -> int:
    """Tæl frames ved at gennemløbe videoen (bruges når CAP_PROP_FRAME_COUNT er upålidelig)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    count = 0
    while cap.grab():
        count += 1
    return count


def read_metadata(path: str | Path) -> VideoMetadata:
    """Læs tekniske metadata for en videofil.

    Args:
        path: Sti til videofilen.

    Returns:
        :class:`VideoMetadata`.

    Raises:
        VideoValidationError: Hvis filen mangler, ikke kan læses, har 0 frames eller fps<=0.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise VideoValidationError(f"Videofilen blev ikke fundet: {p.name}")
    file_size = p.stat().st_size
    if file_size <= 0:
        raise VideoValidationError("Videofilen er tom (0 bytes).")

    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoValidationError(
                "Videofilen kunne ikke åbnes. Filen er muligvis beskadiget eller ikke en video."
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC) or 0)

        if fps != fps or fps <= 0:  # NaN eller ikke-positiv
            raise VideoValidationError(
                "Videoens billedhastighed (fps) kunne ikke aflæses. Filen understøttes ikke."
            )
        if frame_count <= 0:
            logger.info("CAP_PROP_FRAME_COUNT upålidelig for %s – tæller frames manuelt", p.name)
            frame_count = _count_frames_manually(cap)
        if frame_count <= 0:
            raise VideoValidationError("Videoen indeholder ingen billeder (0 frames).")
        if width <= 0 or height <= 0:
            raise VideoValidationError("Videoens opløsning kunne ikke aflæses.")
    finally:
        cap.release()

    meta = VideoMetadata(
        path=str(p),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        codec=codec,
        file_size_bytes=file_size,
    )
    logger.debug("Metadata for %s: %s", p.name, meta)
    return meta


def validate_video(
    path: str | Path,
    allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS,
    max_size_mb: int = 4096,
) -> VideoMetadata:
    """Fuld validering: filendelse, størrelse, kan åbnes og første frame kan læses.

    Raises:
        VideoValidationError: Med dansk besked, hvis noget er galt.
    """
    p = Path(path)
    allowed = tuple(e.lower() for e in allowed_extensions)
    if p.suffix.lower() not in allowed:
        shown = p.suffix or "(ingen endelse)"
        raise VideoValidationError(
            f"Filtypen {shown} understøttes ikke. Tilladte filtyper: {', '.join(allowed)}."
        )
    if not p.exists() or not p.is_file():
        raise VideoValidationError(f"Videofilen blev ikke fundet: {p.name}")
    validate_file_size(p.stat().st_size, max_size_mb)

    meta = read_metadata(p)

    cap = cv2.VideoCapture(str(p))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise VideoValidationError(
            "Det første billede i videoen kunne ikke læses. Filen er muligvis beskadiget."
        )
    return meta
