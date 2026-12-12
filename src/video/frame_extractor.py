"""Udtræk af frames fra video med valgfri nedsampling."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Iterator

import cv2

from src.core.errors import VideoValidationError
from src.core.types import FrameSample, VideoMetadata

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_FAILURES = 25


def compute_frame_step(video_fps: float, sample_fps: float | None) -> int:
    """Beregn hvor mange frames der springes mellem hvert udtaget frame.

    Args:
        video_fps: Videoens fps.
        sample_fps: Ønsket analyse-fps. ``None``/<=0 eller >= video_fps → hvert frame.

    Returns:
        Heltal >= 1.
    """
    if sample_fps is None or sample_fps <= 0 or video_fps is None or video_fps <= 0:
        return 1
    if sample_fps >= video_fps:
        return 1
    return max(1, int(round(video_fps / sample_fps)))


def count_sampled_frames(meta: VideoMetadata, sample_fps: float | None) -> int:
    """Forventet antal frames som :func:`iter_frames` leverer for hele videoen (til progress)."""
    if meta.frame_count <= 0:
        return 0
    step = compute_frame_step(meta.fps, sample_fps)
    return int(math.ceil(meta.frame_count / step))


def iter_frames(
    path: str | Path,
    sample_fps: float | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    max_frames: int | None = None,
) -> Iterator[FrameSample]:
    """Gennemløb videoen og lever hvert ``step``'te frame som :class:`FrameSample`.

    Frames uden for ``[start_s, end_s)`` springes over. Korrupte frames logges og
    springes over; efter ``MAX_CONSECUTIVE_FAILURES`` fejl i træk stoppes der.

    Raises:
        VideoValidationError: Hvis videoen ikke kan åbnes.
    """
    p = Path(path)
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoValidationError(
                f"Videofilen kunne ikke åbnes: {p.name}"
            )
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps != fps or fps <= 0:
            raise VideoValidationError("Videoens billedhastighed (fps) kunne ikke aflæses.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = compute_frame_step(fps, sample_fps)

        start_frame = max(0, int(math.ceil(max(0.0, start_s) * fps - 1e-9)))
        end_frame: int | None = None
        if end_s is not None:
            end_frame = int(math.ceil(end_s * fps - 1e-9))
            if end_frame <= start_frame:
                return
        if max_frames is not None and max_frames <= 0:
            return

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
            if pos != start_frame:
                # Unøjagtig seek – fald tilbage til at læse fra start.
                logger.debug("Seek gav position %s i stedet for %s; læser fra start", pos, start_frame)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                for _ in range(start_frame):
                    if not cap.grab():
                        return

        frame_index = start_frame
        yielded = 0
        failures = 0
        while True:
            if end_frame is not None and frame_index >= end_frame:
                break
            keep = (frame_index - start_frame) % step == 0
            ok = cap.grab()
            if not ok:
                # EOF eller korrupt frame. Er vi forbi det forventede antal, er det EOF.
                if total <= 0 or frame_index >= total - 1:
                    break
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.warning(
                        "Stopper frame-udtræk efter %d fejl i træk ved frame %d (%s)",
                        failures, frame_index, p.name,
                    )
                    break
                logger.debug("Kunne ikke læse frame %d i %s – springer over", frame_index, p.name)
                frame_index += 1
                continue
            if keep:
                ok, image = cap.retrieve()
                if not ok or image is None:
                    failures += 1
                    logger.warning("Korrupt frame %d i %s – springer over", frame_index, p.name)
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        logger.warning("Stopper efter %d fejl i træk (%s)", failures, p.name)
                        break
                    frame_index += 1
                    continue
                failures = 0
                yield FrameSample(frame_index=frame_index, timestamp_s=frame_index / fps, image=image)
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            else:
                failures = 0
            frame_index += 1
    finally:
        cap.release()
