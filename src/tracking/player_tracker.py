"""Tracking af spillere med Ultralytics' indbyggede ByteTrack/BoT-SORT.

Spillere (COCO ``person``) trackes med ``model.track(..., persist=True)``; bolden
(COCO ``sports ball``) detekteres kun og får ``track_id=None``.

Bemærk om sampling og ``track_buffer``: Ultralytics-trackeren tæller *kald*, ikke
videoframes. ``track_buffer`` (standard 30 i ``bytetrack.yaml``) er antallet af
analyserede frames et tabt spor holdes i live. Ved ``sample_fps=5`` svarer 30 til
ca. 6 sekunder (ved 25 fps fuld sampling kun 1,2 s). Det er rimeligt til korte
okklusioner, men øger risikoen for at et ID genbruges på en anden spiller efter
lange klip/kameraskift. Sæt ``track_buffer`` (eller ``track_buffer_s`` sammen med
``sample_fps``) for at styre det eksplicit; så skrives en midlertidig tracker-YAML.
Den lavere samplingrate betyder også større bevægelse mellem frames, hvilket giver
lavere IoU i matchingen og flere ID-skift end ved fuld framerate.

Ultralytics returnerer i track-mode kun detektioner, der indgår i et (bekræftet)
spor. For ikke at miste spillere i deres første frames eller bolden (hvis
confidence typisk ligger under ``new_track_thresh``) gemmes de rå detektioner
fra før trackeren via en callback, og de flettes ind igen med ``track_id=None``
(:func:`merge_tracked_and_raw`).
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.core.errors import ModelLoadError
from src.core.types import Detection, FrameSample
from src.detection.yolo_detector import (
    COCO_CLASS_IDS,
    DEFAULT_MAX_BALL_WIDTH_FRAC,
    filter_detections,
    load_yolo_model,
    select_device,
)

logger = logging.getLogger(__name__)


def _build_tracker_config(tracker: str, overrides: dict[str, Any]) -> str:
    """Skriv en kopi af en tracker-YAML med ``overrides`` (fx ``track_buffer``) og returnér stien."""
    try:
        from ultralytics.utils import YAML
        from ultralytics.utils.checks import check_yaml

        cfg = dict(YAML.load(check_yaml(tracker)))
    except Exception as exc:
        raise ModelLoadError(
            f"Tracker-konfigurationen '{tracker}' kunne ikke indlæses. Brug 'bytetrack.yaml' "
            f"eller 'botsort.yaml'. Teknisk fejl: {exc}"
        ) from exc
    cfg.update(overrides)
    out_dir = Path(tempfile.mkdtemp(prefix="fma_tracker_"))
    out = out_dir / f"{Path(tracker).stem}_custom.yaml"
    out.write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()), encoding="utf-8")
    return str(out)


#: Standard-overstyringer af tracker-YAML'en, når ``tracker_overrides`` er None.
#: ``match_thresh`` er en *omkostnings*grænse (1 - IoU): 0.95 tillader match ned til
#: IoU 0.05 i stedet for 0.2. Ved 5 fps flytter spillerne sig (især under kamerapanoreringer)
#: så meget mellem frames, at standardværdien 0.8 tabte mange spor. Målt på et 10 s
#: tv-klip ved 5 fps: andel spillerdetektioner med ID 56 % → 74 %, unikke ID'er 87 → 55.
DEFAULT_TRACKER_OVERRIDES: dict[str, Any] = {"match_thresh": 0.95}

_PLAYER_CLS = 0
_BALL_CLS = 32


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU mellem to sæt bokse (N,4) og (M,4) i xyxy."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def merge_tracked_and_raw(
    raw_xyxy: np.ndarray,
    raw_conf: np.ndarray,
    raw_cls: np.ndarray,
    trk_xyxy: np.ndarray,
    trk_conf: np.ndarray,
    trk_cls: np.ndarray,
    trk_ids: np.ndarray,
    iou_thresh: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flet trackerens output med de rå detektioner (ren funktion).

    * Spillere fra trackeren beholdes med deres ID.
    * Rå spillerdetektioner uden et tracket modstykke (IoU < ``iou_thresh``) tilføjes
      med ID = NaN (trackeren har ikke bekræftet dem endnu).
    * Bolde tages altid fra de rå detektioner med ID = NaN (bolden trackes ikke).

    Returns:
        (xyxy, conf, cls, ids) klar til :func:`filter_detections`.
    """
    raw_xyxy = np.asarray(raw_xyxy, dtype=np.float32).reshape(-1, 4)
    raw_conf = np.asarray(raw_conf, dtype=np.float32).reshape(-1)
    raw_cls = np.asarray(raw_cls, dtype=np.float32).reshape(-1)
    trk_xyxy = np.asarray(trk_xyxy, dtype=np.float32).reshape(-1, 4)
    trk_conf = np.asarray(trk_conf, dtype=np.float32).reshape(-1)
    trk_cls = np.asarray(trk_cls, dtype=np.float32).reshape(-1)
    trk_ids = np.asarray(trk_ids, dtype=np.float64).reshape(-1)

    trk_players = np.round(trk_cls) == _PLAYER_CLS
    raw_players = np.round(raw_cls) == _PLAYER_CLS
    raw_balls = np.round(raw_cls) == _BALL_CLS

    t_xyxy = trk_xyxy[trk_players]
    ious = _iou_matrix(raw_xyxy[raw_players], t_xyxy)
    unmatched = np.ones(ious.shape[0], dtype=bool)
    if ious.size:
        unmatched = ious.max(axis=1) < iou_thresh
    extra_idx = np.flatnonzero(raw_players)[unmatched]

    xyxy = np.concatenate([t_xyxy, raw_xyxy[extra_idx], raw_xyxy[raw_balls]], axis=0)
    conf = np.concatenate([trk_conf[trk_players], raw_conf[extra_idx], raw_conf[raw_balls]])
    cls = np.concatenate([trk_cls[trk_players], raw_cls[extra_idx], raw_cls[raw_balls]])
    ids = np.concatenate([
        trk_ids[trk_players],
        np.full(extra_idx.size + int(raw_balls.sum()), np.nan, dtype=np.float64),
    ])
    return xyxy, conf, cls, ids


def _boxes_to_arrays(boxes: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ultralytics ``Boxes`` → (xyxy, conf, cls, ids) som numpy."""
    if boxes is None or len(boxes) == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return np.zeros((0, 4), dtype=np.float32), empty, empty, empty.astype(np.float64)

    def _np(v: Any, dtype: Any = np.float32) -> np.ndarray:
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        return np.asarray(v, dtype=dtype)

    ids = getattr(boxes, "id", None)
    n = len(boxes)
    return (
        _np(boxes.xyxy).reshape(-1, 4),
        _np(boxes.conf).reshape(-1),
        _np(boxes.cls).reshape(-1),
        np.full(n, np.nan) if ids is None else _np(ids, np.float64).reshape(-1),
    )


class PlayerTracker:
    """Spillertracking pr. frame med persistente track-ID'er.

    Brug én instans pr. video og kald :meth:`reset` før en ny video.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        conf: float = 0.25,
        ball_conf: float = 0.15,
        iou: float = 0.5,
        imgsz: int = 960,
        tracker: str = "bytetrack.yaml",
        *,
        track_buffer: int | None = None,
        track_buffer_s: float | None = None,
        sample_fps: float | None = None,
        tracker_overrides: dict[str, Any] | None = None,
        max_ball_width_frac: float = DEFAULT_MAX_BALL_WIDTH_FRAC,
    ) -> None:
        """Indlæs model og forbered tracker.

        Args:
            model_path: Sti/navn på YOLO-vægte.
            device: Device-præference (se :func:`select_device`).
            conf: Minimum confidence for spillere.
            ball_conf: Minimum confidence for bold.
            iou: IoU-tærskel for NMS.
            imgsz: YOLO-inputstørrelse.
            tracker: ``"bytetrack.yaml"``, ``"botsort.yaml"`` eller sti til egen YAML.
            track_buffer: Antal *analyserede* frames et tabt spor holdes i live
                (None = YAML-standard, 30).
            track_buffer_s: Alternativ angivelse i sekunder; kræver ``sample_fps``.
            sample_fps: Analyserede frames pr. sekund (kun brugt med ``track_buffer_s``).
            tracker_overrides: Nøgler der overskrives i tracker-YAML'en, fx
                ``{"match_thresh": 0.9}``. None = :data:`DEFAULT_TRACKER_OVERRIDES`;
                ``{}`` = YAML-filen uændret.
            max_ball_width_frac: Bolde bredere end denne andel af billedbredden afvises.

        Raises:
            ModelLoadError: Hvis model eller tracker-konfiguration ikke kan indlæses.
        """
        self.model_path = model_path
        self.model = load_yolo_model(model_path, device)
        self.device: str = getattr(self.model, "fma_device", select_device(device))
        self.conf = conf
        self.ball_conf = ball_conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_ball_width_frac = max_ball_width_frac
        if track_buffer is None and track_buffer_s is not None and sample_fps:
            track_buffer = max(1, int(round(track_buffer_s * sample_fps)))
        self.track_buffer = track_buffer
        self.tracker_name = tracker
        overrides: dict[str, Any] = dict(
            DEFAULT_TRACKER_OVERRIDES if tracker_overrides is None else tracker_overrides
        )
        if track_buffer is not None:
            overrides["track_buffer"] = int(track_buffer)
        self.tracker_config = _build_tracker_config(tracker, overrides) if overrides else tracker
        self.frames_processed = 0
        self._raw: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._install_raw_capture()
        logger.info(
            "PlayerTracker klar (tracker=%s, track_buffer=%s, device=%s, imgsz=%d)",
            tracker, track_buffer if track_buffer is not None else "standard", self.device, imgsz,
        )

    def _install_raw_capture(self) -> None:
        """Registrér en callback der gemmer de rå detektioner, før trackeren filtrerer dem.

        Callbacken indsættes forrest, så den kører før Ultralytics' tracker-callback
        (som erstattes på samme plads ved hvert ``track``-kald).
        """

        def _capture(predictor: Any) -> None:
            results = getattr(predictor, "results", None)
            if results:
                self._raw = _boxes_to_arrays(getattr(results[0], "boxes", None))

        callbacks = getattr(self.model, "callbacks", None)
        if isinstance(callbacks, dict) and "on_predict_postprocess_end" in callbacks:
            callbacks["on_predict_postprocess_end"].insert(0, _capture)
        else:  # pragma: no cover - meget gamle/nye ultralytics-versioner
            logger.warning("Kunne ikke registrere callback til rå detektioner; ubekræftede spor udelades.")

    def update(self, frame: FrameSample) -> list[Detection]:
        """Kør detektion + tracking på næste frame.

        Returns:
            Spillere (``track_id`` sat når trackeren har bekræftet sporet, ellers None)
            efterfulgt af højst én bold (``track_id=None``).
        """
        results = self.model.track(
            frame.image,
            persist=True,
            tracker=self.tracker_config,
            conf=min(self.conf, self.ball_conf),
            iou=self.iou,
            imgsz=self.imgsz,
            classes=COCO_CLASS_IDS,
            device=self.device,
            verbose=False,
        )
        self.frames_processed += 1
        raw, self._raw = self._raw, None
        tracked = _boxes_to_arrays(getattr(results[0], "boxes", None)) if results else _boxes_to_arrays(None)
        if raw is None:
            # Uden rå detektioner: brug trackerens bolde, så de ikke går tabt.
            ball = np.round(tracked[2]) == _BALL_CLS
            raw = tuple(a[ball] for a in tracked)  # type: ignore[assignment]
        xyxy, conf, cls, ids = merge_tracked_and_raw(*raw[:3], *tracked)
        return filter_detections(
            xyxy, conf, cls, ids,
            frame.frame_index, frame.timestamp_s, int(frame.image.shape[1]),
            player_conf=self.conf,
            ball_conf=self.ball_conf,
            max_ball_width_frac=self.max_ball_width_frac,
            keep_track_ids=True,
        )

    def reset(self) -> None:
        """Nulstil trackerens tilstand (spor og ID-tæller) før en ny video.

        Trackerne på Ultralytics-predictoren fjernes, så de genskabes ved næste
        :meth:`update`; ID'er starter dermed forfra.
        """
        predictor: Any = getattr(self.model, "predictor", None)
        if predictor is not None:
            for trk in getattr(predictor, "trackers", None) or []:
                reset = getattr(trk, "reset", None)
                if callable(reset):
                    reset()
            predictor.trackers = []
            if hasattr(predictor, "vid_path"):
                predictor.vid_path = [None] * len(predictor.vid_path or [None])
        try:
            from ultralytics.trackers.basetrack import BaseTrack

            BaseTrack.reset_id()
        except Exception:  # pragma: no cover - afhænger af ultralytics-version
            pass
        self.frames_processed = 0
        logger.info("PlayerTracker nulstillet")
