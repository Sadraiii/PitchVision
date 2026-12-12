"""YOLO-baseret detektion af spillere og bold (Ultralytics, COCO-vægte).

Modulet indeholder:

* :func:`select_device` – vælger ``cuda``/``mps``/``cpu`` ud fra præference.
* :func:`load_yolo_model` – indlæser en Ultralytics-model med dansk fejlbesked.
* :data:`COCO_CLASS_MAP` – COCO-klasse-id → projektets klassenavn.
* :func:`filter_detections` – ren efterbehandling af rå arrays (testbar uden model).
* :class:`YoloDetector` – detektion pr. frame uden tracking.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from src.core.errors import ModelLoadError
from src.core.types import CLASS_BALL, CLASS_PLAYER, Detection, FrameSample

logger = logging.getLogger(__name__)

#: COCO-klasse-id → klassenavn i :class:`Detection`. Andre klasser ignoreres.
COCO_CLASS_MAP: dict[int, str] = {0: CLASS_PLAYER, 32: CLASS_BALL}

#: COCO-id'er der sendes til YOLO (``classes=``), så andre klasser aldrig beregnes.
COCO_CLASS_IDS: list[int] = sorted(COCO_CLASS_MAP)

#: Bolde bredere end denne andel af billedbredden afvises som usandsynlige.
DEFAULT_MAX_BALL_WIDTH_FRAC: float = 0.03


def _mps_available() -> bool:
    """Returnér True hvis Apple Metal (MPS) er tilgængelig i torch."""
    try:
        import torch

        backend = getattr(torch.backends, "mps", None)
        return bool(backend is not None and backend.is_available())
    except Exception:  # pragma: no cover - afhænger af platform
        return False


def _cuda_available() -> bool:
    """Returnér True hvis CUDA er tilgængelig i torch."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - afhænger af platform
        return False


def select_device(preference: str = "auto") -> str:
    """Vælg beregningsenhed til YOLO.

    Args:
        preference: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:N"``, ``"mps"`` eller
            et andet torch-device-navn.

    Returns:
        Device-streng som Ultralytics forstår. ``"auto"`` giver ``"cuda"`` hvis
        tilgængelig, ellers ``"mps"``, ellers ``"cpu"``. Eksplicit ``cuda``/``mps``
        der ikke er tilgængelig falder tilbage til ``"cpu"`` med en advarsel.
    """
    pref = (preference or "auto").strip().lower()
    if pref == "auto":
        if _cuda_available():
            device = "cuda"
        elif _mps_available():
            device = "mps"
        else:
            device = "cpu"
        logger.info("Device 'auto' valgt: %s", device)
        return device
    if pref.startswith("cuda") or pref.isdigit():
        if not _cuda_available():
            logger.warning("CUDA blev valgt (%s), men er ikke tilgængelig – bruger CPU i stedet.", preference)
            return "cpu"
        return pref
    if pref == "mps":
        if not _mps_available():
            logger.warning("MPS blev valgt, men er ikke tilgængelig – bruger CPU i stedet.")
            return "cpu"
        return pref
    return pref


def load_yolo_model(model_path: str, device: str = "auto") -> Any:
    """Indlæs en Ultralytics YOLO-model og flyt den til den valgte enhed.

    Args:
        model_path: Sti til ``.pt``-fil eller et officielt modelnavn (fx ``yolo11n.pt``),
            som Ultralytics selv downloader første gang.
        device: Device-præference (se :func:`select_device`).

    Returns:
        En ``ultralytics.YOLO``-instans med attributten ``fma_device`` (valgt device).

    Raises:
        ModelLoadError: Hvis Ultralytics mangler, eller modellen ikke kan indlæses/downloades.
    """
    resolved_device = select_device(device)
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - installationsfejl
        raise ModelLoadError(
            "Pakken 'ultralytics' kunne ikke importeres. Installer afhængighederne med "
            "'pip install -r requirements.txt'."
        ) from exc
    try:
        model = YOLO(str(model_path))
        if resolved_device != "cpu":
            model.to(resolved_device)
    except Exception as exc:
        logger.exception("Kunne ikke indlæse YOLO-model %s", model_path)
        raise ModelLoadError(
            f"YOLO-modellen '{model_path}' kunne ikke indlæses. Første gang hentes vægtene "
            "automatisk fra internettet – tjek internetforbindelsen, eller download filen "
            "manuelt og læg den i mappen 'models/' (eller angiv stien med FMA_MODEL / "
            f"FMA_MODELS_DIR). Teknisk fejl: {exc}"
        ) from exc
    setattr(model, "fma_device", resolved_device)
    logger.info("YOLO-model indlæst: %s (device=%s)", model_path, resolved_device)
    return model


def _to_numpy(value: Any, dtype: Any = np.float32) -> np.ndarray:
    """Konvertér torch-tensor/sekvens/None til numpy-array."""
    if value is None:
        return np.zeros((0,), dtype=dtype)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def filter_detections(
    xyxy: np.ndarray | Sequence[Sequence[float]],
    conf: np.ndarray | Sequence[float],
    cls: np.ndarray | Sequence[float],
    ids: np.ndarray | Sequence[float] | None,
    frame_index: int,
    timestamp_s: float,
    frame_width: int,
    *,
    player_conf: float = 0.25,
    ball_conf: float = 0.15,
    max_ball_width_frac: float = DEFAULT_MAX_BALL_WIDTH_FRAC,
    single_ball: bool = True,
    keep_track_ids: bool = True,
) -> list[Detection]:
    """Omsæt rå YOLO-output til :class:`Detection`-objekter (ren funktion).

    Regler:
      * Kun klasser i :data:`COCO_CLASS_MAP`; ugyldige bokse (x2<=x1, y2<=y1, NaN) droppes.
      * Spillere kræver ``conf >= player_conf`` og får ``track_id`` fra ``ids``
        (``None`` hvis trackeren ikke har bekræftet sporet endnu, dvs. id mangler/NaN/<0).
      * Bold kræver ``conf >= ball_conf`` og bredde ``<= max_ball_width_frac * frame_width``;
        bolden får altid ``track_id=None``. Med ``single_ball`` beholdes kun den med højest conf.

    Args:
        xyxy: (N,4) bokse i pixels.
        conf: (N,) confidence.
        cls: (N,) COCO-klasse-id.
        ids: (N,) track-id'er (NaN/negativ = intet id) eller None.
        frame_index: Frame-index i originalvideoen.
        timestamp_s: Tidsstempel i sekunder.
        frame_width: Billedbredde i pixels (til bold-plausibilitet).
        player_conf: Minimum confidence for spillere.
        ball_conf: Minimum confidence for bold.
        max_ball_width_frac: Maks. boldbredde som andel af billedbredden (<=0 slår filteret fra).
        single_ball: Behold højst én bold pr. frame.
        keep_track_ids: Hvis False sættes alle track_id til None (ren detektion).

    Returns:
        Spillere (i inputrækkefølge) efterfulgt af evt. bold.
    """
    boxes = _to_numpy(xyxy).reshape(-1, 4)
    n = boxes.shape[0]
    confs = _to_numpy(conf).reshape(-1)
    classes = _to_numpy(cls).reshape(-1)
    if confs.shape[0] != n or classes.shape[0] != n:
        raise ValueError("xyxy, conf og cls skal have samme længde")
    if ids is None:
        track_ids = np.full((n,), np.nan, dtype=np.float64)
    else:
        track_ids = _to_numpy(ids, np.float64).reshape(-1)
        if track_ids.shape[0] != n:
            raise ValueError("ids skal have samme længde som xyxy")

    players: list[Detection] = []
    balls: list[Detection] = []
    max_ball_w = max_ball_width_frac * float(frame_width) if max_ball_width_frac > 0 else float("inf")

    for i in range(n):
        name = COCO_CLASS_MAP.get(int(round(float(classes[i]))))
        if name is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes[i])
        c = float(confs[i])
        if not np.all(np.isfinite([x1, y1, x2, y2, c])) or x2 <= x1 or y2 <= y1:
            continue
        if name == CLASS_PLAYER:
            if c < player_conf:
                continue
            tid: int | None = None
            raw_id = float(track_ids[i])
            if keep_track_ids and np.isfinite(raw_id) and raw_id >= 0:
                tid = int(raw_id)
            players.append(Detection(frame_index, timestamp_s, CLASS_PLAYER, c, x1, y1, x2, y2, tid))
        else:
            if c < ball_conf or (x2 - x1) > max_ball_w:
                continue
            balls.append(Detection(frame_index, timestamp_s, CLASS_BALL, c, x1, y1, x2, y2, None))

    if single_ball and len(balls) > 1:
        balls = [max(balls, key=lambda d: d.confidence)]
    return players + balls


def detections_from_result(
    result: Any,
    frame: FrameSample,
    *,
    player_conf: float,
    ball_conf: float,
    max_ball_width_frac: float = DEFAULT_MAX_BALL_WIDTH_FRAC,
    keep_track_ids: bool = True,
) -> list[Detection]:
    """Udpak et Ultralytics ``Results``-objekt og kør :func:`filter_detections`."""
    boxes = getattr(result, "boxes", None)
    width = int(frame.image.shape[1])
    if boxes is None or len(boxes) == 0:
        return []
    ids = getattr(boxes, "id", None)
    return filter_detections(
        _to_numpy(boxes.xyxy),
        _to_numpy(boxes.conf),
        _to_numpy(boxes.cls),
        None if ids is None else _to_numpy(ids, np.float64),
        frame.frame_index,
        frame.timestamp_s,
        width,
        player_conf=player_conf,
        ball_conf=ball_conf,
        max_ball_width_frac=max_ball_width_frac,
        keep_track_ids=keep_track_ids,
    )


class YoloDetector:
    """Detektion af spillere og bold i enkelte frames (uden tracking)."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        conf: float = 0.25,
        ball_conf: float = 0.15,
        iou: float = 0.5,
        imgsz: int = 960,
        max_ball_width_frac: float = DEFAULT_MAX_BALL_WIDTH_FRAC,
    ) -> None:
        """Indlæs modellen.

        Raises:
            ModelLoadError: Hvis modellen ikke kan indlæses.
        """
        self.model = load_yolo_model(model_path, device)
        self.device: str = getattr(self.model, "fma_device", select_device(device))
        self.conf = conf
        self.ball_conf = ball_conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_ball_width_frac = max_ball_width_frac

    def detect(self, frame: FrameSample) -> list[Detection]:
        """Detektér spillere og bold i ét frame.

        Returns:
            Liste af :class:`Detection` med ``track_id=None``.
        """
        results = self.model.predict(
            frame.image,
            conf=min(self.conf, self.ball_conf),
            iou=self.iou,
            imgsz=self.imgsz,
            classes=COCO_CLASS_IDS,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        return detections_from_result(
            results[0],
            frame,
            player_conf=self.conf,
            ball_conf=self.ball_conf,
            max_ball_width_frac=self.max_ball_width_frac,
            keep_track_ids=False,
        )
