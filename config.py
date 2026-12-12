"""Central konfiguration for Football Match Analyzer.

Alle stier og indstillinger samles her. Værdier kan overskrives med
miljøvariabler (præfiks ``FMA_``), så outputmappe, model og device kan
konfigureres uden at ændre koden.

Eksempel::

    FMA_DATA_DIR=/mnt/stordisk/fodbold streamlit run app.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Samlede indstillinger for applikationen.

    Attributes:
        data_dir: Rodmappe for alle data (videoer, output, database).
        videos_dir: Originale uploadede videoer (overskrives aldrig af analyse).
        processed_dir: Analyseoutput pr. kamp: ``processed/<match_id>/run_<n>/``.
        database_path: SQLite-databasefil.
        log_dir: Logfiler.
        models_dir: Mappe til YOLO-vægte.
        model_name: YOLO-model (fil i models_dir eller navn Ultralytics kan hente).
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:0"`` eller ``"mps"``.
        sample_fps: Hvor mange frames pr. sekund der analyseres.
        detection_conf: Minimum confidence for detektioner.
        ball_conf: Minimum confidence for bold (bolden er lille, derfor lavere).
        iou: IoU-tærskel for NMS.
        imgsz: Inputstørrelse til YOLO (større = bedre for små objekter, langsommere).
        tracker: ``"bytetrack.yaml"`` eller ``"botsort.yaml"`` (Ultralytics' trackere).
        max_upload_mb: Maksimal uploadstørrelse.
        allowed_extensions: Tilladte filendelser.
        min_track_seconds: Tracks kortere end dette tælles som støj i statistik.
        heatmap_bins: (x, y) antal felter i heatmap-gitter.
    """

    data_dir: Path
    videos_dir: Path
    processed_dir: Path
    database_path: Path
    log_dir: Path
    models_dir: Path
    model_name: str = "yolo11n.pt"
    device: str = "auto"
    sample_fps: float = 5.0
    detection_conf: float = 0.25
    ball_conf: float = 0.15
    iou: float = 0.5
    imgsz: int = 960
    tracker: str = "bytetrack.yaml"
    max_upload_mb: int = 4096
    allowed_extensions: tuple[str, ...] = (".mp4",)
    min_track_seconds: float = 1.0
    heatmap_bins: tuple[int, int] = field(default=(64, 40))

    def ensure_dirs(self) -> None:
        """Opret alle nødvendige mapper, hvis de ikke findes."""
        for d in (self.data_dir, self.videos_dir, self.processed_dir,
                  self.database_path.parent, self.log_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_model_path(self) -> str:
        """Returnér sti til modelfil hvis den ligger i models_dir, ellers modelnavnet.

        Ultralytics downloader officielle vægte (fx ``yolo11n.pt``) automatisk
        første gang, hvis filen ikke findes lokalt.
        """
        local = self.models_dir / self.model_name
        if local.exists():
            return str(local)
        return self.model_name


def load_settings(data_dir: str | Path | None = None) -> Settings:
    """Byg Settings fra miljøvariabler (og evt. eksplicit data_dir, fx i tests)."""
    root = Path(data_dir) if data_dir is not None else Path(
        _env_str("FMA_DATA_DIR", str(PROJECT_ROOT / "data"))
    )
    root = root.expanduser().resolve()
    return Settings(
        data_dir=root,
        videos_dir=root / "videos",
        processed_dir=root / "processed",
        database_path=root / "database" / "football.db",
        log_dir=root / "logs",
        models_dir=Path(_env_str("FMA_MODELS_DIR", str(PROJECT_ROOT / "models"))).expanduser().resolve(),
        model_name=_env_str("FMA_MODEL", "yolo11n.pt"),
        device=_env_str("FMA_DEVICE", "auto"),
        sample_fps=_env_float("FMA_SAMPLE_FPS", 5.0),
        detection_conf=_env_float("FMA_DETECTION_CONF", 0.25),
        ball_conf=_env_float("FMA_BALL_CONF", 0.15),
        imgsz=_env_int("FMA_IMGSZ", 960),
        tracker=_env_str("FMA_TRACKER", "bytetrack.yaml"),
        max_upload_mb=_env_int("FMA_MAX_UPLOAD_MB", 4096),
    )
