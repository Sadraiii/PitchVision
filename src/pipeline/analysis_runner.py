"""Orkestrering af en fuld analyse: video → detektion/tracking → hold → output.

Køres normalt i en baggrundsproces via ``python -m src.pipeline.run_analysis``.
Progress og status skrives løbende til ``analysis_runs``.
"""

from __future__ import annotations

import json
import logging
import math
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Callable

import pandas as pd

from config import Settings
from src.core.errors import AnalysisCancelled, AnalyzerError, ModelLoadError, VideoValidationError
from src.core.types import (
    CLASS_BALL,
    CLASS_PLAYER,
    TEAM_AWAY,
    TEAM_HOME,
    TEAM_OTHER,
    TEAM_UNKNOWN,
    AnalysisStatus,
    Detection,
    TeamAssignment,
)
from src.database import repositories as repo
from src.database.db import get_connection
from src.detection.team_classifier import TeamColorAccumulator, classify_teams, extract_jersey_color
from src.pipeline.outputs import build_outputs, effective_video_meta, save_background_frame
from src.tracking.player_tracker import PlayerTracker
from src.video.clip_exporter import AnnotatedVideoWriter, draw_detections
from src.video.frame_extractor import compute_frame_step, count_sampled_frames, iter_frames
from src.video.video_loader import read_metadata

logger = logging.getLogger(__name__)

DETECTION_FLUSH_SIZE = 5000
MAX_COLOR_SAMPLES_PER_TRACK = 40
PROGRESS_UPDATE_INTERVAL_S = 1.0
TRACK_BUFFER_S = 3.0

# Fremdriftsandele for faserne
P_DETECT_END = 0.80
P_ANNOTATE_END = 0.95

OTHER_COLOR_BGR = (160, 160, 160)
UNKNOWN_COLOR_BGR = (255, 255, 255)


def _team_track_colors(assignment: TeamAssignment) -> dict[int, tuple[int, int, int]]:
    """Farve pr. track_id ud fra holdforslaget (til annoteret video)."""
    colors: dict[int, tuple[int, int, int]] = {}
    for tid, team in assignment.track_team.items():
        if team in (TEAM_HOME, TEAM_AWAY) and team in assignment.team_colors_bgr:
            colors[int(tid)] = tuple(int(c) for c in assignment.team_colors_bgr[team])  # type: ignore[assignment]
        elif team == TEAM_OTHER:
            colors[int(tid)] = OTHER_COLOR_BGR
        else:
            colors[int(tid)] = UNKNOWN_COLOR_BGR
    return colors


def _df_to_detections(group: pd.DataFrame) -> list[Detection]:
    out: list[Detection] = []
    for row in group.itertuples(index=False):
        tid = None if pd.isna(row.track_id) else int(row.track_id)
        out.append(Detection(int(row.frame_index), float(row.timestamp_s), str(row.class_name),
                             float(row.confidence), float(row.x1), float(row.y1), float(row.x2),
                             float(row.y2), tid))
    return out


class _Progress:
    """Throttlet skrivning af progress til databasen + annulleringskontrol."""

    def __init__(self, conn, run_id: int, cancel_check: Callable[[], bool] | None) -> None:
        self.conn = conn
        self.run_id = run_id
        self.cancel_check = cancel_check
        self._last = 0.0

    def __call__(self, progress: float, message: str, force: bool = False) -> None:
        now = time.monotonic()
        if self.cancel_check is not None and self.cancel_check():
            raise AnalysisCancelled("Analysen blev afbrudt.")
        if force or now - self._last >= PROGRESS_UPDATE_INTERVAL_S:
            self._last = now
            run = repo.get_run(self.conn, self.run_id)
            if run and run.get("status") == AnalysisStatus.FAILED.value:
                # Brugeren har afbrudt via UI'et.
                raise AnalysisCancelled("Analysen blev afbrudt af brugeren.")
            repo.update_run(self.conn, self.run_id, progress=round(min(max(progress, 0.0), 1.0), 4),
                            message=message)


def run_analysis(run_id: int, settings: Settings, cancel_check: Callable[[], bool] | None = None) -> None:
    """Kør hele analysen for en oprettet kørsel.

    Fejl fanges og gemmes som status ``fejlet`` med en forståelig dansk besked;
    undtagelsen rejses ikke videre (processen afsluttes pænt).
    """
    conn = get_connection(settings.database_path)
    run = repo.get_run(conn, run_id)
    if run is None:
        conn.close()
        raise ValueError(f"Analysekørsel {run_id} findes ikke.")
    output_dir = Path(run.get("output_dir") or settings.processed_dir / str(run["match_id"]) / f"run_{run_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_dir / "analysis.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(file_handler)
    progress = _Progress(conn, run_id, cancel_check)
    try:
        repo.update_run(conn, run_id, status=AnalysisStatus.RUNNING.value, output_dir=str(output_dir),
                        progress=0.0, message="Analyse startet", error=None)
        _run(conn, run_id, run, settings, output_dir, progress)
        repo.update_run(conn, run_id, status=AnalysisStatus.DONE.value, progress=1.0, message="Færdig")
        logger.info("Analyse %s færdig", run_id)
    except AnalysisCancelled as exc:
        logger.warning("Analyse %s afbrudt: %s", run_id, exc)
        repo.update_run(conn, run_id, status=AnalysisStatus.FAILED.value, error=str(exc), message="Afbrudt")
    except (VideoValidationError, ModelLoadError, AnalyzerError) as exc:
        logger.error("Analyse %s fejlede: %s", run_id, exc)
        repo.update_run(conn, run_id, status=AnalysisStatus.FAILED.value, error=str(exc), message="Fejlet")
    except MemoryError:
        logger.error("Analyse %s løb tør for hukommelse", run_id)
        repo.update_run(conn, run_id, status=AnalysisStatus.FAILED.value, message="Fejlet",
                        error="Der var ikke nok hukommelse. Prøv en lavere billedstørrelse (imgsz), "
                              "færre frames pr. sekund eller en kortere video.")
    except Exception as exc:  # noqa: BLE001 - sidste sikkerhedsnet; detaljer i loggen
        logger.error("Uventet fejl i analyse %s:\n%s", run_id, traceback.format_exc())
        repo.update_run(conn, run_id, status=AnalysisStatus.FAILED.value, message="Fejlet",
                        error=f"Uventet fejl: {exc}. Se analysis.log i outputmappen for detaljer.")
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()
        conn.close()


def _run(conn, run_id: int, run: dict, settings: Settings, output_dir: Path, progress: _Progress) -> None:
    rs = run.get("settings") or {}
    video = repo.get_video(conn, int(run["video_id"])) if run.get("video_id") else None
    if video is None:
        raise VideoValidationError("Kørslen har ingen tilknyttet video.")
    video_path = Path(video["file_path"])
    full_meta = read_metadata(video_path)
    max_seconds = rs.get("max_seconds")
    meta = effective_video_meta(full_meta, float(max_seconds) if max_seconds else None)
    end_s = meta.duration_s if meta is not full_meta else None
    sample_fps = float(rs.get("sample_fps") or settings.sample_fps)
    step = compute_frame_step(full_meta.fps, sample_fps)
    total = max(1, count_sampled_frames(meta, sample_fps))
    logger.info("Video %s: %dx%d, %.2f fps, %.1f s. Analyserer %d frames (hver %d.)",
                video_path.name, meta.width, meta.height, meta.fps, meta.duration_s, total, step)

    progress(0.01, "Indlæser YOLO-model …", force=True)
    model_name = str(rs.get("model_name") or settings.model_name)
    local_model = settings.models_dir / model_name
    model_path = str(local_model) if local_model.exists() else model_name
    tracker = PlayerTracker(
        model_path,
        device=str(rs.get("device") or settings.device),
        conf=float(rs.get("detection_conf") or settings.detection_conf),
        ball_conf=float(rs.get("ball_conf") or settings.ball_conf),
        iou=float(rs.get("iou") or settings.iou),
        imgsz=int(rs.get("imgsz") or settings.imgsz),
        tracker=str(rs.get("tracker") or settings.tracker),
        track_buffer_s=TRACK_BUFFER_S,
        sample_fps=full_meta.fps / step,
    )
    rs = {**rs, "device_used": tracker.device, "frame_step": step}
    repo.update_run(conn, run_id, settings=rs)

    save_background_frame(video_path, output_dir / "background.jpg", at_s=meta.duration_s / 2)

    # ---- Fase 1: detektion + tracking -------------------------------------------------
    colors = TeamColorAccumulator()
    buffer: list[Detection] = []
    n_frames = n_frames_players = n_frames_ball = 0
    t0 = time.monotonic()
    for frame in iter_frames(video_path, sample_fps=sample_fps, end_s=end_s):
        dets = tracker.update(frame)
        n_frames += 1
        has_player = False
        for d in dets:
            if d.class_name == CLASS_BALL:
                n_frames_ball += 1
            elif d.class_name == CLASS_PLAYER:
                has_player = True
                if d.track_id is not None and colors.sample_counts().get(d.track_id, 0) < MAX_COLOR_SAMPLES_PER_TRACK:
                    colors.add(d.track_id, extract_jersey_color(frame.image, (d.x1, d.y1, d.x2, d.y2)))
        n_frames_players += int(has_player)
        buffer.extend(dets)
        if len(buffer) >= DETECTION_FLUSH_SIZE:
            repo.insert_detections(conn, run_id, buffer)
            buffer = []
        elapsed = time.monotonic() - t0
        eta = elapsed / n_frames * max(total - n_frames, 0)
        progress(P_DETECT_END * n_frames / total,
                 f"Detektion og tracking: frame {n_frames}/{total} (ca. {math.ceil(eta)} s tilbage)")
    if buffer:
        repo.insert_detections(conn, run_id, buffer)
    if n_frames == 0:
        raise VideoValidationError("Der kunne ikke læses nogen billeder fra videoen.")
    logger.info("Fase 1 færdig: %d frames på %.1f s; frames med spillere: %d, med bold: %d",
                n_frames, time.monotonic() - t0, n_frames_players, n_frames_ball)

    # ---- Holdforslag + tracks ------------------------------------------------------------
    progress(P_DETECT_END, "Foreslår holdtilknytning ud fra trøjefarver …", force=True)
    assignment = classify_teams(colors.track_colors())
    df = repo.get_detections_df(conn, run_id)
    from src.analytics.statistics import track_summary  # lokal import for at holde modulgrænsen tydelig

    summary = track_summary(df)
    rows = []
    for r in summary.itertuples(index=False):
        tid = int(r.track_id)
        rows.append({
            "track_id": tid, "first_s": float(r.first_s), "last_s": float(r.last_s),
            "n_detections": int(r.n_detections), "mean_conf": float(r.mean_conf),
            "team": assignment.track_team.get(tid, TEAM_UNKNOWN),
            "team_confidence": float(assignment.track_confidence.get(tid, 0.0)),
            "team_source": "auto",
        })
    repo.upsert_tracks(conn, run_id, rows)
    team_colors = {k: [int(c) for c in v] for k, v in assignment.team_colors_bgr.items()}
    rs = {**rs, "team_colors_bgr": team_colors, "team_method": assignment.method,
          "team_notes": list(assignment.notes), "frames_analysed": n_frames,
          "frames_with_players": n_frames_players, "frames_with_ball": n_frames_ball}
    repo.update_run(conn, run_id, settings=rs)
    (output_dir / "team_colors.json").write_text(
        json.dumps({"team_colors_bgr": team_colors, "method": assignment.method, "notes": assignment.notes},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Fase 2: annoteret video ---------------------------------------------------------
    progress(P_DETECT_END, "Skriver annoteret video …", force=True)
    track_colors = _team_track_colors(assignment)
    by_frame = {int(k): g for k, g in df.groupby("frame_index", sort=False)} if not df.empty else {}
    annotated_path = output_dir / "annotated.mp4"
    with AnnotatedVideoWriter(annotated_path, full_meta.fps / step, (meta.width, meta.height)) as writer:
        for i, frame in enumerate(iter_frames(video_path, sample_fps=sample_fps, end_s=end_s), start=1):
            group = by_frame.get(frame.frame_index)
            dets = _df_to_detections(group) if group is not None else []
            writer.write(draw_detections(frame.image, dets, track_colors=track_colors, show_conf=True))
            progress(P_DETECT_END + (P_ANNOTATE_END - P_DETECT_END) * i / n_frames,
                     f"Skriver annoteret video: frame {i}/{n_frames}")
    repo.update_run(conn, run_id, annotated_video_path=str(annotated_path))

    # ---- Statistik, heatmaps, hændelser, rapport ----------------------------------------
    progress(P_ANNOTATE_END, "Beregner statistik, heatmaps og rapport …", force=True)
    build_outputs(conn, run_id, bins=settings.heatmap_bins)
