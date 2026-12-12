"""Generering af afledte resultater: statistik, heatmaps, hændelser og rapport.

Bruges både af den fulde analyse og af genberegning efter manuelle rettelser,
så begge veje giver præcis samme resultat ud fra de gemte detektioner.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.analytics.event_detection import detect_data_quality_events
from src.analytics.heatmaps import compute_heatmap, positions_from_detections, render_heatmap
from src.analytics.statistics import (
    compute_level1_statistics,
    derive_interpretations,
    team_by_track_from_tracks,
)
from src.core.types import TEAM_AWAY, TEAM_HOME, VideoMetadata
from src.database import repositories as repo
from src.reporting.report_generator import generate_report

logger = logging.getLogger(__name__)

BACKGROUND_FILE = "background.jpg"
MAX_TRACK_HEATMAPS = 12


def effective_video_meta(meta: VideoMetadata, max_seconds: float | None) -> VideoMetadata:
    """Returnér metadata for den del af videoen, der faktisk analyseres."""
    if not max_seconds or max_seconds <= 0 or max_seconds >= meta.duration_s:
        return meta
    frames = int(round(max_seconds * meta.fps))
    return VideoMetadata(
        path=meta.path, width=meta.width, height=meta.height, fps=meta.fps,
        frame_count=max(1, frames), duration_s=float(max_seconds), codec=meta.codec,
        file_size_bytes=meta.file_size_bytes,
    )


def team_names_for_match(match: dict[str, Any]) -> dict[str, str]:
    """Visningsnavne for holdlabels."""
    return {
        "home": match.get("home_team") or "Hjemmehold",
        "away": match.get("away_team") or "Udehold",
        "other": "Andre (dommer/målmand/øvrige)",
        "unknown": "Ukendt hold",
    }


def save_background_frame(video_path: str | Path, out_path: Path, at_s: float) -> Path | None:
    """Gem ét frame fra videoen som baggrund til heatmaps."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(at_s * fps)))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    return out_path


def _render_one(df: pd.DataFrame, meta: VideoMetadata, bins: tuple[int, int], background: np.ndarray | None,
                out_path: Path, title: str, **filters: Any) -> Path | None:
    points = positions_from_detections(df, meta.width, meta.height, **filters)
    if len(points) == 0:
        return None
    heat = compute_heatmap(points, bins=bins)
    return render_heatmap(heat, out_path, background_bgr=background, title=f"{title} ({len(points)} positioner)")


def build_heatmaps(conn: sqlite3.Connection, run_id: int, df: pd.DataFrame, tracks_df: pd.DataFrame,
                   meta: VideoMetadata, output_dir: Path, team_names: dict[str, str],
                   bins: tuple[int, int]) -> dict[str, Path]:
    """Generér heatmaps for alle spillere, hvert hold og de længste tracks."""
    repo.delete_heatmaps_for_run(conn, run_id)
    bg_path = output_dir / BACKGROUND_FILE
    background = cv2.imread(str(bg_path)) if bg_path.exists() else None
    team_by_track = team_by_track_from_tracks(tracks_df)
    result: dict[str, Path] = {}

    p = _render_one(df, meta, bins, background, output_dir / "heatmap_all.png", "Alle detekterede spillere")
    if p:
        result["all"] = p
        repo.add_heatmap(conn, run_id, "all", None, str(p))
    for team in (TEAM_HOME, TEAM_AWAY):
        if team not in team_by_track.values():
            continue
        p = _render_one(df, meta, bins, background, output_dir / f"heatmap_{team}.png",
                        team_names.get(team, team), team_by_track=team_by_track, team=team)
        if p:
            result[team] = p
            repo.add_heatmap(conn, run_id, "team", team, str(p))
    if not tracks_df.empty:
        longest = tracks_df.sort_values("n_detections", ascending=False).head(MAX_TRACK_HEATMAPS)
        for tid in longest["track_id"].astype(int):
            p = _render_one(df, meta, bins, background, output_dir / f"heatmap_track_{tid}.png",
                            f"Track #{tid}", track_id=int(tid))
            if p:
                result[f"track_{tid}"] = p
                repo.add_heatmap(conn, run_id, "track", int(tid), str(p))
    return result


def build_outputs(conn: sqlite3.Connection, run_id: int, bins: tuple[int, int] = (64, 40)) -> Path | None:
    """Beregn statistik, heatmaps, datakvalitetshændelser og rapport for en kørsel.

    Forudsætter at detektioner og tracks er gemt. Returnerer stien til rapporten.
    """
    run = repo.get_run(conn, run_id)
    if run is None:
        raise ValueError(f"Kørsel {run_id} findes ikke")
    match = repo.get_match(conn, int(run["match_id"])) or {}
    video = repo.get_video(conn, int(run["video_id"])) if run.get("video_id") else None
    if video is None:
        raise ValueError("Kørslen har ingen video")
    rs = run.get("settings") or {}
    sample_fps = float(rs.get("sample_fps") or 5.0)
    full_meta = VideoMetadata(
        path=video["file_path"], width=int(video["width"]), height=int(video["height"]),
        fps=float(video["fps"]), frame_count=int(video["frame_count"]),
        duration_s=float(video["duration_s"]), codec=video.get("codec") or "",
        file_size_bytes=int(video.get("file_size_bytes") or 0),
    )
    meta = effective_video_meta(full_meta, rs.get("max_seconds"))
    output_dir = Path(run["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    team_names = team_names_for_match(match)

    df = repo.get_detections_df(conn, run_id)
    tracks_df = repo.get_tracks_df(conn, run_id)

    stats = compute_level1_statistics(df, tracks_df, meta, sample_fps,
                                      min_track_seconds=float(rs.get("min_track_seconds") or 1.0))
    stats = stats + derive_interpretations(stats)
    repo.replace_statistics(conn, run_id, stats)

    heatmaps = build_heatmaps(conn, run_id, df, tracks_df, meta, output_dir, team_names, bins)

    repo.delete_auto_events_for_run(conn, run_id)
    for ev in detect_data_quality_events(df, sample_fps, meta.duration_s):
        repo.add_event(conn, int(run["match_id"]), ev, run_id=run_id)
    events = repo.list_events(conn, int(run["match_id"]))
    events = [e for e in events if e.get("run_id") in (None, run_id)]

    report_md = generate_report(match, meta, stats, events, heatmaps, team_names)
    report_path = output_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    repo.update_run(conn, run_id, report_path=str(report_path))
    logger.info("Output genereret for kørsel %s: %d statistikker, %d heatmaps", run_id, len(stats), len(heatmaps))
    return report_path
