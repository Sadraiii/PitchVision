"""Datakvalitetshændelser: perioder uden detekterede spillere eller bold.

Disse "hændelser" er observationer om *datagrundlaget* (hvad detektoren så eller
ikke så), ikke fodboldhændelser. En periode uden spillere kan skyldes nærbilleder,
replays, reklamer, kameraudsnit eller detektionsfejl. Fodboldhændelser (skud, mål
osv.) registreres manuelt af brugeren i MVP.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.core.types import CLASS_BALL, CLASS_PLAYER, EventSuggestion, ValidationStatus

EVENT_NO_PLAYERS = "datakvalitet_ingen_spillere"
EVENT_NO_BALL = "bold_ikke_synlig"

#: Maskinnavn → dansk label. Automatiske datakvalitetstyper + manuelle fodboldtyper.
EVENT_TYPES: dict[str, str] = {
    EVENT_NO_PLAYERS: "Datakvalitet: ingen spillere detekteret",
    EVENT_NO_BALL: "Datakvalitet: bold ikke synlig",
    "skud": "Skud",
    "maal": "Mål",
    "hjoernespark": "Hjørnespark",
    "frispark": "Frispark",
    "indkast": "Indkast",
    "afleveringer": "Afleveringer",
    "boldtab": "Boldtab",
    "andet": "Andet",
}

#: Typer der genereres automatisk (observationer om data, ikke fodbold).
AUTO_EVENT_TYPES: frozenset[str] = frozenset({EVENT_NO_PLAYERS, EVENT_NO_BALL})

#: Typer brugeren kan oprette manuelt.
MANUAL_EVENT_TYPES: tuple[str, ...] = tuple(k for k in EVENT_TYPES if k not in AUTO_EVENT_TYPES)

METHOD_GAPS = "gab_i_detektioner_v1"


def _fmt_s(value: float) -> str:
    """Formatér sekunder med dansk decimalkomma."""
    return f"{value:.1f}".replace(".", ",")


def _sample_interval(detections_df: pd.DataFrame, sample_fps: float) -> float:
    """Tid mellem analyserede frames. Bruger sample_fps, ellers median af observerede skridt."""
    if sample_fps and sample_fps > 0 and math.isfinite(sample_fps):
        return 1.0 / float(sample_fps)
    if detections_df is None or detections_df.empty or "timestamp_s" not in detections_df.columns:
        return 0.0
    ts = np.unique(detections_df["timestamp_s"].dropna().to_numpy(dtype=float))
    if ts.size < 2:
        return 0.0
    diffs = np.diff(ts)
    diffs = diffs[diffs > 0]
    return float(np.median(diffs)) if diffs.size else 0.0


def find_gaps(
    timestamps: np.ndarray,
    video_duration_s: float,
    dt: float,
    min_gap_s: float,
) -> list[tuple[float, float]]:
    """Find sammenhængende perioder uden observationer.

    En periode går fra det første analyserede frame *uden* observation til det
    første frame, hvor der igen er en observation (eller videoens slutning).
    Varigheden svarer dermed til antal manglende frames × ``dt``.

    Args:
        timestamps: Tidspunkter (s) for frames hvor objektet blev observeret.
        video_duration_s: Videoens længde i sekunder.
        dt: Tid mellem analyserede frames (0 hvis ukendt).
        min_gap_s: Mindste varighed for at en periode rapporteres.

    Returns:
        Liste af (start_s, end_s) sorteret efter start.
    """
    duration = max(float(video_duration_s or 0.0), 0.0)
    ts = np.unique(np.asarray(timestamps, dtype=float))
    ts = ts[np.isfinite(ts)]
    gaps: list[tuple[float, float]] = []
    if ts.size == 0:
        if duration >= min_gap_s and duration > 0:
            gaps.append((0.0, duration))
        return gaps

    # Før første observation
    first = float(ts[0])
    if first >= min_gap_s and first > 0:
        gaps.append((0.0, first))
    # Mellem observationer
    for prev, nxt in zip(ts[:-1], ts[1:]):
        start = float(prev) + dt
        end = float(nxt)
        if end - start >= min_gap_s and end > start:
            gaps.append((start, end))
    # Efter sidste observation
    last_start = float(ts[-1]) + dt
    end = max(duration, float(ts[-1]))
    if end - last_start >= min_gap_s and end > last_start:
        gaps.append((last_start, end))
    return [(round(s, 3), round(e, 3)) for s, e in gaps]


def detect_data_quality_events(
    detections_df: pd.DataFrame,
    sample_fps: float,
    video_duration_s: float,
    min_gap_s: float = 3.0,
) -> list[EventSuggestion]:
    """Find perioder uden spillere (``datakvalitet_ingen_spillere``) og uden bold (``bold_ikke_synlig``).

    Metode: tidspunkterne for analyserede frames med mindst én detektion af den
    pågældende klasse sorteres; huller på mindst ``min_gap_s`` sekunder (inkl. ved
    videoens start og slutning) rapporteres som hændelser med status AUTO og
    ``confidence=None`` (det er en direkte observation, ikke en model-sikkerhed).

    Begrænsning: frames uden nogen detektioner gemmes ikke, så et hul kan også
    skyldes, at analysen kun dækkede en del af videoen.

    Args:
        detections_df: Detektioner (``timestamp_s, class_name, ...``).
        sample_fps: Analyserede frames pr. sekund (bruges til frame-intervallet).
        video_duration_s: Videoens længde i sekunder.
        min_gap_s: Mindste periodelængde i sekunder.

    Returns:
        Liste af EventSuggestion sorteret efter starttid.
    """
    dt = _sample_interval(detections_df, sample_fps)
    has_data = (
        detections_df is not None
        and not detections_df.empty
        and {"timestamp_s", "class_name"}.issubset(detections_df.columns)
    )
    events: list[EventSuggestion] = []
    for class_name, event_type, what in (
        (CLASS_PLAYER, EVENT_NO_PLAYERS, "spillere"),
        (CLASS_BALL, EVENT_NO_BALL, "bold"),
    ):
        if has_data:
            ts = detections_df.loc[detections_df["class_name"] == class_name, "timestamp_s"]
            ts_arr = ts.dropna().to_numpy(dtype=float)
        else:
            ts_arr = np.zeros(0, dtype=float)
        for start, end in find_gaps(ts_arr, video_duration_s, dt, min_gap_s):
            length = end - start
            n_frames = int(round(length / dt)) if dt > 0 else None
            frames_txt = f" (ca. {n_frames} analyserede frames)" if n_frames else ""
            if class_name == CLASS_PLAYER:
                cause = ("Kan skyldes nærbilleder, replays, reklamer, kameraudsnit, "
                         "detektionsfejl eller at analysen ikke dækkede perioden.")
            else:
                cause = ("Bolden er lille og ofte skjult eller sløret; perioden betyder ikke "
                         "nødvendigvis, at bolden var ude af spil.")
            events.append(
                EventSuggestion(
                    event_type=event_type,
                    start_s=float(start),
                    end_s=float(end),
                    confidence=None,
                    method=METHOD_GAPS,
                    validation_status=ValidationStatus.AUTO,
                    description=(
                        f"Ingen {what} detekteret i {_fmt_s(length)} s{frames_txt}. {cause} "
                        "Observation om datagrundlaget – ikke en fodboldhændelse."
                    ),
                )
            )
    events.sort(key=lambda e: (e.start_s, e.event_type))
    return events
