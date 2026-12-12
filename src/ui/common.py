"""Fælles hjælpefunktioner til Streamlit-siderne.

Siderne må ikke indeholde SQL: al databaseadgang går gennem
``src.database.repositories`` via :func:`db`, som åbner en kortlivet
forbindelse (autocommit) og lukker den igen.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import Settings
from src.core.types import (
    TEAM_AWAY,
    TEAM_HOME,
    TEAM_OTHER,
    TEAM_UNKNOWN,
    AnalysisStatus,
    DataCategory,
    DataQuality,
    StatResult,
    ValidationStatus,
)
from src.database import repositories
from src.database.db import get_connection

logger = logging.getLogger(__name__)

MATCH_KEY = "match_id"
_FLASH_KEY = "_flash_messages"

STATUS_LABELS: dict[str, str] = {
    AnalysisStatus.PENDING.value: "⏳ Afventer",
    AnalysisStatus.RUNNING.value: "🔄 I gang",
    AnalysisStatus.DONE.value: "✅ Færdig",
    AnalysisStatus.FAILED.value: "❌ Fejlet",
}
ACTIVE_STATUSES: frozenset[str] = frozenset(
    {AnalysisStatus.PENDING.value, AnalysisStatus.RUNNING.value}
)

QUALITY_LABELS: dict[str, str] = {
    DataQuality.GOOD.value: "🟢 god",
    DataQuality.UNCERTAIN.value: "🟡 usikker",
    DataQuality.INSUFFICIENT.value: "🔴 utilstrækkelig",
}

CATEGORY_LABELS: dict[str, str] = {
    DataCategory.OBSERVED.value: "Observeret data",
    DataCategory.COMPUTED.value: "Beregnet statistik",
    DataCategory.INTERPRETATION.value: "Forsigtige fortolkninger",
}

VALIDATION_LABELS: dict[str, str] = {
    ValidationStatus.AUTO.value: "🤖 Automatisk (ikke kontrolleret)",
    ValidationStatus.CONFIRMED.value: "✅ Bekræftet",
    ValidationStatus.REJECTED.value: "🚫 Afvist",
    ValidationStatus.MANUAL.value: "✍️ Manuel",
    ValidationStatus.UNKNOWN.value: "❔ Ukendt",
}

TEAM_KEYS: tuple[str, ...] = (TEAM_HOME, TEAM_AWAY, TEAM_OTHER, TEAM_UNKNOWN)


# --------------------------------------------------------------------------- database


@contextmanager
def db(settings: Settings) -> Iterator[Any]:
    """Åbn en kortlivet databaseforbindelse og luk den igen."""
    conn = get_connection(settings.database_path)
    try:
        yield conn
    finally:
        conn.close()


@st.cache_data(max_entries=3, show_spinner="Indlæser detektioner …")
def load_detections(db_path: str, run_id: int) -> pd.DataFrame:
    """Detektioner for en færdig kørsel (ændres ikke efter analysen → kan caches)."""
    conn = get_connection(db_path)
    try:
        return repositories.get_detections_df(conn, run_id)
    finally:
        conn.close()


# --------------------------------------------------------------------------- flash messages


def flash(message: str, kind: str = "success") -> None:
    """Gem en besked, der vises efter næste ``st.rerun()``."""
    st.session_state.setdefault(_FLASH_KEY, []).append((kind, message))


def show_flash() -> None:
    """Vis og ryd gemte beskeder."""
    for kind, message in st.session_state.pop(_FLASH_KEY, []):
        getattr(st, kind if kind in {"success", "info", "warning", "error"} else "info")(message)


# --------------------------------------------------------------------------- selection / guards


def get_selected_match_id() -> int | None:
    value = st.session_state.get(MATCH_KEY)
    return int(value) if value is not None else None


def set_selected_match_id(match_id: int | None) -> None:
    st.session_state[MATCH_KEY] = match_id


def require_match(settings: Settings) -> dict[str, Any] | None:
    """Returnér den valgte kamp, eller vis en tom-tilstand og returnér None."""
    match_id = get_selected_match_id()
    match = None
    if match_id is not None:
        with db(settings) as conn:
            match = repositories.get_match(conn, match_id)
    if match is None:
        st.info("Vælg eller opret en kamp først (siden **Kampe** eller menuen til venstre).")
    return match


def require_finished_run(settings: Settings, match_id: int) -> dict[str, Any] | None:
    """Returnér kampens seneste færdige kørsel, eller vis en tom-tilstand."""
    with db(settings) as conn:
        run = repositories.get_latest_finished_run(conn, match_id)
        latest = repositories.get_latest_run(conn, match_id)
    if run is None:
        msg = "Ingen færdig analyse endnu. Upload en video og start analysen under **Upload & analyse**."
        if latest is not None and latest.get("status") in ACTIVE_STATUSES:
            msg = "Analysen kører stadig – se fremdriften under **Upload & analyse**."
        st.info(msg)
        return None
    if latest is not None and latest["id"] != run["id"]:
        st.caption(
            f"Viser resultater fra analysekørsel #{run['id']} (seneste færdige). "
            f"Nyeste kørsel #{latest['id']} har status {status_label(latest.get('status'))}."
        )
    return run


# --------------------------------------------------------------------------- formatting


def status_label(status: str | None) -> str:
    return STATUS_LABELS.get(status or "", status or "ukendt")


def match_label(match: dict[str, Any]) -> str:
    """'Hjemme – Ude (dato) · status' til kampvælgeren."""
    date_txt = match.get("match_date") or "uden dato"
    status = match.get("latest_run_status")
    if status:
        status_txt = status_label(status)
    elif match.get("video_id"):
        status_txt = "video uploadet"
    else:
        status_txt = "ingen video"
    return f"{match.get('home_team')} – {match.get('away_team')} ({date_txt}) · {status_txt}"


def team_names(match: dict[str, Any] | None) -> dict[str, str]:
    """TEAM_* → visningsnavn (bruger kampens holdnavne)."""
    names = {TEAM_HOME: "Hjemme", TEAM_AWAY: "Ude", TEAM_OTHER: "Andet (dommer/målmand/outlier)",
             TEAM_UNKNOWN: "Ukendt"}
    if match:
        if match.get("home_team"):
            names[TEAM_HOME] = str(match["home_team"])
        if match.get("away_team"):
            names[TEAM_AWAY] = str(match["away_team"])
    return names


def fmt_time(seconds: Any) -> str:
    """Sekunder → 'm:ss' eller 't:mm:ss'."""
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return "–"
    if not math.isfinite(s):
        return "–"
    total = int(round(max(s, 0.0)))
    h, rem = divmod(total, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_bytes(n: Any) -> str:
    try:
        size = float(n)
    except (TypeError, ValueError):
        return "–"
    if size < 1024:
        return f"{int(size)} B"
    for unit in ("KB", "MB", "GB"):
        size /= 1024
        if size < 1024 or unit == "GB":
            break
    return f"{size:.1f} {unit}".replace(".", ",")


def fmt_num(value: Any, digits: int = 2) -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "–"
    if not math.isfinite(f):
        return "–"
    return f"{f:.{digits}f}".replace(".", ",")


def existing_file(path: Any) -> Path | None:
    """Path hvis filen findes, ellers None."""
    if not path:
        return None
    p = Path(str(path))
    return p if p.is_file() else None


def video_metadata_table(video: dict[str, Any]) -> pd.DataFrame:
    rows = [
        ("Originalt filnavn", video.get("original_filename") or "–"),
        ("Opløsning", f"{video.get('width')} × {video.get('height')} px"),
        ("Billeder pr. sekund (fps)", fmt_num(video.get("fps"), 2)),
        ("Antal frames", str(video.get("frame_count") or "–")),
        ("Varighed", f"{fmt_time(video.get('duration_s'))} ({fmt_num(video.get('duration_s'), 1)} s)"),
        ("Codec", video.get("codec") or "–"),
        ("Filstørrelse", fmt_bytes(video.get("file_size_bytes"))),
        ("Uploadet", (video.get("uploaded_at") or "–")[:19].replace("T", " ")),
        ("Gemt som", video.get("file_path") or "–"),
    ]
    return pd.DataFrame(rows, columns=["Egenskab", "Værdi"])


# --------------------------------------------------------------------------- conversions


def stats_from_rows(rows: list[dict[str, Any]]) -> list[StatResult]:
    """Statistikrækker fra databasen → StatResult (til ``stats_to_dataframe``)."""
    out: list[StatResult] = []
    for r in rows:
        try:
            category = DataCategory(r.get("category"))
        except ValueError:
            category = DataCategory.COMPUTED
        try:
            quality = DataQuality(r.get("quality"))
        except ValueError:
            quality = DataQuality.UNCERTAIN
        out.append(StatResult(
            key=str(r.get("key") or ""),
            label=str(r.get("label") or r.get("key") or ""),
            value=r.get("value"),
            unit=r.get("unit") or "",
            level=int(r.get("level") or 1),
            category=category,
            method=r.get("method") or "",
            quality=quality,
            note=r.get("note") or "",
            team=r.get("team"),
            period=r.get("period") or "hele_videoen",
        ))
    return out


def _parse_color(value: Any) -> tuple[int, int, int] | None:
    try:
        seq = list(value)
        if len(seq) >= 3:
            return int(seq[0]), int(seq[1]), int(seq[2])
    except (TypeError, ValueError):
        pass
    return None


def team_colors_for_run(run: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    """Holdfarver (BGR) for en kørsel.

    Leder i run-settings efter ``team_colors_bgr`` (eller ``team_colors``) og ellers
    efter filen ``team_colors.json`` i kørslens outputmappe. Tom dict hvis ukendt.
    """
    raw: Any = None
    settings = run.get("settings") or {}
    for key in ("team_colors_bgr", "team_colors"):
        if isinstance(settings.get(key), dict):
            raw = settings[key]
            break
    if raw is None and run.get("output_dir"):
        f = Path(run["output_dir"]) / "team_colors.json"
        if f.is_file():
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                raw = data.get("team_colors_bgr", data) if isinstance(data, dict) else None
            except (OSError, ValueError):
                raw = None
    out: dict[str, tuple[int, int, int]] = {}
    if isinstance(raw, dict):
        for team, color in raw.items():
            parsed = _parse_color(color)
            if parsed is not None:
                out[str(team)] = parsed
    return out


def bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = (max(0, min(255, int(c))) for c in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


IMAGE_COORD_WARNING = (
    "Alle positioner er **billedkoordinater** – ikke kalibreret til banen. Kameraet kan "
    "panorere og zoome, så 'venstre del af billedet' er ikke det samme som 'venstre del af banen'."
)
