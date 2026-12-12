"""Repository-funktioner: al SQL for applikationen samles her.

Alle funktioner tager en åben forbindelse (fra :func:`src.database.db.get_connection`
eller :func:`src.database.db.connect`) som første argument og returnerer ``dict``,
lister af ``dict`` eller DataFrames. Funktioner med flere sætninger kører atomart
via :func:`src.database.db.transaction`.

Enums (``AnalysisStatus``, ``ValidationStatus``, ``DataCategory``, ``DataQuality``)
gemmes som deres ``.value``-strenge. Kolonnenavne i ``update_*``-funktioner
valideres mod en whitelist, så kwargs aldrig kan injicere SQL.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.core.errors import NotFoundError
from src.core.types import (
    AnalysisStatus,
    Detection,
    EventSuggestion,
    StatResult,
    ValidationStatus,
    VideoMetadata,
)
from src.database.db import transaction, utc_now_iso

DETECTION_BATCH_SIZE: int = 5000

DETECTION_COLUMNS: list[str] = [
    "frame_index", "timestamp_s", "class_name", "confidence",
    "x1", "y1", "x2", "y2", "track_id",
]

TRACK_COLUMNS: list[str] = [
    "track_id", "first_s", "last_s", "n_detections", "mean_conf",
    "team", "team_confidence", "team_source",
]

TEAM_SOURCE_AUTO = "auto"
TEAM_SOURCE_MANUAL = "manuel"

_MATCH_UPDATABLE: frozenset[str] = frozenset(
    {"home_team", "away_team", "match_date", "competition", "duration_min", "notes"}
)
_RUN_UPDATABLE: frozenset[str] = frozenset(
    {"status", "progress", "message", "error", "settings_json", "output_dir",
     "annotated_video_path", "report_path", "pid", "started_at", "finished_at"}
)
_EVENT_UPDATABLE: frozenset[str] = frozenset(
    {"event_type", "start_s", "end_s", "team", "track_id", "confidence",
     "method", "validation_status", "description"}
)


# --------------------------------------------------------------------------- helpers


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return None if row is None else dict(row)


def _rows_to_dicts(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def _to_db(value: Any) -> Any:
    """Konvertér Python-værdier til noget sqlite3 kan gemme."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _to_text(value: Any) -> str | None:
    """Tekstrepræsentation til manual_corrections.old_value/new_value."""
    value = _to_db(value)
    return None if value is None else str(value)


def _check_fields(fields: Mapping[str, Any], allowed: frozenset[str], entity: str) -> None:
    bad = sorted(set(fields) - allowed)
    if bad:
        raise ValueError(
            f"Ugyldige felter for {entity}: {', '.join(bad)}. "
            f"Tilladte felter: {', '.join(sorted(allowed))}."
        )


def _build_set_clause(fields: Mapping[str, Any]) -> tuple[str, list[Any]]:
    """Byg ``col = ?, ...`` fra allerede whitelistede feltnavne."""
    cols = list(fields)
    return ", ".join(f"{c} = ?" for c in cols), [_to_db(fields[c]) for c in cols]


def _log_correction(
    conn: sqlite3.Connection,
    match_id: int,
    run_id: int | None,
    entity_type: str,
    entity_id: int | None,
    field: str,
    old_value: Any,
    new_value: Any,
) -> None:
    conn.execute(
        "INSERT INTO manual_corrections (match_id, run_id, entity_type, entity_id, field, "
        "old_value, new_value, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (match_id, run_id, entity_type, entity_id, field,
         _to_text(old_value), _to_text(new_value), utc_now_iso()),
    )


# --------------------------------------------------------------------------- matches


def create_match(
    conn: sqlite3.Connection,
    home_team: str,
    away_team: str,
    match_date: date | str | None,
    competition: str | None = None,
    duration_min: float | None = None,
    notes: str | None = None,
) -> int:
    """Opret en kamp og returnér dens id."""
    now = utc_now_iso()
    cur = conn.execute(
        "INSERT INTO matches (home_team, away_team, match_date, competition, duration_min, "
        "notes, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (home_team, away_team, _to_db(match_date), competition, duration_min, notes, now, now),
    )
    return int(cur.lastrowid)


def get_match(conn: sqlite3.Connection, match_id: int) -> dict[str, Any] | None:
    """Hent en kamp som dict (None hvis den ikke findes)."""
    return _row_to_dict(conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone())


def list_matches(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """List alle kampe (nyeste først) med seneste analysekørsel og video.

    Ud over kolonnerne fra ``matches`` indeholder hver dict:
    ``latest_run_id``, ``latest_run_status``, ``latest_run_progress``,
    ``latest_run_message``, ``latest_run_started_at``, ``latest_run_finished_at``,
    ``video_id``, ``video_filename`` (originalt filnavn) og ``video_path``.
    Felterne er None, hvis der ikke findes run/video.
    """
    sql = """
        SELECT m.*,
               r.id          AS latest_run_id,
               r.status      AS latest_run_status,
               r.progress    AS latest_run_progress,
               r.message     AS latest_run_message,
               r.started_at  AS latest_run_started_at,
               r.finished_at AS latest_run_finished_at,
               v.id                AS video_id,
               v.original_filename AS video_filename,
               v.file_path         AS video_path
        FROM matches m
        LEFT JOIN analysis_runs r
               ON r.id = (SELECT MAX(r2.id) FROM analysis_runs r2 WHERE r2.match_id = m.id)
        LEFT JOIN videos v
               ON v.id = (SELECT MAX(v2.id) FROM videos v2 WHERE v2.match_id = m.id)
        ORDER BY m.match_date DESC, m.id DESC
    """
    return _rows_to_dicts(conn.execute(sql).fetchall())


def update_match(conn: sqlite3.Connection, match_id: int, **fields: Any) -> None:
    """Opdatér felter på en kamp (whitelistet). Rejser NotFoundError/ValueError."""
    _check_fields(fields, _MATCH_UPDATABLE, "kamp")
    if not fields:
        return
    set_clause, params = _build_set_clause(fields)
    cur = conn.execute(
        f"UPDATE matches SET {set_clause}, updated_at = ? WHERE id = ?",
        (*params, utc_now_iso(), match_id),
    )
    if cur.rowcount == 0:
        raise NotFoundError(f"Kampen med id {match_id} findes ikke.")


def delete_match(conn: sqlite3.Connection, match_id: int) -> list[str]:
    """Slet en kamp og alt tilknyttet (via ON DELETE CASCADE).

    Returns:
        Unikke filstier/mapper, som kalderen skal slette fra disk: videofilernes
        stier og hver analysekørsels ``output_dir`` (samt annoteret video/rapport,
        hvis de ligger uden for output_dir).

    Raises:
        NotFoundError: Hvis kampen ikke findes.
    """
    with transaction(conn):
        if get_match(conn, match_id) is None:
            raise NotFoundError(f"Kampen med id {match_id} findes ikke.")
        paths: list[str] = []
        for row in conn.execute(
            "SELECT file_path FROM videos WHERE match_id = ? ORDER BY id", (match_id,)
        ):
            paths.append(row["file_path"])
        for row in conn.execute(
            "SELECT output_dir, annotated_video_path, report_path FROM analysis_runs "
            "WHERE match_id = ? ORDER BY id",
            (match_id,),
        ):
            out_dir = row["output_dir"]
            if out_dir:
                paths.append(out_dir)
            for p in (row["annotated_video_path"], row["report_path"]):
                if p and not (out_dir and _is_within(p, out_dir)):
                    paths.append(p)
        conn.execute("DELETE FROM matches WHERE id = ?", (match_id,))
    seen: set[str] = set()
    unique: list[str] = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _is_within(path: str, directory: str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- videos


def add_video(
    conn: sqlite3.Connection,
    match_id: int,
    file_path: str | Path,
    original_filename: str,
    meta: VideoMetadata,
) -> int:
    """Registrér en uploadet video for en kamp og returnér video-id."""
    cur = conn.execute(
        "INSERT INTO videos (match_id, file_path, original_filename, width, height, fps, "
        "frame_count, duration_s, codec, file_size_bytes, uploaded_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (match_id, str(file_path), original_filename, meta.width, meta.height, meta.fps,
         meta.frame_count, meta.duration_s, meta.codec, meta.file_size_bytes, utc_now_iso()),
    )
    return int(cur.lastrowid)


def get_video_for_match(conn: sqlite3.Connection, match_id: int) -> dict[str, Any] | None:
    """Hent den senest uploadede video for en kamp (None hvis ingen)."""
    return _row_to_dict(conn.execute(
        "SELECT * FROM videos WHERE match_id = ? ORDER BY id DESC LIMIT 1", (match_id,)
    ).fetchone())


def get_video(conn: sqlite3.Connection, video_id: int) -> dict[str, Any] | None:
    """Hent en video ud fra id (None hvis den ikke findes)."""
    return _row_to_dict(conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone())


# --------------------------------------------------------------------------- runs


def _run_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """Run-række som dict, med ekstra nøgle ``settings`` (parset settings_json)."""
    if row is None:
        return None
    d = dict(row)
    try:
        d["settings"] = json.loads(d["settings_json"]) if d.get("settings_json") else {}
    except (TypeError, ValueError):
        d["settings"] = {}
    return d


def create_run(conn: sqlite3.Connection, match_id: int, video_id: int | None,
               settings: Mapping[str, Any] | None) -> int:
    """Opret en analysekørsel med status ``afventer`` og progress 0. Returnér run-id.

    ``settings`` serialiseres som JSON (ikke-JSON-værdier som Path via ``str``).
    """
    cur = conn.execute(
        "INSERT INTO analysis_runs (match_id, video_id, status, progress, settings_json) "
        "VALUES (?, ?, ?, ?, ?)",
        (match_id, video_id, AnalysisStatus.PENDING.value, 0.0,
         json.dumps(dict(settings or {}), default=str, ensure_ascii=False)),
    )
    return int(cur.lastrowid)


def update_run(conn: sqlite3.Connection, run_id: int, **fields: Any) -> None:
    """Opdatér felter på en analysekørsel (whitelistet).

    Tilladte felter: status, progress, message, error, settings_json, output_dir,
    annotated_video_path, report_path, pid, started_at, finished_at. Desuden
    accepteres ``settings`` (dict), som gemmes som settings_json.

    Bekvemmelighed: sættes ``status`` til ``i_gang`` uden ``started_at``, sættes
    started_at til nu (hvis den er tom). Sættes status til ``faerdig``/``fejlet``
    uden ``finished_at``, sættes finished_at til nu.

    Raises:
        ValueError: Ved ukendte feltnavne.
        NotFoundError: Hvis kørslen ikke findes.
    """
    if "settings" in fields:
        fields["settings_json"] = json.dumps(
            dict(fields.pop("settings") or {}), default=str, ensure_ascii=False)
    _check_fields(fields, _RUN_UPDATABLE, "analysekørsel")
    if not fields:
        return
    extra_sql = ""
    extra_params: list[Any] = []
    status = fields.get("status")
    if status is not None:
        status_val = _to_db(status)
        if status_val == AnalysisStatus.RUNNING.value and "started_at" not in fields:
            extra_sql = ", started_at = COALESCE(started_at, ?)"
            extra_params.append(utc_now_iso())
        elif (status_val in (AnalysisStatus.DONE.value, AnalysisStatus.FAILED.value)
              and "finished_at" not in fields):
            fields["finished_at"] = utc_now_iso()
    set_clause, params = _build_set_clause(fields)
    cur = conn.execute(
        f"UPDATE analysis_runs SET {set_clause}{extra_sql} WHERE id = ?",
        (*params, *extra_params, run_id),
    )
    if cur.rowcount == 0:
        raise NotFoundError(f"Analysekørslen med id {run_id} findes ikke.")


def get_run(conn: sqlite3.Connection, run_id: int) -> dict[str, Any] | None:
    """Hent en analysekørsel (med parset ``settings``) eller None."""
    return _run_dict(conn.execute("SELECT * FROM analysis_runs WHERE id = ?", (run_id,)).fetchone())


def get_latest_run(conn: sqlite3.Connection, match_id: int) -> dict[str, Any] | None:
    """Hent kampens seneste analysekørsel (uanset status) eller None."""
    return _run_dict(conn.execute(
        "SELECT * FROM analysis_runs WHERE match_id = ? ORDER BY id DESC LIMIT 1", (match_id,)
    ).fetchone())


def list_runs(conn: sqlite3.Connection, match_id: int) -> list[dict[str, Any]]:
    """List kampens analysekørsler, nyeste først."""
    rows = conn.execute(
        "SELECT * FROM analysis_runs WHERE match_id = ? ORDER BY id DESC", (match_id,)
    ).fetchall()
    return [d for d in (_run_dict(r) for r in rows) if d is not None]


def get_latest_finished_run(conn: sqlite3.Connection, match_id: int) -> dict[str, Any] | None:
    """Hent kampens seneste kørsel med status ``faerdig`` eller None."""
    return _run_dict(conn.execute(
        "SELECT * FROM analysis_runs WHERE match_id = ? AND status = ? ORDER BY id DESC LIMIT 1",
        (match_id, AnalysisStatus.DONE.value),
    ).fetchone())


def mark_stale_runs_failed(conn: sqlite3.Connection, alive_check: Callable[[int], bool]) -> int:
    """Markér hængende kørsler som fejlet (bruges ved app-start efter nedbrud).

    Alle kørsler med status ``i_gang``, hvis ``pid`` er tom eller hvor
    ``alive_check(pid)`` returnerer False, sættes til ``fejlet`` med en dansk fejlbesked.

    Returns:
        Antal kørsler, der blev markeret som fejlet.
    """
    rows = conn.execute(
        "SELECT id, pid FROM analysis_runs WHERE status = ?", (AnalysisStatus.RUNNING.value,)
    ).fetchall()
    stale = [int(r["id"]) for r in rows if r["pid"] is None or not alive_check(int(r["pid"]))]
    if not stale:
        return 0
    now = utc_now_iso()
    with transaction(conn):
        for run_id in stale:
            conn.execute(
                "UPDATE analysis_runs SET status = ?, error = ?, message = ?, finished_at = ? "
                "WHERE id = ? AND status = ?",
                (AnalysisStatus.FAILED.value,
                 "Analyseprocessen stoppede uventet (processen kører ikke længere). "
                 "Start analysen igen.",
                 "Analysen blev afbrudt uventet.",
                 now, run_id, AnalysisStatus.RUNNING.value),
            )
    return len(stale)


# --------------------------------------------------------------------------- detections


def insert_detections(conn: sqlite3.Connection, run_id: int,
                      detections: Iterable[Detection]) -> int:
    """Indsæt detektioner i batches af 5000 (executemany) i én transaktion.

    Returns:
        Antal indsatte rækker.
    """
    sql = ("INSERT INTO detections (run_id, frame_index, timestamp_s, class_name, confidence, "
           "x1, y1, x2, y2, track_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
    rows = (
        (run_id, int(d.frame_index), float(d.timestamp_s), str(d.class_name), float(d.confidence),
         float(d.x1), float(d.y1), float(d.x2), float(d.y2),
         None if d.track_id is None else int(d.track_id))
        for d in detections
    )
    total = 0
    with transaction(conn):
        while True:
            batch = list(islice(rows, DETECTION_BATCH_SIZE))
            if not batch:
                break
            conn.executemany(sql, batch)
            total += len(batch)
    return total


def get_detections_df(conn: sqlite3.Connection, run_id: int) -> pd.DataFrame:
    """Hent kørslens detektioner som DataFrame sorteret efter frame_index.

    Kolonner: frame_index (int64), timestamp_s, confidence, x1, y1, x2, y2 (float64),
    class_name (str) og track_id (**float64, NaN for detektioner uden track**, fx
    bolden). Float med NaN er valgt frem for ``Int64`` af hensyn til numpy-kompatibilitet
    i analytics; brug ``df["track_id"].dropna().astype(int)`` for heltal.
    """
    rows = conn.execute(
        "SELECT frame_index, timestamp_s, class_name, confidence, x1, y1, x2, y2, track_id "
        "FROM detections WHERE run_id = ? ORDER BY frame_index, id",
        (run_id,),
    ).fetchall()
    df = pd.DataFrame([tuple(r) for r in rows], columns=DETECTION_COLUMNS)
    df["frame_index"] = df["frame_index"].astype("int64")
    for col in ("timestamp_s", "confidence", "x1", "y1", "x2", "y2"):
        df[col] = df[col].astype("float64")
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce").astype("float64")
    df["class_name"] = df["class_name"].astype(str)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- tracks


def upsert_tracks(conn: sqlite3.Connection, run_id: int, rows: list[dict[str, Any]]) -> None:
    """Indsæt eller opdatér tracks (nøgle: run_id + track_id).

    Hver dict skal have ``track_id`` og kan have first_s, last_s, n_detections,
    mean_conf, team, team_confidence, team_source (standard ``auto``).
    Tracks, hvis hold er rettet manuelt (team_source ``manuel``), beholder deres
    manuelle hold og kilde; statistikfelterne opdateres dog.
    """
    sql = """
        INSERT INTO tracks (run_id, track_id, first_s, last_s, n_detections, mean_conf,
                            team, team_confidence, team_source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (run_id, track_id) DO UPDATE SET
            first_s = excluded.first_s,
            last_s = excluded.last_s,
            n_detections = excluded.n_detections,
            mean_conf = excluded.mean_conf,
            team = CASE WHEN tracks.team_source = 'manuel' THEN tracks.team ELSE excluded.team END,
            team_confidence = CASE WHEN tracks.team_source = 'manuel'
                                   THEN tracks.team_confidence ELSE excluded.team_confidence END,
            team_source = CASE WHEN tracks.team_source = 'manuel'
                               THEN tracks.team_source ELSE excluded.team_source END
    """
    params = []
    for r in rows:
        if r.get("track_id") is None:
            raise ValueError("Hver track skal have et track_id.")
        params.append((
            run_id, int(_to_db(r["track_id"])), _to_db(r.get("first_s")), _to_db(r.get("last_s")),
            _to_db(r.get("n_detections")), _to_db(r.get("mean_conf")), _to_db(r.get("team")),
            _to_db(r.get("team_confidence")), _to_db(r.get("team_source")) or TEAM_SOURCE_AUTO,
        ))
    if not params:
        return
    with transaction(conn):
        conn.executemany(sql, params)


def get_tracks_df(conn: sqlite3.Connection, run_id: int) -> pd.DataFrame:
    """Hent kørslens tracks som DataFrame sorteret efter track_id.

    Kolonner: track_id, first_s, last_s, n_detections, mean_conf, team,
    team_confidence, team_source.
    """
    rows = conn.execute(
        f"SELECT {', '.join(TRACK_COLUMNS)} FROM tracks WHERE run_id = ? ORDER BY track_id",
        (run_id,),
    ).fetchall()
    df = pd.DataFrame([tuple(r) for r in rows], columns=TRACK_COLUMNS)
    if len(df):
        df["track_id"] = df["track_id"].astype("int64")
    return df


def set_track_team(conn: sqlite3.Connection, run_id: int, track_id: int, team: str,
                   match_id: int) -> None:
    """Sæt et tracks hold manuelt (team_source='manuel') og log rettelsen.

    Raises:
        NotFoundError: Hvis tracket ikke findes i kørslen.
    """
    with transaction(conn):
        row = conn.execute(
            "SELECT team FROM tracks WHERE run_id = ? AND track_id = ?", (run_id, int(track_id))
        ).fetchone()
        if row is None:
            raise NotFoundError(f"Track {track_id} findes ikke i analysekørsel {run_id}.")
        conn.execute(
            "UPDATE tracks SET team = ?, team_source = ?, team_confidence = ? "
            "WHERE run_id = ? AND track_id = ?",
            (team, TEAM_SOURCE_MANUAL, 1.0, run_id, int(track_id)),
        )
        _log_correction(conn, match_id, run_id, "track", int(track_id), "team", row["team"], team)


# --------------------------------------------------------------------------- events


def add_event(conn: sqlite3.Connection, match_id: int, event: EventSuggestion,
              run_id: int | None = None) -> int:
    """Gem en hændelse (automatisk forslag eller manuel) og returnér dens id."""
    now = utc_now_iso()
    cur = conn.execute(
        "INSERT INTO events (match_id, run_id, event_type, start_s, end_s, team, track_id, "
        "confidence, method, validation_status, description, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (match_id, run_id, event.event_type, float(event.start_s), float(event.end_s),
         _to_db(event.team), _to_db(event.track_id), _to_db(event.confidence), event.method,
         _to_db(event.validation_status), event.description, now, now),
    )
    return int(cur.lastrowid)


def get_event(conn: sqlite3.Connection, event_id: int) -> dict[str, Any] | None:
    """Hent en hændelse ud fra id (None hvis den ikke findes)."""
    return _row_to_dict(conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone())


def list_events(conn: sqlite3.Connection, match_id: int,
                include_rejected: bool = True) -> list[dict[str, Any]]:
    """List kampens hændelser sorteret efter start_s.

    Med ``include_rejected=False`` udelades hændelser med status ``afvist``.
    """
    sql = "SELECT * FROM events WHERE match_id = ?"
    params: list[Any] = [match_id]
    if not include_rejected:
        sql += " AND validation_status <> ?"
        params.append(ValidationStatus.REJECTED.value)
    sql += " ORDER BY start_s, id"
    return _rows_to_dicts(conn.execute(sql, params).fetchall())


def update_event(conn: sqlite3.Connection, event_id: int, match_id: int, **fields: Any) -> None:
    """Opdatér en hændelse (whitelistede felter) og log hver ændring i manual_corrections.

    Fx afvisning: ``update_event(conn, eid, mid, validation_status=ValidationStatus.REJECTED)``.

    Raises:
        ValueError: Ved ukendte feltnavne.
        NotFoundError: Hvis hændelsen ikke findes for kampen.
    """
    _check_fields(fields, _EVENT_UPDATABLE, "hændelse")
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM events WHERE id = ? AND match_id = ?", (event_id, match_id)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"Hændelsen med id {event_id} findes ikke for kamp {match_id}.")
        if not fields:
            return
        set_clause, params = _build_set_clause(fields)
        conn.execute(
            f"UPDATE events SET {set_clause}, updated_at = ? WHERE id = ?",
            (*params, utc_now_iso(), event_id),
        )
        for name, new in fields.items():
            old = row[name]
            if _to_text(old) != _to_text(new):
                _log_correction(conn, match_id, row["run_id"], "event", event_id, name, old, new)


def delete_event(conn: sqlite3.Connection, event_id: int) -> None:
    """Slet en hændelse (ingen fejl hvis den ikke findes)."""
    conn.execute("DELETE FROM events WHERE id = ?", (event_id,))


def delete_auto_events_for_run(conn: sqlite3.Connection, run_id: int) -> int:
    """Slet kørslens automatiske (ikke-validerede) hændelser. Returnér antal slettede.

    Bekræftede, afviste og manuelle hændelser bevares.
    """
    cur = conn.execute(
        "DELETE FROM events WHERE run_id = ? AND validation_status = ?",
        (run_id, ValidationStatus.AUTO.value),
    )
    return int(cur.rowcount)


# --------------------------------------------------------------------------- statistics


def replace_statistics(conn: sqlite3.Connection, run_id: int, stats: list[StatResult]) -> None:
    """Erstat kørslens statistik: slet eksisterende rækker og indsæt de nye atomart.

    Numeriske værdier gemmes i value_num, strenge i value_text; None giver to NULL.
    """
    params = []
    for s in stats:
        value = _to_db(s.value)
        value_num: float | None = None
        value_text: str | None = None
        if isinstance(value, bool):
            value_num = float(value)
        elif isinstance(value, (int, float)):
            value_num = float(value)
        elif value is not None:
            value_text = str(value)
        params.append((
            run_id, s.key, s.label, value_num, value_text, s.unit, s.level,
            _to_db(s.category), s.method, _to_db(s.quality), s.note, _to_db(s.team), s.period,
        ))
    with transaction(conn):
        conn.execute("DELETE FROM statistics WHERE run_id = ?", (run_id,))
        if params:
            conn.executemany(
                "INSERT INTO statistics (run_id, key, label, value_num, value_text, unit, level, "
                "category, method, quality, note, team, period) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params,
            )


def get_statistics(conn: sqlite3.Connection, run_id: int) -> list[dict[str, Any]]:
    """Hent kørslens statistik i indsætningsrækkefølge.

    Hver dict har tabellens kolonner plus ``value``: value_num (float) hvis sat,
    ellers value_text, ellers None. Bemærk: heltal returneres som float.
    """
    rows = _rows_to_dicts(conn.execute(
        "SELECT * FROM statistics WHERE run_id = ? ORDER BY id", (run_id,)
    ).fetchall())
    for r in rows:
        r["value"] = r["value_num"] if r["value_num"] is not None else r["value_text"]
    return rows


# --------------------------------------------------------------------------- heatmaps


def add_heatmap(conn: sqlite3.Connection, run_id: int, scope: str, scope_value: Any,
                file_path: str | Path) -> int:
    """Registrér et heatmap-billede (scope: 'all' | 'team' | 'track'). Returnér id."""
    cur = conn.execute(
        "INSERT INTO heatmaps (run_id, scope, scope_value, file_path) VALUES (?, ?, ?, ?)",
        (run_id, scope, _to_text(scope_value), str(file_path)),
    )
    return int(cur.lastrowid)


def list_heatmaps(conn: sqlite3.Connection, run_id: int) -> list[dict[str, Any]]:
    """List kørslens heatmaps i indsætningsrækkefølge."""
    return _rows_to_dicts(conn.execute(
        "SELECT * FROM heatmaps WHERE run_id = ? ORDER BY id", (run_id,)
    ).fetchall())


def delete_heatmaps_for_run(conn: sqlite3.Connection, run_id: int) -> int:
    """Slet kørslens heatmap-rækker (fx før genberegning). Returnér antal slettede."""
    return int(conn.execute("DELETE FROM heatmaps WHERE run_id = ?", (run_id,)).rowcount)


# --------------------------------------------------------------------------- corrections


def list_corrections(conn: sqlite3.Connection, match_id: int) -> list[dict[str, Any]]:
    """List kampens manuelle rettelser i kronologisk rækkefølge."""
    return _rows_to_dicts(conn.execute(
        "SELECT * FROM manual_corrections WHERE match_id = ? ORDER BY id", (match_id,)
    ).fetchall())
