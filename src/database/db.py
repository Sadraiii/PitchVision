"""Databaseforbindelse og skema for Football Match Analyzer (SQLite).

Designvalg:

* Forbindelser åbnes i *autocommit*-tilstand (``isolation_level=None``). Hver
  enkelt sætning committes straks, medmindre den kører inden for en eksplicit
  transaktion. Det betyder, at repository-funktioner kan kaldes direkte på en
  forbindelse fra :func:`get_connection` uden at kalderen skal huske ``commit()``
  – vigtigt, fordi analyse-subprocessen og Streamlit skriver samtidigt, og en
  glemt åben transaktion ellers ville holde skrivelåsen.
* :func:`connect` er en context manager, der åbner en eksplicit transaktion
  (``BEGIN``), committer ved succes, ruller tilbage ved fejl og lukker
  forbindelsen. Brug den, når flere kald skal være atomare.
* Repository-funktioner, der udfører flere sætninger, bruger
  :func:`transaction`, som deltager i en eventuel ydre transaktion eller selv
  åbner/committer en.
* WAL-journal og ``busy_timeout`` på 10 s gør samtidige skrivninger fra flere
  processer robuste.
* Tidsstempler gemmes som ISO-8601 UTC-tekst (se :func:`utc_now_iso`).
* Skemaet bruger kun standard-SQL (``INTEGER PRIMARY KEY``, ``REFERENCES``,
  ``ON DELETE CASCADE``, ``UNIQUE``, ``CHECK``), så PostgreSQL kan indføres
  senere (``INTEGER PRIMARY KEY`` → ``SERIAL``/``IDENTITY``).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION: int = 1

BUSY_TIMEOUT_MS: int = 10_000

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version     INTEGER PRIMARY KEY,
        applied_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS matches (
        id            INTEGER PRIMARY KEY,
        home_team     TEXT NOT NULL,
        away_team     TEXT NOT NULL,
        match_date    TEXT,
        competition   TEXT,
        duration_min  REAL,
        notes         TEXT,
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS videos (
        id                 INTEGER PRIMARY KEY,
        match_id           INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        file_path          TEXT NOT NULL,
        original_filename  TEXT,
        width              INTEGER,
        height             INTEGER,
        fps                REAL,
        frame_count        INTEGER,
        duration_s         REAL,
        codec              TEXT,
        file_size_bytes    INTEGER,
        uploaded_at        TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_videos_match ON videos (match_id)",
    """
    CREATE TABLE IF NOT EXISTS analysis_runs (
        id                    INTEGER PRIMARY KEY,
        match_id              INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        video_id              INTEGER REFERENCES videos(id) ON DELETE CASCADE,
        status                TEXT NOT NULL,
        progress              REAL NOT NULL DEFAULT 0,
        message               TEXT,
        error                 TEXT,
        settings_json         TEXT,
        output_dir            TEXT,
        annotated_video_path  TEXT,
        report_path           TEXT,
        pid                   INTEGER,
        started_at            TEXT,
        finished_at           TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_runs_match ON analysis_runs (match_id)",
    """
    CREATE TABLE IF NOT EXISTS detections (
        id           INTEGER PRIMARY KEY,
        run_id       INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
        frame_index  INTEGER NOT NULL,
        timestamp_s  REAL NOT NULL,
        class_name   TEXT NOT NULL,
        confidence   REAL NOT NULL,
        x1           REAL NOT NULL,
        y1           REAL NOT NULL,
        x2           REAL NOT NULL,
        y2           REAL NOT NULL,
        track_id     INTEGER
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_detections_run_frame ON detections (run_id, frame_index)",
    "CREATE INDEX IF NOT EXISTS idx_detections_run_track ON detections (run_id, track_id)",
    """
    CREATE TABLE IF NOT EXISTS tracks (
        id               INTEGER PRIMARY KEY,
        run_id           INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
        track_id         INTEGER NOT NULL,
        first_s          REAL,
        last_s           REAL,
        n_detections     INTEGER,
        mean_conf        REAL,
        team             TEXT,
        team_confidence  REAL,
        team_source      TEXT NOT NULL DEFAULT 'auto'
                         CHECK (team_source IN ('auto', 'manuel')),
        UNIQUE (run_id, track_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        id                 INTEGER PRIMARY KEY,
        match_id           INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        run_id             INTEGER REFERENCES analysis_runs(id) ON DELETE CASCADE,
        event_type         TEXT NOT NULL,
        start_s            REAL NOT NULL,
        end_s              REAL NOT NULL,
        team               TEXT,
        track_id           INTEGER,
        confidence         REAL,
        method             TEXT,
        validation_status  TEXT NOT NULL,
        description        TEXT,
        created_at         TEXT NOT NULL,
        updated_at         TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_events_match ON events (match_id, start_s)",
    """
    CREATE TABLE IF NOT EXISTS statistics (
        id          INTEGER PRIMARY KEY,
        run_id      INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
        key         TEXT NOT NULL,
        label       TEXT,
        value_num   REAL,
        value_text  TEXT,
        unit        TEXT,
        level       INTEGER,
        category    TEXT,
        method      TEXT,
        quality     TEXT,
        note        TEXT,
        team        TEXT,
        period      TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_statistics_run ON statistics (run_id)",
    """
    CREATE TABLE IF NOT EXISTS manual_corrections (
        id           INTEGER PRIMARY KEY,
        match_id     INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        run_id       INTEGER REFERENCES analysis_runs(id) ON DELETE CASCADE,
        entity_type  TEXT NOT NULL CHECK (entity_type IN ('track', 'event', 'match')),
        entity_id    INTEGER,
        field        TEXT NOT NULL,
        old_value    TEXT,
        new_value    TEXT,
        created_at   TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_corrections_match ON manual_corrections (match_id)",
    """
    CREATE TABLE IF NOT EXISTS heatmaps (
        id           INTEGER PRIMARY KEY,
        run_id       INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
        scope        TEXT NOT NULL CHECK (scope IN ('all', 'team', 'track')),
        scope_value  TEXT,
        file_path    TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heatmaps_run ON heatmaps (run_id)",
)


def utc_now_iso() -> str:
    """Returnér det aktuelle tidspunkt som ISO-8601 UTC-tekst (fx ``2026-01-31T12:00:00.123456+00:00``)."""
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | str) -> sqlite3.Connection:
    """Åbn en SQLite-forbindelse konfigureret til samtidig brug.

    Forbindelsen er i autocommit-tilstand (``isolation_level=None``), har
    ``row_factory=sqlite3.Row``, ``foreign_keys=ON``, ``journal_mode=WAL`` og
    ``busy_timeout`` på 10 sekunder. ``check_same_thread=False`` tillader brug
    fra Streamlits tråde (kalderen må ikke dele forbindelsen samtidigt mellem tråde).

    Args:
        db_path: Sti til databasefilen. Overmappen oprettes om nødvendigt.

    Returns:
        En åben forbindelse. Kalderen skal lukke den (eller bruge :func:`connect`).
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path),
        timeout=BUSY_TIMEOUT_MS / 1000.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Kør en blok atomart.

    Er forbindelsen allerede i en transaktion (fx åbnet af :func:`connect`),
    deltager blokken blot i den, og den ydre transaktion afgør commit/rollback.
    Ellers åbnes en ny transaktion, som committes ved succes og rulles tilbage ved fejl.
    """
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN")
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()


@contextmanager
def connect(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Context manager: åbn forbindelse, kør blokken i én transaktion, commit/rollback, luk.

    Eksempel::

        with connect(settings.database_path) as conn:
            match_id = repositories.create_match(conn, "AGF", "FCM", "2026-05-01")

    Bemærk: Hold blokken kort i langvarige processer – en åben skrivetransaktion
    blokerer andre skrivere (op til ``busy_timeout``).
    """
    conn = get_connection(db_path)
    try:
        with transaction(conn):
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str) -> None:
    """Opret alle tabeller og indeks, hvis de ikke findes (idempotent).

    Registrerer også :data:`SCHEMA_VERSION` i tabellen ``schema_version``.
    """
    conn = get_connection(db_path)
    try:
        with transaction(conn):
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            row = conn.execute(
                "SELECT version FROM schema_version WHERE version = ?", (SCHEMA_VERSION,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, utc_now_iso()),
                )
    finally:
        conn.close()


def get_schema_version(conn: sqlite3.Connection) -> int | None:
    """Returnér den højeste registrerede skemaversion (None hvis tabellen er tom)."""
    row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
    return None if row is None or row["v"] is None else int(row["v"])
