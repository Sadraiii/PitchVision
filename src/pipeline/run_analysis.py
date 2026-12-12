"""Kommandolinje til analyse.

Bruges af UI'et som baggrundsproces::

    python -m src.pipeline.run_analysis --run-id 7

Kan også bruges direkte uden UI (opretter kamp, video og kørsel i databasen)::

    python -m src.pipeline.run_analysis --video min_kamp.mp4 --home "AB" --away "B93" --max-seconds 30
"""

from __future__ import annotations

import argparse
import logging
import shutil
import signal
import sys
from datetime import date
from pathlib import Path

from config import load_settings
from src.core.errors import AnalysisCancelled, AnalyzerError
from src.database import repositories as repo
from src.database.db import get_connection, init_db
from src.pipeline.analysis_runner import run_analysis
from src.pipeline.launcher import build_run_settings
from src.utils.logging_config import setup_logging
from src.video.video_loader import validate_video

logger = logging.getLogger(__name__)


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):  # noqa: ANN001
        raise AnalysisCancelled("Analysen blev afbrudt (signal %s)." % signum)

    signal.signal(signal.SIGTERM, _handler)
    if hasattr(signal, "SIGBREAK"):  # Windows
        signal.signal(signal.SIGBREAK, _handler)  # type: ignore[attr-defined]


def _prepare_cli_run(args: argparse.Namespace) -> int:
    """Opret kamp + video + kørsel for en lokal videofil og returnér run_id."""
    settings = load_settings()
    src = Path(args.video).expanduser().resolve()
    meta = validate_video(src, settings.allowed_extensions, settings.max_upload_mb)
    conn = get_connection(settings.database_path)
    try:
        match_id = repo.create_match(conn, args.home, args.away, args.date or date.today().isoformat(),
                                     notes="Oprettet fra kommandolinjen")
        target_dir = settings.videos_dir / str(match_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / src.name
        shutil.copy2(src, target)  # originalen kopieres; kildefilen røres ikke
        video_id = repo.add_video(conn, match_id, str(target), src.name, meta)
        overrides = {k: v for k, v in {
            "sample_fps": args.sample_fps, "imgsz": args.imgsz, "device": args.device,
            "max_seconds": args.max_seconds,
        }.items() if v is not None}
        run_id = repo.create_run(conn, match_id, video_id, build_run_settings(settings, overrides))
        out = settings.processed_dir / str(match_id) / f"run_{run_id}"
        repo.update_run(conn, run_id, output_dir=str(out))
        print(f"Kamp {match_id} oprettet, kørsel {run_id} starter …")
        return run_id
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PitchVision – kør analyse af en kampvideo.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id", type=int, help="Kør en eksisterende analysekørsel.")
    group.add_argument("--video", type=str, help="Analysér en lokal MP4-fil (opretter en ny kamp).")
    parser.add_argument("--home", default="Hjemmehold")
    parser.add_argument("--away", default="Udehold")
    parser.add_argument("--date", default=None, help="Kampdato (ÅÅÅÅ-MM-DD).")
    parser.add_argument("--sample-fps", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu, cuda eller mps")
    parser.add_argument("--max-seconds", type=float, default=None, help="Analysér kun de første N sekunder.")
    args = parser.parse_args(argv)

    settings = load_settings()
    settings.ensure_dirs()
    setup_logging(settings.log_dir, log_file="analysis.log")
    init_db(settings.database_path)
    _install_signal_handlers()

    try:
        run_id = args.run_id if args.run_id is not None else _prepare_cli_run(args)
    except AnalyzerError as exc:
        print(f"Fejl: {exc}", file=sys.stderr)
        return 2
    run_analysis(run_id, settings)

    conn = get_connection(settings.database_path)
    try:
        run = repo.get_run(conn, run_id) or {}
    finally:
        conn.close()
    if run.get("status") == "faerdig":
        print(f"Færdig. Output: {run.get('output_dir')}")
        print(f"Annoteret video: {run.get('annotated_video_path')}")
        print(f"Rapport: {run.get('report_path')}")
        return 0
    print(f"Analysen fejlede: {run.get('error')}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
