"""Start og stop analyser i en separat baggrundsproces.

Analysen kører som ``python -m src.pipeline.run_analysis --run-id N`` i en
selvstændig proces. Derfor blokerer den aldrig Streamlit, og den overlever
genindlæsning af siden. Status og progress skrives til tabellen ``analysis_runs``.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from typing import Any

from config import PROJECT_ROOT, Settings
from src.core.errors import AnalyzerError, NotFoundError
from src.core.types import AnalysisStatus
from src.database import repositories as repo
from src.database.db import get_connection

logger = logging.getLogger(__name__)

# Popen-objekter for processer startet fra denne Python-proces (så zombier kan høstes).
_PROCESSES: dict[int, subprocess.Popen] = {}


def build_run_settings(settings: Settings, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Saml de analyseindstillinger, der gemmes på kørslen (reproducerbarhed)."""
    run_settings: dict[str, Any] = {
        "model_name": settings.model_name,
        "device": settings.device,
        "sample_fps": settings.sample_fps,
        "detection_conf": settings.detection_conf,
        "ball_conf": settings.ball_conf,
        "iou": settings.iou,
        "imgsz": settings.imgsz,
        "tracker": settings.tracker,
        "min_track_seconds": settings.min_track_seconds,
        "max_seconds": None,
    }
    for key, value in (overrides or {}).items():
        if key in run_settings:
            run_settings[key] = value
        else:
            logger.warning("Ukendt analyseindstilling ignoreret: %s", key)
    return run_settings


def _subprocess_env(settings: Settings) -> dict[str, str]:
    env = dict(os.environ)
    env["FMA_DATA_DIR"] = str(settings.data_dir)
    env["FMA_MODELS_DIR"] = str(settings.models_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def start_analysis_process(match_id: int, settings: Settings, overrides: dict[str, Any] | None = None) -> int:
    """Opret en analysekørsel og start den i baggrunden.

    Returns:
        ID på den nye kørsel.

    Raises:
        NotFoundError: Hvis kampen ikke har en video.
        AnalyzerError: Hvis en analyse allerede kører for kampen eller processen ikke kan startes.
    """
    conn = get_connection(settings.database_path)
    try:
        video = repo.get_video_for_match(conn, match_id)
        if video is None:
            raise NotFoundError("Kampen har ingen video. Upload en video først.")
        latest = repo.get_latest_run(conn, match_id)
        if latest and latest.get("status") == AnalysisStatus.RUNNING.value and latest.get("pid") \
                and is_process_alive(int(latest["pid"])):
            raise AnalyzerError("Der kører allerede en analyse for denne kamp.")
        run_settings = build_run_settings(settings, overrides)
        run_id = repo.create_run(conn, match_id, int(video["id"]), run_settings)
        output_dir = settings.processed_dir / str(match_id) / f"run_{run_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        repo.update_run(conn, run_id, output_dir=str(output_dir), message="Starter analyse …")

        log_path = output_dir / "process_output.log"
        cmd = [sys.executable, "-m", "src.pipeline.run_analysis", "--run-id", str(run_id)]
        kwargs: dict[str, Any] = {
            "cwd": str(PROJECT_ROOT),
            "env": _subprocess_env(settings),
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["start_new_session"] = True
        try:
            with open(log_path, "ab") as log_file:
                proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, **kwargs)
        except OSError as exc:
            repo.update_run(conn, run_id, status=AnalysisStatus.FAILED.value,
                            error=f"Analyseprocessen kunne ikke startes: {exc}")
            raise AnalyzerError(f"Analyseprocessen kunne ikke startes: {exc}") from exc
        _PROCESSES[proc.pid] = proc
        repo.update_run(conn, run_id, pid=proc.pid)
        logger.info("Analyse startet: run_id=%s pid=%s", run_id, proc.pid)
        return run_id
    finally:
        conn.close()


def _windows_pid_alive(pid: int) -> bool:  # pragma: no cover - kun Windows
    import ctypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def is_process_alive(pid: int) -> bool:
    """True hvis processen med ``pid`` stadig kører (zombier tæller som døde)."""
    if pid is None or int(pid) <= 0:
        return False
    pid = int(pid)
    proc = _PROCESSES.get(pid)
    if proc is not None:
        return proc.poll() is None
    if os.name == "nt":  # pragma: no cover
        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    status_file = f"/proc/{pid}/status"
    if os.path.exists(status_file):
        try:
            with open(status_file, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("State:"):
                        return "Z" not in line.split(":", 1)[1].split()[0]
        except OSError:
            pass
    return True


def cancel_run(run_id: int, settings: Settings) -> bool:
    """Afbryd en kørende analyse. Returnerer True hvis kørslen blev markeret som afbrudt."""
    conn = get_connection(settings.database_path)
    try:
        run = repo.get_run(conn, run_id)
        if run is None or run.get("status") not in (AnalysisStatus.RUNNING.value, AnalysisStatus.PENDING.value):
            return False
        pid = run.get("pid")
        if pid and is_process_alive(int(pid)):
            try:
                proc = _PROCESSES.get(int(pid))
                if proc is not None:
                    proc.terminate()
                else:
                    os.kill(int(pid), signal.SIGTERM)
            except OSError as exc:
                logger.warning("Kunne ikke stoppe proces %s: %s", pid, exc)
        repo.update_run(conn, run_id, status=AnalysisStatus.FAILED.value,
                        error="Analysen blev afbrudt af brugeren.", message="Afbrudt")
        return True
    finally:
        conn.close()
