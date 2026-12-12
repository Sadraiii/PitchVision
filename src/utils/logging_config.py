"""Central opsætning af logging for PitchVision.

``setup_logging`` konfigurerer root-loggeren med en roterende logfil og en
konsol-handler. Funktionen er idempotent: gentagne kald tilføjer ikke
dublerede handlers (vigtigt under Streamlit-reruns).
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Markør-attribut så vi kan genkende vores egne handlers ved gentagne kald.
_HANDLER_TAG = "_pitchvision_handler"


def setup_logging(
    log_dir: Path,
    level: int = logging.INFO,
    log_file: str = "app.log",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Konfigurér root-loggeren med roterende fil + konsol.

    Args:
        log_dir: Mappe til logfiler (oprettes hvis den mangler).
        level: Logniveau for root-loggeren og handlers.
        log_file: Filnavn for logfilen i ``log_dir``.
        max_bytes: Maks. størrelse pr. logfil før rotation.
        backup_count: Antal gamle logfiler der bevares.

    Returns:
        Root-loggeren.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = (log_dir / log_file).resolve()

    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    has_console = False
    has_file = False
    for handler in root.handlers:
        tag = getattr(handler, _HANDLER_TAG, None)
        if tag == "console":
            has_console = True
            handler.setLevel(level)
        elif tag == str(log_path):
            has_file = True
            handler.setLevel(level)

    if not has_console:
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(formatter)
        console.setLevel(level)
        setattr(console, _HANDLER_TAG, "console")
        root.addHandler(console)

    if not has_file:
        file_handler = RotatingFileHandler(
            log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        setattr(file_handler, _HANDLER_TAG, str(log_path))
        root.addHandler(file_handler)

    # Dæmp støjende tredjepartsbiblioteker.
    for noisy in ("matplotlib", "PIL", "urllib3", "ultralytics"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))

    return root
