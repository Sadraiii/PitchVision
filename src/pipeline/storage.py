"""Filhåndtering: gem uploadede videoer og slet kampfiler sikkert.

Originalvideoer gemmes i ``<data_dir>/videos/<match_id>/`` og overskrives aldrig.
Sletning tillades kun for stier inden for den konfigurerede ``data_dir``.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import BinaryIO

from config import Settings
from src.core.errors import VideoValidationError
from src.utils.validators import validate_file_size, validate_upload_filename

logger = logging.getLogger(__name__)

CHUNK_SIZE = 8 * 1024 * 1024


def _unique_path(directory: Path, filename: str) -> Path:
    """Returnér en sti i ``directory`` der ikke findes i forvejen (tilføjer _1, _2 …)."""
    candidate = directory / filename
    stem, suffix = candidate.stem, candidate.suffix
    n = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{n}{suffix}"
        n += 1
    return candidate


def save_uploaded_video(match_id: int, filename: str, fileobj: BinaryIO, settings: Settings) -> Path:
    """Stream en uploadet fil til ``videos/<match_id>/`` og returnér stien.

    Filnavnet saneres, størrelsen kontrolleres løbende, og en eksisterende fil
    overskrives aldrig. Ved fejl slettes den delvist skrevne fil.

    Raises:
        VideoValidationError: Ugyldigt filnavn/filtype eller for stor fil.
    """
    safe_name = validate_upload_filename(filename, settings.allowed_extensions)
    target_dir = settings.videos_dir / str(int(match_id))
    target_dir.mkdir(parents=True, exist_ok=True)
    target = _unique_path(target_dir, safe_name)
    written = 0
    try:
        if hasattr(fileobj, "seek"):
            try:
                fileobj.seek(0)
            except (OSError, ValueError):
                pass
        with open(target, "wb") as out:
            while True:
                chunk = fileobj.read(CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                validate_file_size(written, settings.max_upload_mb)
                out.write(chunk)
        if written == 0:
            raise VideoValidationError("Den uploadede fil er tom.")
    except OSError as exc:
        target.unlink(missing_ok=True)
        raise VideoValidationError(f"Videoen kunne ikke gemmes på disken: {exc}") from exc
    except Exception:
        target.unlink(missing_ok=True)
        raise
    logger.info("Video gemt: %s (%.1f MB)", target, written / 1e6)
    return target


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def delete_match_files(paths: list[str], settings: Settings) -> list[str]:
    """Slet filer/mapper, men kun dem der ligger inden for ``settings.data_dir``.

    Returns:
        Liste over stier der faktisk blev slettet.
    """
    deleted: list[str] = []
    root = settings.data_dir
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        if not _is_within(p, root):
            logger.warning("Sletning afvist – stien ligger uden for datamappen: %s", p)
            continue
        if p.resolve() == root.resolve():
            logger.warning("Sletning af selve datamappen afvist: %s", p)
            continue
        try:
            if p.is_dir():
                shutil.rmtree(p)
                deleted.append(str(p))
            elif p.exists():
                p.unlink()
                deleted.append(str(p))
        except OSError as exc:
            logger.error("Kunne ikke slette %s: %s", p, exc)
    return deleted
