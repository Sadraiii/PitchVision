"""Validering af brugerinput (filnavne, filstørrelse og kampdata).

Alle fejlbeskeder er på dansk, så de kan vises direkte i UI'et.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from datetime import date, datetime
from pathlib import PurePosixPath, PureWindowsPath

from src.core.errors import VideoValidationError

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS: tuple[str, ...] = (".mp4",)

MAX_TEAM_NAME_LENGTH = 100
MAX_FILENAME_LENGTH = 150

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_DANISH_MAP = str.maketrans({"æ": "ae", "Æ": "Ae", "ø": "oe", "Ø": "Oe", "å": "aa", "Å": "Aa"})


def sanitize_filename(name: str) -> str:
    """Lav et sikkert filnavn uden mapper, stier eller specialtegn.

    Fjerner mappedele (også ``../`` og Windows-stier), translittererer
    danske bogstaver, erstatter usikre tegn med ``_`` og forkorter navnet.
    Returnerer ``"video"`` hvis intet brugbart er tilbage.

    Args:
        name: Brugerens oprindelige filnavn.

    Returns:
        Et filnavn, der er sikkert at bruge i filsystemet.
    """
    raw = (name or "").replace("\x00", "")
    # Tag kun sidste komponent – både POSIX- og Windows-separatorer.
    base = PureWindowsPath(PurePosixPath(raw.replace("\\", "/")).name).name
    base = base.translate(_DANISH_MAP)
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    base = _UNSAFE_CHARS.sub("_", base)
    base = re.sub(r"_+", "_", base)
    base = base.strip("._- ")

    if "." in base:
        stem, ext = base.rsplit(".", 1)
        stem = stem.strip("._-")
        ext = ext.lower()
    else:
        stem, ext = base, ""

    if not stem:
        stem = "video"
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"{stem}_fil"

    max_stem = MAX_FILENAME_LENGTH - (len(ext) + 1 if ext else 0)
    stem = stem[:max(1, max_stem)]
    return f"{stem}.{ext}" if ext else stem


def validate_upload_filename(name: str, allowed: tuple[str, ...] = ALLOWED_EXTENSIONS) -> str:
    """Validér et uploadet filnavn og returnér en sikker version.

    Args:
        name: Det oprindelige filnavn.
        allowed: Tilladte filendelser (med punktum, små bogstaver).

    Returns:
        Sikkert filnavn (se :func:`sanitize_filename`).

    Raises:
        VideoValidationError: Hvis navnet er tomt eller endelsen ikke er tilladt.
    """
    if name is None or not str(name).strip():
        raise VideoValidationError("Filnavnet er tomt. Vælg en videofil.")
    allowed_norm = tuple(a.lower() if a.startswith(".") else f".{a.lower()}" for a in allowed)
    safe = sanitize_filename(str(name))
    ext = ("." + safe.rsplit(".", 1)[1].lower()) if "." in safe else ""
    if ext not in allowed_norm:
        tilladte = ", ".join(allowed_norm)
        shown = ext or "(ingen endelse)"
        raise VideoValidationError(
            f"Filtypen {shown} understøttes ikke. Tilladte filtyper: {tilladte}."
        )
    return safe


def validate_file_size(size_bytes: int, max_mb: int) -> None:
    """Kontrollér at en fil ikke er tom og ikke overskrider størrelsesgrænsen.

    Raises:
        VideoValidationError: Hvis filen er tom eller for stor.
    """
    if size_bytes is None or size_bytes <= 0:
        raise VideoValidationError("Filen er tom (0 bytes).")
    limit = int(max_mb) * 1024 * 1024
    if size_bytes > limit:
        size_mb = size_bytes / (1024 * 1024)
        raise VideoValidationError(
            f"Filen er for stor ({size_mb:.1f} MB). Den maksimale størrelse er {max_mb} MB."
        )


def _parse_date(value: date | str) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def validate_match_input(
    home_team: str, away_team: str, match_date: date | str | None
) -> list[str]:
    """Validér kampdata fra formularen.

    Returns:
        Liste af danske fejlbeskeder. Tom liste betyder, at input er gyldigt.
    """
    errors: list[str] = []
    home = (home_team or "").strip()
    away = (away_team or "").strip()

    if not home:
        errors.append("Hjemmeholdets navn skal udfyldes.")
    elif len(home) > MAX_TEAM_NAME_LENGTH:
        errors.append(f"Hjemmeholdets navn må højst være {MAX_TEAM_NAME_LENGTH} tegn.")
    if not away:
        errors.append("Udeholdets navn skal udfyldes.")
    elif len(away) > MAX_TEAM_NAME_LENGTH:
        errors.append(f"Udeholdets navn må højst være {MAX_TEAM_NAME_LENGTH} tegn.")
    if home and away and home.casefold() == away.casefold():
        errors.append("Hjemmehold og udehold kan ikke have samme navn.")

    if match_date is not None and not (isinstance(match_date, str) and not match_date.strip()):
        parsed = _parse_date(match_date)
        if parsed is None:
            errors.append("Kampdatoen er ugyldig. Brug formatet ÅÅÅÅ-MM-DD.")
        elif parsed.year < 1900 or parsed > date(date.today().year + 1, 12, 31):
            errors.append("Kampdatoen ligger uden for et gyldigt interval.")
    return errors
