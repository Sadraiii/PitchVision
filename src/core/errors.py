"""Domænespecifikke undtagelser med brugervenlige (danske) beskeder."""

from __future__ import annotations


class AnalyzerError(Exception):
    """Basisklasse. ``str(err)`` skal kunne vises direkte til brugeren."""


class VideoValidationError(AnalyzerError):
    """Videofilen er ugyldig, ulæselig eller i et ikke-understøttet format."""


class ModelLoadError(AnalyzerError):
    """YOLO-modellen kunne ikke indlæses (mangler, download fejlede, inkompatibel)."""


class AnalysisCancelled(AnalyzerError):
    """Analysen blev afbrudt (fx af brugeren)."""


class NotFoundError(AnalyzerError):
    """Et objekt (kamp, video, hændelse) findes ikke i databasen."""
