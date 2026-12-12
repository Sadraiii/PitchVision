"""Fælles datatyper, der deles mellem modulerne.

Disse dataclasses er kontrakten mellem video-, detektions-, tracking-,
analyse-, database- og UI-lagene. Ændr dem kun i samråd med alle moduler.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class AnalysisStatus(str, Enum):
    """Behandlingsstatus for en video/analyse."""

    PENDING = "afventer"
    RUNNING = "i_gang"
    DONE = "faerdig"
    FAILED = "fejlet"


class ValidationStatus(str, Enum):
    """Valideringsstatus for hændelser og statistikker."""

    AUTO = "automatisk"          # automatisk detekteret/foreslået, ikke kontrolleret
    CONFIRMED = "bekraeftet"     # bekræftet af bruger
    REJECTED = "afvist"          # afvist af bruger
    MANUAL = "manuel"            # oprettet manuelt af bruger
    UNKNOWN = "ukendt"           # kan ikke afgøres


class DataCategory(str, Enum):
    """Skelner mellem observeret data, beregnet statistik og fortolkning."""

    OBSERVED = "observeret"
    COMPUTED = "beregnet"
    INTERPRETATION = "fortolkning"


class DataQuality(str, Enum):
    """Datakvalitet for en måling."""

    GOOD = "god"
    UNCERTAIN = "usikker"
    INSUFFICIENT = "utilstraekkelig"


# Klassenavne brugt i Detection.class_name
CLASS_PLAYER = "player"     # person på banen (spiller, målmand eller dommer – COCO skelner ikke)
CLASS_REFEREE = "referee"   # kun hvis en specialmodel kan skelne dommere
CLASS_BALL = "ball"

# Holdlabels brugt i tracks.team
TEAM_HOME = "home"
TEAM_AWAY = "away"
TEAM_OTHER = "other"        # dommer/målmand/outlier
TEAM_UNKNOWN = "unknown"


@dataclass(frozen=True)
class VideoMetadata:
    """Tekniske metadata om en videofil (læst med OpenCV)."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    codec: str
    file_size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameSample:
    """Et udtrukket frame fra videoen."""

    frame_index: int          # index i originalvideoen (0-baseret)
    timestamp_s: float        # frame_index / video_fps
    image: np.ndarray         # BGR, shape (H, W, 3), uint8


@dataclass
class Detection:
    """En enkelt detektion i ét frame (evt. med track-ID)."""

    frame_index: int
    timestamp_s: float
    class_name: str           # CLASS_PLAYER | CLASS_REFEREE | CLASS_BALL
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bundmidtpunkt af boksen – bedste billedestimat af spillerens position på banen."""
        return ((self.x1 + self.x2) / 2.0, self.y2)


@dataclass
class TeamAssignment:
    """Resultat af farvebaseret holdklassifikation (kun et FORSLAG)."""

    track_team: dict[int, str]                 # track_id -> TEAM_HOME/TEAM_AWAY/TEAM_OTHER/TEAM_UNKNOWN
    track_confidence: dict[int, float]         # track_id -> 0..1
    team_colors_bgr: dict[str, tuple[int, int, int]]  # TEAM_HOME/TEAM_AWAY -> farve
    method: str = "kmeans_jersey_color_v1"
    notes: list[str] = field(default_factory=list)


@dataclass
class StatResult:
    """En statistisk måling med metode og datakvalitet.

    ``value`` er ``None`` når målingen ikke kan bestemmes pålideligt – den skal
    så vises som "ukendt", aldrig som et gættet tal.
    """

    key: str                      # maskinnavn, fx "players_per_team_avg"
    label: str                    # dansk visningsnavn
    value: Optional[float | int | str]
    unit: str                     # fx "spillere", "s", "%" eller ""
    level: int                    # 1, 2 eller 3 (jf. projektbrief)
    category: DataCategory
    method: str                   # kort beskrivelse af beregningsmetode
    quality: DataQuality
    note: str = ""                # forklaring/begrænsning
    team: Optional[str] = None    # TEAM_* eller None for hele kampen
    period: str = "hele_videoen"


@dataclass
class EventSuggestion:
    """En foreslået/registreret hændelse på tidslinjen."""

    event_type: str               # fx "datakvalitet_ingen_spillere", "bold_ikke_synlig", "skud" (manuel)
    start_s: float
    end_s: float
    confidence: Optional[float]
    method: str
    validation_status: ValidationStatus = ValidationStatus.AUTO
    team: Optional[str] = None
    track_id: Optional[int] = None
    description: str = ""
