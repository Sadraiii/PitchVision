"""Markdown-rapport (dansk) for en analyseret kamp.

Rapporten skelner eksplicit mellem *observeret data*, *beregnet statistik* og
*forsigtige fortolkninger*, viser datakvalitet og hændelser (bekræftede vs.
afventende) og har altid en sektion med begrænsninger. Heatmap-billeder
refereres med relativt filnavn, så rapporten kan ligge i samme mappe som PNG'erne.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src.analytics.event_detection import AUTO_EVENT_TYPES, EVENT_TYPES
from src.analytics.statistics import derive_interpretations, format_value, team_display_name
from src.core.types import (
    TEAM_AWAY,
    TEAM_HOME,
    DataCategory,
    DataQuality,
    StatResult,
    ValidationStatus,
    VideoMetadata,
)

QUALITY_KEYS = (
    "analysed_frames",
    "frames_with_players_pct",
    "ball_detected_pct",
    "track_fragmentation_ratio",
    "tracks_total",
)

QUALITY_LABELS = {
    DataQuality.GOOD.value: "god",
    DataQuality.UNCERTAIN.value: "usikker",
    DataQuality.INSUFFICIENT.value: "utilstrækkelig",
}

CONFIRMED_STATUSES = {ValidationStatus.CONFIRMED.value, ValidationStatus.MANUAL.value}
REJECTED_STATUSES = {ValidationStatus.REJECTED.value}

LIMITATIONS = [
    "Alle positioner er **billedkoordinater** (andel af billedets bredde/højde). Der er ingen "
    "kalibrering til banen, og kameraet kan panorere og zoome – heatmaps og tredjedele viser, hvor i "
    "*billedet* spillerne blev registreret, ikke hvor på banen de var.",
    "Detektoren (YOLO, COCO-klassen *person*) skelner ikke mellem spillere, målmænd, dommere, trænere og "
    "tilskuere. Tal for \"spillere\" er derfor antal detekterede personer.",
    "Holdtildeling er et automatisk, farvebaseret **forslag** og kan være forkert (fx ved ens farver, "
    "skygger eller dårligt lys). Den kan rettes manuelt.",
    "Track-ID'er kan skifte, når spillere krydser hinanden eller forsvinder ud af billedet; én spiller kan "
    "derfor have flere tracks. \"Synlig tid\" er tid i billedet – **ikke spilletid**.",
    "Bolden er lille og detekteres ofte ikke. Perioder uden bold betyder ikke, at bolden var ude af spil.",
    "Kun frames med den valgte samplingsfrekvens analyseres; korte hændelser kan falde imellem.",
    "Automatiske hændelser er observationer om datagrundlaget (fx \"ingen spillere detekteret\"), ikke "
    "fodboldhændelser. Fodboldhændelser er kun pålidelige, når de er bekræftet manuelt.",
    "Fortolkninger er regelbaserede beskrivelser af registrerede data og er ikke taktiske konklusioner.",
]


# --------------------------------------------------------------------------- helpers


def _enum_value(v: Any) -> str:
    return str(v.value) if hasattr(v, "value") else ("" if v is None else str(v))


def _md(text: Any) -> str:
    """Escape tekst til en Markdown-tabelcelle."""
    s = "" if text is None else str(text)
    return s.replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _fmt_time(seconds: Any) -> str:
    """Sekunder → mm:ss (eller t:mm:ss); ukendt ved None."""
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return "ukendt"
    if not math.isfinite(s) or s < 0:
        return "ukendt"
    total = int(round(s))
    h, rem = divmod(total, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _coerce_stat(s: StatResult | dict) -> StatResult | None:
    """Accepter StatResult eller en række fra statistics-tabellen (dict)."""
    if isinstance(s, StatResult):
        return s
    if not isinstance(s, dict) and hasattr(s, "keys"):
        s = dict(s)
    if not isinstance(s, dict):
        return None
    value = s.get("value")
    if value is None:
        value = s.get("value_num")
        if value is None:
            value = s.get("value_text")
    try:
        category = DataCategory(s.get("category") or DataCategory.COMPUTED.value)
    except ValueError:
        category = DataCategory.COMPUTED
    try:
        quality = DataQuality(s.get("quality") or DataQuality.INSUFFICIENT.value)
    except ValueError:
        quality = DataQuality.INSUFFICIENT
    return StatResult(
        key=str(s.get("key", "")), label=str(s.get("label") or s.get("key", "")), value=value,
        unit=str(s.get("unit") or ""), level=int(s.get("level") or 1), category=category,
        method=str(s.get("method") or ""), quality=quality, note=str(s.get("note") or ""),
        team=s.get("team"), period=str(s.get("period") or "hele_videoen"),
    )


def _stat_table(stats: Iterable[StatResult], team_names: dict[str, str]) -> list[str]:
    lines = [
        "| Måling | Værdi | Hold | Kvalitet | Metode | Note |",
        "|---|---|---|---|---|---|",
    ]
    for s in stats:
        val = format_value(s.value)
        if s.value is not None and s.unit:
            val = f"{val} {s.unit}"
        lines.append(
            f"| {_md(s.label)} | {_md(val)} | {_md(team_display_name(s.team, team_names))} | "
            f"{_md(QUALITY_LABELS.get(_enum_value(s.quality), _enum_value(s.quality)))} | "
            f"{_md(s.method)} | {_md(s.note)} |"
        )
    return lines


def _event_label(event_type: Any) -> str:
    key = "" if event_type is None else str(event_type)
    return EVENT_TYPES.get(key, key or "ukendt")


def _event_table(events: list[dict], team_names: dict[str, str]) -> list[str]:
    lines = [
        "| Start | Slut | Type | Hold | Status | Metode | Beskrivelse |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in sorted(events, key=lambda ev: (float(ev.get("start_s") or 0.0), str(ev.get("event_type")))):
        team = e.get("team")
        lines.append(
            f"| {_fmt_time(e.get('start_s'))} | {_fmt_time(e.get('end_s'))} | {_md(_event_label(e.get('event_type')))} | "
            f"{_md(team_display_name(team, team_names) if team else '–')} | "
            f"{_md(_enum_value(e.get('validation_status')) or 'ukendt')} | {_md(e.get('method') or '')} | "
            f"{_md(e.get('description') or '')} |"
        )
    return lines


def _heatmap_title(key: str, team_names: dict[str, str]) -> str:
    if key == "all":
        return "Alle detekterede spillere"
    if key in (TEAM_HOME, TEAM_AWAY):
        return f"{team_display_name(key, team_names)} (holdforslag)"
    if key.startswith("track_"):
        return f"Track #{key.removeprefix('track_')}"
    return key


# --------------------------------------------------------------------------- main


def generate_report(
    match: dict,
    video_meta: VideoMetadata | None,
    stats: list[StatResult],
    events: list[dict],
    heatmap_paths: dict[str, Path],
    team_names: dict[str, str],
) -> str:
    """Generér en dansk Markdown-rapport.

    Args:
        match: Kamp-række (``home_team, away_team, match_date, competition, notes`` …).
        video_meta: Videoens metadata (eller None hvis ukendt).
        stats: StatResults (dict-rækker fra statistics-tabellen accepteres også).
            Indeholder listen ingen fortolkninger, udledes de med
            :func:`src.analytics.statistics.derive_interpretations`.
        events: Rækker fra events-tabellen (dicts).
        heatmap_paths: Nøgle (fx ``"all"``, ``"home"``, ``"away"``, ``"track_7"``) → PNG-sti.
            Refereres med filnavn alene (relativt til rapportens mappe).
        team_names: ``TEAM_HOME``/``TEAM_AWAY`` → holdnavn.

    Returns:
        Rapporten som Markdown-tekst.
    """
    match = dict(match or {})
    team_names = dict(team_names or {})
    team_names.setdefault(TEAM_HOME, str(match.get("home_team") or "Hjemmehold"))
    team_names.setdefault(TEAM_AWAY, str(match.get("away_team") or "Udehold"))
    all_stats = [c for c in (_coerce_stat(s) for s in (stats or [])) if c is not None]
    events = [dict(e) for e in (events or [])]
    heatmap_paths = dict(heatmap_paths or {})

    observed = [s for s in all_stats if _enum_value(s.category) == DataCategory.OBSERVED.value]
    computed = [s for s in all_stats if _enum_value(s.category) == DataCategory.COMPUTED.value]
    interps = [s for s in all_stats if _enum_value(s.category) == DataCategory.INTERPRETATION.value]
    if not interps:
        interps = derive_interpretations(observed + computed)
    interps = [s for s in interps
               if s.value is not None and _enum_value(s.quality) != DataQuality.INSUFFICIENT.value]

    L: list[str] = []
    home, away = team_names[TEAM_HOME], team_names[TEAM_AWAY]
    L.append(f"# Analyserapport: {home} – {away}")
    L.append("")
    L.append(f"_Genereret {datetime.now().strftime('%d-%m-%Y %H:%M')} af PitchVision. "
             "Alle tal er automatisk udtrukket fra video og skal læses sammen med kvalitetsangivelserne._")
    L.append("")

    # ---- Kampoversigt
    L.append("## Kampoversigt")
    L.append("")
    L.append(f"- **Hjemmehold:** {home}")
    L.append(f"- **Udehold:** {away}")
    L.append(f"- **Dato:** {match.get('match_date') or 'ukendt'}")
    L.append(f"- **Turnering:** {match.get('competition') or 'ukendt'}")
    if match.get("notes"):
        L.append(f"- **Noter:** {_md(match.get('notes'))}")
    if video_meta is not None:
        L.append(f"- **Videofil:** {Path(video_meta.path).name}")
        L.append(f"- **Opløsning:** {video_meta.width}×{video_meta.height} px, "
                 f"{format_value(round(float(video_meta.fps), 2))} fps")
        L.append(f"- **Varighed:** {_fmt_time(video_meta.duration_s)} ({video_meta.frame_count} frames)")
    else:
        L.append("- **Video:** ukendt")
    L.append("")

    # ---- Datakvalitet
    L.append("## Datakvalitet")
    L.append("")
    by_key = {s.key: s for s in all_stats}
    q_stats = [by_key[k] for k in QUALITY_KEYS if k in by_key]
    if q_stats:
        for s in q_stats:
            val = format_value(s.value)
            if s.value is not None and s.unit:
                val = f"{val} {s.unit}"
            L.append(f"- **{s.label}:** {val} (kvalitet: "
                     f"{QUALITY_LABELS.get(_enum_value(s.quality), _enum_value(s.quality))})")
    else:
        L.append("- Ingen datakvalitetsmålinger tilgængelige.")
    if all_stats:
        counts = {q.value: 0 for q in DataQuality}
        for s in all_stats:
            counts[_enum_value(s.quality)] = counts.get(_enum_value(s.quality), 0) + 1
        L.append(f"- **Målinger fordelt på kvalitet:** god {counts.get('god', 0)}, usikker "
                 f"{counts.get('usikker', 0)}, utilstrækkelig {counts.get('utilstraekkelig', 0)}")
    dq_events = [e for e in events if str(e.get("event_type")) in AUTO_EVENT_TYPES]
    if dq_events:
        no_players = [e for e in dq_events if e.get("event_type") == "datakvalitet_ingen_spillere"]
        no_ball = [e for e in dq_events if e.get("event_type") == "bold_ikke_synlig"]

        def _total(evs: list[dict]) -> float:
            return sum(max(float(e.get("end_s") or 0) - float(e.get("start_s") or 0), 0.0) for e in evs)

        L.append(f"- **Perioder uden spillere:** {len(no_players)} (i alt {_fmt_time(_total(no_players))})")
        L.append(f"- **Perioder uden bold:** {len(no_ball)} (i alt {_fmt_time(_total(no_ball))})")
    L.append("")
    L.append("Kvalitet: *god* = tilstrækkeligt datagrundlag, *usikker* = læses med forsigtighed, "
             "*utilstrækkelig* = vises som \"ukendt\".")
    L.append("")

    # ---- Observeret data
    L.append("## Observeret data")
    L.append("")
    L.append("Direkte optællinger fra detektioner og tracks.")
    L.append("")
    if observed:
        L.extend(_stat_table(observed, team_names))
    else:
        L.append("_Ingen observerede data tilgængelige._")
    L.append("")

    # ---- Beregnet statistik
    L.append("## Beregnet statistik")
    L.append("")
    L.append("Afledt af de observerede data med den angivne metode. \"ukendt\" betyder, at datagrundlaget "
             "ikke var tilstrækkeligt.")
    L.append("")
    if computed:
        L.extend(_stat_table(computed, team_names))
    else:
        L.append("_Ingen beregnet statistik tilgængelig._")
    L.append("")

    # ---- Heatmaps
    L.append("## Heatmaps")
    L.append("")
    if heatmap_paths:
        L.append("_Billedkoordinater – ikke kalibreret til banen._")
        L.append("")
        order = ["all", TEAM_HOME, TEAM_AWAY]
        keys = [k for k in order if k in heatmap_paths] + sorted(k for k in heatmap_paths if k not in order)
        for k in keys:
            title = _heatmap_title(k, team_names)
            L.append(f"### {title}")
            L.append("")
            L.append(f"![{title}]({Path(heatmap_paths[k]).name})")
            L.append("")
    else:
        L.append("_Ingen heatmaps genereret._")
        L.append("")

    # ---- Fortolkning
    L.append("## Forsigtige fortolkninger")
    L.append("")
    L.append("Regelbaserede beskrivelser af de registrerede data – ikke taktiske konklusioner.")
    L.append("")
    if interps:
        for s in interps:
            team_txt = f" [{team_display_name(s.team, team_names)}]" if s.team else ""
            q = QUALITY_LABELS.get(_enum_value(s.quality), _enum_value(s.quality))
            L.append(f"- {s.value}{team_txt} _(kvalitet: {q}; {s.note})_")
    else:
        L.append("_Ingen fortolkninger: datagrundlaget er for spinkelt til forsigtige udsagn._")
    L.append("")

    # ---- Hændelser
    L.append("## Hændelser")
    L.append("")
    confirmed = [e for e in events if _enum_value(e.get("validation_status")) in CONFIRMED_STATUSES]
    rejected = [e for e in events if _enum_value(e.get("validation_status")) in REJECTED_STATUSES]
    pending = [e for e in events if e not in confirmed and e not in rejected]
    L.append("### Bekræftede hændelser")
    L.append("")
    if confirmed:
        L.extend(_event_table(confirmed, team_names))
    else:
        L.append("_Ingen bekræftede hændelser._")
    L.append("")
    L.append("### Afventende / ikke bekræftede hændelser")
    L.append("")
    L.append("Automatiske forslag og observationer, som ikke er kontrolleret af en person.")
    L.append("")
    if pending:
        L.extend(_event_table(pending, team_names))
    else:
        L.append("_Ingen afventende hændelser._")
    L.append("")
    if rejected:
        L.append(f"{len(rejected)} hændelse(r) er afvist af brugeren og indgår ikke i rapporten.")
        L.append("")

    # ---- Begrænsninger
    L.append("## Begrænsninger")
    L.append("")
    for item in LIMITATIONS:
        L.append(f"- {item}")
    if not all_stats:
        L.append("- Der var ingen statistik til rådighed for denne analyse.")
    L.append("")
    return "\n".join(L)
