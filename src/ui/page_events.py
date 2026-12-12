"""Side: Hændelser – tidslinje, manuelle hændelser, bekræft/afvis og klipafspilning."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import Settings
from src.analytics.event_detection import AUTO_EVENT_TYPES, EVENT_TYPES, MANUAL_EVENT_TYPES
from src.core.errors import AnalyzerError
from src.core.types import TEAM_AWAY, TEAM_HOME, EventSuggestion, ValidationStatus
from src.database import repositories
from src.ui import common
from src.video.clip_exporter import export_clip

logger = logging.getLogger(__name__)

TEAM_CHOICES: tuple[str | None, ...] = (None, TEAM_HOME, TEAM_AWAY)


def _type_label(event_type: str) -> str:
    return EVENT_TYPES.get(event_type, event_type)


def _team_label(team: Any, names: dict[str, str]) -> str:
    return "–" if not team else names.get(team, str(team))


def _event_label(e: dict[str, Any]) -> str:
    return (f"#{e['id']} · {_type_label(e['event_type'])} · {common.fmt_time(e['start_s'])}–"
            f"{common.fmt_time(e['end_s'])} · {common.VALIDATION_LABELS.get(e['validation_status'], e['validation_status'])}")


def _timeline(events: list[dict[str, Any]], names: dict[str, str]) -> list[dict[str, Any]]:
    c1, c2, c3 = st.columns([2, 2, 1])
    present_types = sorted({e["event_type"] for e in events}, key=lambda t: list(EVENT_TYPES).index(t)
                           if t in EVENT_TYPES else 999)
    types = c1.multiselect("Type", present_types, default=present_types, format_func=_type_label)
    statuses = sorted({e["validation_status"] for e in events})
    default_status = [s for s in statuses if s != ValidationStatus.REJECTED.value]
    chosen_status = c2.multiselect("Status", statuses, default=default_status,
                                   format_func=lambda s: common.VALIDATION_LABELS.get(s, s))
    only_football = c3.checkbox("Skjul datakvalitet", help="Skjul automatiske datakvalitetshændelser.")
    filtered = [e for e in events if e["event_type"] in types and e["validation_status"] in chosen_status
                and not (only_football and e["event_type"] in AUTO_EVENT_TYPES)]
    if not filtered:
        st.caption("Ingen hændelser matcher filtrene.")
        return filtered
    df = pd.DataFrame([{
        "ID": e["id"],
        "Start": common.fmt_time(e["start_s"]),
        "Slut": common.fmt_time(e["end_s"]),
        "Varighed (s)": round(float(e["end_s"]) - float(e["start_s"]), 1),
        "Type": _type_label(e["event_type"]),
        "Hold": _team_label(e.get("team"), names),
        "Status": common.VALIDATION_LABELS.get(e["validation_status"], e["validation_status"]),
        "Metode": e.get("method") or "",
        "Beskrivelse": e.get("description") or "",
    } for e in filtered])
    st.dataframe(df, hide_index=True, width="stretch")
    return filtered


def _create_form(settings: Settings, match_id: int, run_id: int | None, max_s: float | None,
                 names: dict[str, str]) -> None:
    with st.form(f"new_event_{match_id}", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns([2, 1, 1, 2])
        event_type = c1.selectbox("Type", MANUAL_EVENT_TYPES, format_func=_type_label)
        start_s = c2.number_input("Start (sek.)", min_value=0.0, max_value=max_s, value=0.0, step=1.0)
        end_s = c3.number_input("Slut (sek.)", min_value=0.0, max_value=max_s, value=0.0, step=1.0)
        team = c4.selectbox("Hold", TEAM_CHOICES, format_func=lambda t: "Intet hold" if t is None else names[t])
        description = st.text_input("Beskrivelse (valgfri)", max_chars=500)
        submitted = st.form_submit_button("Tilføj hændelse", type="primary")
    if not submitted:
        return
    if end_s < start_s:
        st.error("Sluttiden skal være samme tidspunkt som eller efter starttiden.")
        return
    event = EventSuggestion(
        event_type=event_type, start_s=float(start_s), end_s=float(end_s), confidence=None,
        method="manuel_registrering", validation_status=ValidationStatus.MANUAL, team=team,
        description=description.strip(),
    )
    with common.db(settings) as conn:
        repositories.add_event(conn, match_id, event, run_id=run_id)
    common.flash(f"Hændelsen '{_type_label(event_type)}' ved {common.fmt_time(start_s)} er tilføjet.")
    st.rerun()


def _set_status(settings: Settings, event: dict[str, Any], match_id: int, status: ValidationStatus) -> None:
    with common.db(settings) as conn:
        repositories.update_event(conn, int(event["id"]), match_id, validation_status=status.value)
    common.flash(f"Hændelse #{event['id']} er markeret som {common.VALIDATION_LABELS[status.value]}.")
    st.rerun()


def _edit_form(settings: Settings, event: dict[str, Any], match_id: int, max_s: float | None,
               names: dict[str, str]) -> None:
    eid = int(event["id"])
    type_options = list(EVENT_TYPES)
    if event["event_type"] not in type_options:
        type_options.append(event["event_type"])
    with st.form(f"edit_event_{eid}"):
        c1, c2, c3, c4 = st.columns([2, 1, 1, 2])
        event_type = c1.selectbox("Type", type_options, index=type_options.index(event["event_type"]),
                                  format_func=_type_label)
        cap = max_s if max_s and max_s >= float(event["end_s"]) else None
        start_s = c2.number_input("Start (sek.)", min_value=0.0, max_value=cap,
                                  value=float(event["start_s"]), step=1.0)
        end_s = c3.number_input("Slut (sek.)", min_value=0.0, max_value=cap,
                                value=float(event["end_s"]), step=1.0)
        team_options = list(TEAM_CHOICES)
        if event.get("team") not in team_options:
            team_options.append(event.get("team"))
        team = c4.selectbox("Hold", team_options, index=team_options.index(event.get("team")),
                            format_func=lambda t: "Intet hold" if t is None else names.get(t, t))
        description = st.text_input("Beskrivelse", value=event.get("description") or "", max_chars=500)
        submitted = st.form_submit_button("Gem ændringer")
    if not submitted:
        return
    if end_s < start_s:
        st.error("Sluttiden skal være samme tidspunkt som eller efter starttiden.")
        return
    changes = {k: v for k, v in {
        "event_type": event_type, "start_s": float(start_s), "end_s": float(end_s), "team": team,
        "description": description.strip(),
    }.items() if v != event.get(k)}
    if not changes:
        st.info("Ingen ændringer.")
        return
    with common.db(settings) as conn:
        repositories.update_event(conn, eid, match_id, **changes)
    common.flash(f"Hændelse #{eid} er opdateret (ændringen er logget).")
    st.rerun()


def _clip_section(settings: Settings, event: dict[str, Any], video: dict[str, Any] | None,
                  run: dict[str, Any] | None, match_id: int) -> None:
    src = common.existing_file(video.get("file_path")) if video else None
    if src is None:
        st.caption("Ingen video tilgængelig til afspilning.")
        return
    eid = int(event["id"])
    pad = st.slider("Sekunder før/efter hændelsen", 0, 15, 3, key=f"pad_{eid}")
    duration = float(video.get("duration_s") or 0) or None
    start = max(0.0, float(event["start_s"]) - pad)
    end = float(event["end_s"]) + pad
    if duration:
        end = min(end, duration)
    if end <= start:
        end = start + 1.0

    c1, c2 = st.columns(2)
    with c1:
        st.caption(f"Original video fra {common.fmt_time(start)} til {common.fmt_time(end)}")
        st.video(str(src), start_time=int(start), end_time=int(end) + 1)
    with c2:
        base = Path(run["output_dir"]) if run and run.get("output_dir") else settings.processed_dir / str(match_id)
        clip_path = base / "clips" / f"event_{eid}_{int(start * 1000)}_{int(end * 1000)}.mp4"
        if not clip_path.is_file():
            if st.button("✂️ Eksportér klip", key=f"export_{eid}",
                         help="Gemmer et separat klip, som kan downloades."):
                try:
                    with st.spinner("Eksporterer klip …"):
                        export_clip(src, clip_path, start, end)
                except AnalyzerError as exc:
                    st.error(str(exc))
                    return
                st.rerun()
        if clip_path.is_file():
            st.caption("Eksporteret klip")
            st.video(str(clip_path))
            st.download_button("Download klip", data=clip_path.read_bytes(), file_name=clip_path.name,
                               mime="video/mp4", key=f"dl_clip_{eid}")


def render(settings: Settings) -> None:
    st.title("Hændelser")
    common.show_flash()
    match = common.require_match(settings)
    if match is None:
        return
    mid = match["id"]
    names = common.team_names(match)
    with common.db(settings) as conn:
        events = repositories.list_events(conn, mid)
        run = repositories.get_latest_finished_run(conn, mid)
        video = repositories.get_video_for_match(conn, mid)
    max_s = float(video["duration_s"]) if video and video.get("duration_s") else None
    # Automatiske (ukontrollerede) forslag fra ældre kørsler er forældede – vis kun dem fra
    # seneste færdige kørsel. Manuelle, bekræftede og afviste hændelser vises altid.
    latest_run_id = int(run["id"]) if run else None
    events = [e for e in events if not (e["validation_status"] == ValidationStatus.AUTO.value
                                        and e.get("run_id") not in (None, latest_run_id))]

    st.caption(
        "Automatiske hændelser er **observationer om datagrundlaget** (fx perioder uden detekterede "
        "spillere eller uden synlig bold) – ikke fodboldhændelser. Skud, mål, hjørnespark osv. "
        "registreres manuelt nedenfor."
    )
    if run is None:
        st.info("Ingen færdig analyse endnu – automatiske hændelser vises efter analysen. Du kan "
                "stadig registrere hændelser manuelt.")

    with st.expander("➕ Registrér hændelse manuelt", expanded=not events):
        _create_form(settings, mid, int(run["id"]) if run else None, max_s, names)

    st.subheader("Tidslinje")
    if not events:
        st.info("Der er ingen hændelser endnu.")
        return
    filtered = _timeline(events, names)
    if not filtered:
        return

    st.subheader("Gennemgå hændelse")
    event = st.selectbox("Vælg hændelse", filtered, format_func=_event_label, key=f"event_sel_{mid}")
    if event is None:
        return
    c1, c2, c3 = st.columns(3)
    if c1.button("✅ Bekræft", key=f"confirm_{event['id']}",
                 disabled=event["validation_status"] == ValidationStatus.CONFIRMED.value):
        _set_status(settings, event, mid, ValidationStatus.CONFIRMED)
    if c2.button("🚫 Afvis", key=f"reject_{event['id']}",
                 disabled=event["validation_status"] == ValidationStatus.REJECTED.value):
        _set_status(settings, event, mid, ValidationStatus.REJECTED)
    if event["validation_status"] == ValidationStatus.MANUAL.value or event["event_type"] not in AUTO_EVENT_TYPES:
        if c3.button("🗑️ Slet", key=f"delete_event_{event['id']}"):
            with common.db(settings) as conn:
                repositories.delete_event(conn, int(event["id"]))
            common.flash(f"Hændelse #{event['id']} er slettet.")
            st.rerun()

    tab_play, tab_edit = st.tabs(["Afspil", "Redigér"])
    with tab_play:
        _clip_section(settings, event, video, run, mid)
    with tab_edit:
        _edit_form(settings, event, mid, max_s, names)
