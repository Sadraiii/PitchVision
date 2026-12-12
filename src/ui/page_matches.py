"""Side: Kampe – opret, vis, redigér og slet kampe."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from config import Settings
from src.core.errors import AnalyzerError
from src.database import repositories
from src.pipeline.storage import delete_match_files
from src.ui import common
from src.utils.validators import validate_match_input

logger = logging.getLogger(__name__)


def _parse_date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _clean(text: str | None) -> str | None:
    text = (text or "").strip()
    return text or None


def _create_form(settings: Settings) -> None:
    with st.form("create_match", clear_on_submit=True):
        c1, c2 = st.columns(2)
        home = c1.text_input("Hjemmehold *", max_chars=100)
        away = c2.text_input("Udehold *", max_chars=100)
        c3, c4, c5 = st.columns(3)
        match_date = c3.date_input("Kampdato", value=date.today(), format="DD-MM-YYYY")
        competition = c4.text_input("Turnering (valgfri)")
        duration = c5.number_input("Kamplængde i minutter (valgfri)", min_value=0.0,
                                   max_value=300.0, value=None, step=5.0)
        notes = st.text_area("Noter (valgfri)", height=80)
        submitted = st.form_submit_button("Opret kamp", type="primary")
    if not submitted:
        return
    errors = validate_match_input(home, away, match_date)
    if errors:
        for e in errors:
            st.error(e)
        return
    with common.db(settings) as conn:
        match_id = repositories.create_match(
            conn, home.strip(), away.strip(), match_date, competition=_clean(competition),
            duration_min=float(duration) if duration else None, notes=_clean(notes),
        )
    logger.info("Kamp %s oprettet", match_id)
    common.set_selected_match_id(match_id)
    common.flash(f"Kampen {home.strip()} – {away.strip()} er oprettet og valgt. "
                 "Gå videre til **Upload & analyse**.")
    st.rerun()


def _matches_table(matches: list[dict[str, Any]]) -> None:
    rows = [{
        "ID": m["id"],
        "Hjemme": m.get("home_team"),
        "Ude": m.get("away_team"),
        "Dato": m.get("match_date") or "",
        "Turnering": m.get("competition") or "",
        "Video": m.get("video_filename") or "–",
        "Seneste analyse": common.status_label(m.get("latest_run_status")) if m.get("latest_run_status") else "–",
    } for m in matches]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _edit_form(settings: Settings, match: dict[str, Any]) -> None:
    mid = match["id"]
    with st.form(f"edit_match_{mid}"):
        c1, c2 = st.columns(2)
        home = c1.text_input("Hjemmehold *", value=match.get("home_team") or "", max_chars=100)
        away = c2.text_input("Udehold *", value=match.get("away_team") or "", max_chars=100)
        c3, c4, c5 = st.columns(3)
        match_date = c3.date_input("Kampdato", value=_parse_date(match.get("match_date")),
                                   format="DD-MM-YYYY")
        competition = c4.text_input("Turnering", value=match.get("competition") or "")
        duration = c5.number_input("Kamplængde i minutter", min_value=0.0, max_value=300.0,
                                   value=match.get("duration_min"), step=5.0)
        notes = st.text_area("Noter", value=match.get("notes") or "", height=80)
        submitted = st.form_submit_button("Gem ændringer")
    if not submitted:
        return
    errors = validate_match_input(home, away, match_date)
    if errors:
        for e in errors:
            st.error(e)
        return
    with common.db(settings) as conn:
        repositories.update_match(
            conn, mid, home_team=home.strip(), away_team=away.strip(),
            match_date=match_date.isoformat() if match_date else None,
            competition=_clean(competition), duration_min=float(duration) if duration else None,
            notes=_clean(notes),
        )
    common.flash("Kampen er opdateret.")
    st.rerun()


def _delete_section(settings: Settings, match: dict[str, Any]) -> None:
    mid = match["id"]
    with common.db(settings) as conn:
        runs = repositories.list_runs(conn, mid)
        video = repositories.get_video_for_match(conn, mid)
    running = [r for r in runs if r.get("status") in common.ACTIVE_STATUSES]
    st.markdown(
        "Sletning fjerner **permanent**:\n"
        "- kampen og alle tilknyttede data i databasen (videoregistreringer, analysekørsler, "
        "detektioner, tracks, statistik, hændelser, heatmaps og manuelle rettelser)\n"
        f"- den originale video på disken (`{settings.videos_dir / str(mid)}`)\n"
        f"- alle analyseresultater på disken (`{settings.processed_dir / str(mid)}`): annoterede "
        "videoer, heatmaps, rapporter og klip\n\n"
        "Handlingen kan ikke fortrydes."
    )
    if video:
        st.caption(f"Video: {video.get('original_filename')} · {len(runs)} analysekørsel(er)")
    if running:
        st.warning("Der kører en analyse for kampen. Stop den under **Upload & analyse**, før du sletter.")
    confirm = st.checkbox("Ja, jeg forstår, at kampen og alle filer slettes permanent.",
                          key=f"confirm_delete_{mid}")
    if st.button("Slet kamp", type="primary", disabled=not confirm or bool(running),
                 key=f"delete_{mid}"):
        try:
            with common.db(settings) as conn:
                paths = repositories.delete_match(conn, mid)
            paths += [str(settings.videos_dir / str(mid)), str(settings.processed_dir / str(mid))]
            deleted = delete_match_files(paths, settings)
        except AnalyzerError as exc:
            st.error(str(exc))
            return
        logger.info("Kamp %s slettet (%d filer/mapper)", mid, len(deleted))
        common.set_selected_match_id(None)
        common.flash(f"Kampen er slettet ({len(deleted)} filer/mapper fjernet fra disken).")
        st.rerun()


def render(settings: Settings) -> None:
    st.title("Kampe")
    common.show_flash()

    with common.db(settings) as conn:
        matches = repositories.list_matches(conn)

    with st.expander("➕ Opret ny kamp", expanded=not matches):
        _create_form(settings)

    st.subheader("Alle kampe")
    if not matches:
        st.info("Der er ingen kampe endnu. Opret den første kamp ovenfor.")
        return
    _matches_table(matches)

    match_id = common.get_selected_match_id()
    match = next((m for m in matches if m["id"] == match_id), None)
    if match is None:
        st.info("Vælg en kamp i menuen til venstre for at redigere eller slette den.")
        return

    st.subheader(f"Valgt kamp: {match['home_team']} – {match['away_team']}")
    tab_edit, tab_delete = st.tabs(["Redigér", "Slet"])
    with tab_edit:
        _edit_form(settings, match)
    with tab_delete:
        _delete_section(settings, match)
