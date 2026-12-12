"""Sidebar: kampvælger og information om, hvor data gemmes."""

from __future__ import annotations

import streamlit as st

from config import Settings
from src.database import repositories
from src.ui import common

_WIDGET_KEY = "_match_select"


def _on_select() -> None:
    common.set_selected_match_id(st.session_state.get(_WIDGET_KEY))


def render_match_selector(settings: Settings) -> None:
    with common.db(settings) as conn:
        matches = repositories.list_matches(conn)
    labels = {m["id"]: common.match_label(m) for m in matches}
    ids = list(labels)

    current = common.get_selected_match_id()
    if current not in labels:
        current = ids[0] if ids else None
        common.set_selected_match_id(current)
    # Synkronisér widgetten med den valgte kamp (kan være ændret af en side, fx ved oprettelse).
    st.session_state[_WIDGET_KEY] = current

    st.sidebar.selectbox(
        "Kamp", ids, format_func=lambda i: labels.get(i, str(i)), key=_WIDGET_KEY,
        on_change=_on_select, placeholder="Ingen kampe – opret en under Kampe",
    )


def render_data_info(settings: Settings) -> None:
    with st.sidebar.expander("🔒 Hvor gemmes data?"):
        st.markdown(
            "Alt gemmes **lokalt på denne computer** – videoer og resultater sendes ikke til "
            "eksterne tjenester (kun YOLO-modellen hentes fra internettet første gang).\n\n"
            f"- Videoer: `{settings.videos_dir}`\n"
            f"- Analyseresultater: `{settings.processed_dir}`\n"
            f"- Database: `{settings.database_path}`\n"
            f"- Logfiler: `{settings.log_dir}`\n\n"
            "Videoer kan vise genkendelige personer. Slet en kamp under **Kampe** for at fjerne "
            "video, analyser og data permanent. Placeringen ændres med miljøvariablen `FMA_DATA_DIR`."
        )
