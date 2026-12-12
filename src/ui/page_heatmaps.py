"""Side: Heatmaps – positioner i billedet for alle, pr. hold eller pr. track."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import Settings
from src.database import repositories
from src.ui import common

SCOPE_LABELS = {"all": "Alle spillere", "team": "Pr. hold", "track": "Enkelt track (spiller-ID)"}


def _track_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    value = str(row.get("scope_value") or "")
    return (int(value), value) if value.isdigit() else (10**9, value)


def render(settings: Settings) -> None:
    st.title("Heatmaps")
    match = common.require_match(settings)
    if match is None:
        return
    run = common.require_finished_run(settings, match["id"])
    if run is None:
        return
    names = common.team_names(match)
    with common.db(settings) as conn:
        heatmaps = repositories.list_heatmaps(conn, int(run["id"]))
    if not heatmaps:
        st.info("Der blev ikke lavet nogen heatmaps i denne analyse.")
        return

    st.info(common.IMAGE_COORD_WARNING + " Heatmaps viser, hvor i **billedet** personerne blev "
            "registreret (fodpunktet af boksen).")

    available = [s for s in ("all", "team", "track") if any(h["scope"] == s for h in heatmaps)]
    scope = st.radio("Vis", available, format_func=SCOPE_LABELS.get, horizontal=True,
                     key=f"hm_scope_{run['id']}")
    candidates = [h for h in heatmaps if h["scope"] == scope]

    if scope == "team":
        selected = st.selectbox("Hold", candidates,
                                format_func=lambda h: names.get(h.get("scope_value"), h.get("scope_value")),
                                key=f"hm_team_{run['id']}")
        to_show = [selected] if selected else []
        if len(candidates) > 1 and st.checkbox("Vis alle hold side om side", key=f"hm_all_{run['id']}"):
            to_show = candidates
    elif scope == "track":
        candidates = sorted(candidates, key=_track_sort_key)
        selected = st.selectbox("Track", candidates, format_func=lambda h: f"#{h.get('scope_value')}",
                                key=f"hm_track_{run['id']}")
        to_show = [selected] if selected else []
        st.caption("Bemærk: et track-ID følger én person, så længe trackingen holder – ID-skift er almindelige.")
    else:
        to_show = candidates[:1]

    cols = st.columns(len(to_show)) if len(to_show) > 1 else [st.container()]
    for col, h in zip(cols, to_show):
        path = common.existing_file(h.get("file_path"))
        caption = {"all": "Alle spillere", "team": names.get(h.get("scope_value"), h.get("scope_value")),
                   "track": f"Track #{h.get('scope_value')}"}.get(h["scope"], "")
        if path is None:
            col.warning(f"Billedfilen mangler: {h.get('file_path')}")
        else:
            col.image(str(path), caption=caption, width="stretch")
