"""Side: Hold – holdfarver, tracks og manuel rettelse af holdtilknytning."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import streamlit as st

from config import Settings
from src.core.errors import AnalyzerError
from src.core.types import TEAM_AWAY, TEAM_HOME
from src.database import repositories
from src.pipeline.recompute import recompute_after_corrections
from src.ui import common

logger = logging.getLogger(__name__)


def _swatches(run: dict[str, Any], names: dict[str, str]) -> None:
    colors = common.team_colors_for_run(run)
    if not colors:
        st.caption("Holdfarverne er ikke gemt for denne analysekørsel.")
        return
    cols = st.columns(len(colors))
    for col, (team, bgr) in zip(cols, colors.items()):
        hex_color = common.bgr_to_hex(bgr)
        col.markdown(
            f"<div style='display:flex;align-items:center;gap:.6rem'>"
            f"<div style='width:2.2rem;height:2.2rem;border-radius:.4rem;border:1px solid #888;"
            f"background:{hex_color}'></div><div><b>{names.get(team, team)}</b><br>"
            f"<span style='font-size:.8rem;color:#888'>{hex_color}</span></div></div>",
            unsafe_allow_html=True,
        )


def _save_changes(settings: Settings, run: dict[str, Any], match_id: int,
                  changes: list[tuple[int, str]]) -> None:
    with common.db(settings) as conn:
        for track_id, team in changes:
            repositories.set_track_team(conn, int(run["id"]), int(track_id), team, match_id)
    logger.info("Holdrettelser gemt for run %s: %d tracks", run["id"], len(changes))


def _recompute(settings: Settings, run_id: int) -> None:
    try:
        with st.spinner("Genberegner statistik, heatmaps og rapport …"):
            recompute_after_corrections(run_id, settings)
    except AnalyzerError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        logger.exception("Genberegning fejlede")
        st.error(f"Genberegningen fejlede: {exc}")
        return
    common.load_detections.clear()
    common.flash("Statistik, heatmaps og rapport er genberegnet med de rettede hold.")
    st.rerun()


def render(settings: Settings) -> None:
    st.title("Hold")
    common.show_flash()
    match = common.require_match(settings)
    if match is None:
        return
    run = common.require_finished_run(settings, match["id"])
    if run is None:
        return
    mid, run_id = match["id"], int(run["id"])
    names = common.team_names(match)

    st.warning(
        "Holdtilknytningen er et **automatisk forslag** ud fra trøjefarver (k-means). "
        "Hvilket hold der kaldes 'hjemme' er tilfældigt, og dommere, målmænd og skygger kan "
        "give fejl. Kontrollér og ret tilknytningen, og tryk derefter **Genberegn statistik**."
    )
    st.subheader("Holdfarver")
    _swatches(run, names)

    with common.db(settings) as conn:
        tracks = repositories.get_tracks_df(conn, run_id)
        n_corr = len([c for c in repositories.list_corrections(conn, mid)
                      if c.get("entity_type") == "track" and c.get("run_id") == run_id])
    if tracks.empty:
        st.info("Analysen fandt ingen tracks.")
        return

    st.subheader("Tracks")
    min_det = st.number_input("Vis kun tracks med mindst så mange detektioner", min_value=1,
                              value=1, step=1, key=f"min_det_{run_id}",
                              help="Korte tracks er ofte støj eller ID-skift.")
    view = tracks.loc[tracks["n_detections"].fillna(0) >= min_det].copy()
    label_to_team = {names[t]: t for t in common.TEAM_KEYS}
    team_labels = [names[t] for t in common.TEAM_KEYS]
    view_df = pd.DataFrame({
        "Track": view["track_id"].astype(int),
        "Første (s)": view["first_s"].astype(float).round(1),
        "Sidste (s)": view["last_s"].astype(float).round(1),
        "Detektioner": view["n_detections"].fillna(0).astype(int),
        "Hold": [names.get(t, names["unknown"]) if isinstance(t, str) else names["unknown"]
                 for t in view["team"]],
        "Sikkerhed": pd.to_numeric(view["team_confidence"], errors="coerce").round(2),
        "Kilde": view["team_source"].fillna("auto"),
    }).reset_index(drop=True)

    edited = st.data_editor(
        view_df,
        hide_index=True,
        width="stretch",
        disabled=["Track", "Første (s)", "Sidste (s)", "Detektioner", "Sikkerhed", "Kilde"],
        column_config={
            "Hold": st.column_config.SelectboxColumn("Hold", options=team_labels, required=True),
            "Sikkerhed": st.column_config.NumberColumn(
                "Sikkerhed", help="Holdklassifikationens sikkerhed 0–1 (1,0 = rettet manuelt)."),
            "Kilde": st.column_config.TextColumn("Kilde", help="auto = forslag, manuel = rettet af dig"),
        },
        key=f"tracks_editor_{run_id}",
    )
    st.caption(f"{len(view_df)} af {len(tracks)} tracks vist. Første/sidste angiver synlig tid i "
               "videoen – ikke spilletid.")

    changes: list[tuple[int, str]] = []
    original = dict(zip(view_df["Track"], view_df["Hold"]))
    for tid, label in zip(edited["Track"], edited["Hold"]):
        if label and original.get(tid) != label:
            changes.append((int(tid), label_to_team[label]))

    c1, c2, c3 = st.columns(3)
    if c1.button(f"Gem holdændringer ({len(changes)})", type="primary", disabled=not changes,
                 key=f"save_teams_{run_id}"):
        _save_changes(settings, run, mid, changes)
        common.flash(f"{len(changes)} holdrettelse(r) er gemt. Tryk **Genberegn statistik** for at "
                     "opdatere statistik, heatmaps og rapport.", "info")
        st.rerun()
    if c2.button(f"Byt {names[TEAM_HOME]} ↔ {names[TEAM_AWAY]}", key=f"swap_{run_id}",
                 help="Bytter hjemme- og udehold for alle tracks (registreres som manuelle rettelser)."):
        swaps = [(int(t), TEAM_AWAY if team == TEAM_HOME else TEAM_HOME)
                 for t, team in zip(tracks["track_id"], tracks["team"]) if team in (TEAM_HOME, TEAM_AWAY)]
        if swaps:
            _save_changes(settings, run, mid, swaps)
            common.flash(f"Hold byttet for {len(swaps)} tracks. Tryk **Genberegn statistik**.", "info")
        st.rerun()
    if c3.button("🔄 Genberegn statistik", key=f"recompute_{run_id}",
                 help="Genberegner statistik, heatmaps og rapport ud fra gemte detektioner og de "
                      "aktuelle hold (YOLO køres ikke igen)."):
        _recompute(settings, run_id)

    if n_corr:
        st.caption(f"{n_corr} manuel(le) holdrettelse(r) er registreret for denne analysekørsel.")
