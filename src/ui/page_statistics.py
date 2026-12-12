"""Side: Statistik – niveau 1-statistik med kvalitet/metode og grafer."""

from __future__ import annotations

import streamlit as st

from config import Settings
from src.analytics.statistics import (
    stats_to_dataframe,
    team_by_track_from_tracks,
    timeseries_players_per_team,
)
from src.core.types import DataCategory
from src.database import repositories
from src.ui import common


def _stats_tables(stats_df, names: dict[str, str]) -> None:
    df = stats_df.copy()
    df["Kvalitet"] = df["Kvalitet"].map(lambda q: common.QUALITY_LABELS.get(q, q))
    df["Værdi"] = [f"{v} {u}".strip() if v != "ukendt" else "ukendt" for v, u in zip(df["Værdi"], df["Enhed"])]
    shown_cols = ["Måling", "Værdi", "Hold", "Kvalitet", "Metode", "Note"]
    for cat in (DataCategory.OBSERVED.value, DataCategory.COMPUTED.value, DataCategory.INTERPRETATION.value):
        part = df.loc[df["Kategori"] == cat, shown_cols]
        st.subheader(common.CATEGORY_LABELS[cat])
        if part.empty:
            if cat == DataCategory.INTERPRETATION.value:
                st.caption("Ingen fortolkninger – datagrundlaget var ikke stærkt nok, eller der var "
                           "ingen tydelige forskelle.")
            else:
                st.caption("Ingen målinger i denne kategori.")
            continue
        st.dataframe(part, hide_index=True, width="stretch",
                     column_config={"Note": {"width": "large"}, "Måling": {"width": "medium"}})
    st.caption("Kvalitet: 🟢 god · 🟡 usikker (brug med forsigtighed) · 🔴 utilstrækkelig "
               "(for lidt data – vises som 'ukendt').")


def _players_chart(settings: Settings, run_id: int, names: dict[str, str]) -> None:
    st.subheader("Detekterede spillere pr. hold over tid")
    det = common.load_detections(str(settings.database_path), run_id)
    with common.db(settings) as conn:
        tracks = repositories.get_tracks_df(conn, run_id)
    ts = timeseries_players_per_team(det, team_by_track_from_tracks(tracks))
    if ts.empty:
        st.info("Ingen spillerdetektioner at vise.")
        return
    wide = ts.pivot_table(index="timestamp_s", columns="team", values="n_players", aggfunc="sum",
                          fill_value=0)
    wide = wide.rename(columns=lambda t: names.get(t, t))
    # Udglat lidt (rullende gennemsnit), så grafen er læsbar ved mange frames.
    window = max(1, len(wide) // 300)
    if window > 1:
        wide = wide.rolling(window, min_periods=1).mean()
    wide.index.name = "Tid (s)"
    st.line_chart(wide, x_label="Tid i videoen (s)", y_label="Antal detekterede personer")
    st.caption("Tæller personer, som modellen fandt i hvert analyseret billede – ikke antal spillere på "
               "banen. Spillere uden for billedet tælles ikke med."
               + (f" Udglattet over {window} billeder." if window > 1 else ""))


def render(settings: Settings) -> None:
    st.title("Statistik")
    match = common.require_match(settings)
    if match is None:
        return
    run = common.require_finished_run(settings, match["id"])
    if run is None:
        return
    run_id = int(run["id"])
    names = common.team_names(match)

    with st.expander("Hvad betyder tallene – og hvad betyder de ikke?"):
        st.markdown(
            "- **Observeret data** er direkte optællinger af, hvad modellen så (fx andel af billeder "
            "med bolden).\n"
            "- **Beregnet statistik** er udledt af observationerne (fx gennemsnit pr. hold) og "
            "afhænger af tracking og holdtildeling.\n"
            "- **Forsigtige fortolkninger** er simple, regelbaserede udsagn og vises kun, når "
            "datakvaliteten tillader det.\n\n"
            f"**Begrænsninger:** {common.IMAGE_COORD_WARNING} "
            "'Synlig tid' for et track er den tid, en person var fundet i billedet – **ikke spilletid**. "
            "'Spillere' kan også være dommere, målmænd eller tilskuere. Tal, der ikke kan beregnes "
            "pålideligt, vises som **ukendt** i stedet for at blive gættet."
        )

    with common.db(settings) as conn:
        rows = repositories.get_statistics(conn, run_id)
    stats = common.stats_from_rows(rows)
    if not stats:
        st.info("Der er ingen statistik for denne analysekørsel.")
    else:
        _stats_tables(stats_to_dataframe(stats, names), names)

    st.divider()
    _players_chart(settings, run_id, names)
