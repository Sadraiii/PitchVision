"""Side: Video – original og annoteret video."""

from __future__ import annotations

import streamlit as st

from config import Settings
from src.database import repositories
from src.ui import common


def render(settings: Settings) -> None:
    st.title("Video")
    match = common.require_match(settings)
    if match is None:
        return
    mid = match["id"]
    with common.db(settings) as conn:
        video = repositories.get_video_for_match(conn, mid)
        run = repositories.get_latest_finished_run(conn, mid)

    tab_annot, tab_orig = st.tabs(["Annoteret video", "Original video"])
    with tab_orig:
        path = common.existing_file(video.get("file_path")) if video else None
        if path is None:
            st.info("Der er ingen video for denne kamp endnu. Upload en under **Upload & analyse**.")
        else:
            st.caption(f"{video.get('original_filename')} – uændret original.")
            st.video(str(path))

    with tab_annot:
        if run is None:
            st.info("Ingen færdig analyse endnu. Den annoterede video vises her, når analysen er færdig.")
        else:
            annotated = common.existing_file(run.get("annotated_video_path"))
            if annotated is None:
                st.warning(f"Analysekørsel #{run['id']} har ingen annoteret video (filen mangler).")
            else:
                st.caption(f"Fra analysekørsel #{run['id']}.")
                st.video(str(annotated))
                st.caption(f"Filen ligger her: `{annotated}`")
        with st.expander("Sådan læses den annoterede video", expanded=True):
            st.markdown(
                "- **Bokse** er personer, som modellen har fundet. Teksten `#12 0.87` betyder "
                "*track-ID 12* og *confidence 0,87* (modellens sikkerhed, 0–1).\n"
                "- **Farven** følger track-ID'et (eller holdfarven, hvis holdtildeling er brugt), "
                "så samme person beholder samme farve, så længe trackingen holder.\n"
                "- **Bolden** vises som en cirkel med teksten `bold`. Bolden er lille og ofte "
                "skjult, så den bliver ikke altid fundet.\n"
                "- **Track-ID'er kan skifte**, når spillere krydser hinanden, går ud af billedet "
                "eller kameraet zoomer. Ét ID er derfor ikke nødvendigvis én spiller hele kampen.\n"
                "- Modellen skelner ikke mellem spillere, dommere og målmænd – alle er 'personer'. "
                "Holdtilknytningen kan rettes under **Hold**.\n"
                "- Den annoterede video er lavet ud fra de analyserede billeder; ved lav "
                "analysehastighed (billeder pr. sekund) kan den virke hakkende."
            )
