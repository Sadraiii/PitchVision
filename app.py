"""PitchVision – Streamlit-app til analyse af fodboldkampe.

Start med::

    streamlit run app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

# Sørg for at projektroden kan importeres, uanset hvorfra Streamlit startes.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import load_settings  # noqa: E402
from src.database import repositories  # noqa: E402
from src.database.db import init_db  # noqa: E402
from src.pipeline.launcher import is_process_alive  # noqa: E402
from src.ui import (  # noqa: E402
    common,
    page_events,
    page_heatmaps,
    page_matches,
    page_report,
    page_statistics,
    page_teams,
    page_upload,
    page_video,
    sidebar,
)
from src.utils.logging_config import setup_logging  # noqa: E402

st.set_page_config(page_title="PitchVision", page_icon="⚽", layout="wide")

settings = load_settings()
settings.ensure_dirs()
setup_logging(settings.log_dir)
init_db(settings.database_path)
logger = logging.getLogger("pitchvision.app")

if not st.session_state.get("_stale_runs_checked"):
    with common.db(settings) as conn:
        n = repositories.mark_stale_runs_failed(conn, is_process_alive)
    if n:
        logger.warning("%d hængende analysekørsel(er) markeret som fejlet", n)
    st.session_state["_stale_runs_checked"] = True


def _page(module, title: str, icon: str, url_path: str, default: bool = False) -> st.Page:
    def _run() -> None:
        module.render(settings)
    return st.Page(_run, title=title, icon=icon, url_path=url_path, default=default)


pages = [
    _page(page_matches, "Kampe", "📋", "kampe", default=True),
    _page(page_upload, "Upload & analyse", "📤", "upload"),
    _page(page_video, "Video", "🎬", "video"),
    _page(page_teams, "Hold", "👕", "hold"),
    _page(page_statistics, "Statistik", "📊", "statistik"),
    _page(page_heatmaps, "Heatmaps", "🔥", "heatmaps"),
    _page(page_events, "Hændelser", "⏱️", "haendelser"),
    _page(page_report, "Rapport", "📄", "rapport"),
]

st.sidebar.title("⚽ PitchVision")
sidebar.render_match_selector(settings)
nav = st.navigation(pages)
sidebar.render_data_info(settings)
nav.run()
