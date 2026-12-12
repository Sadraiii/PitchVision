"""Side: Upload & analyse – upload video, vis metadata, start/stop analyse."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import Settings
from src.core.errors import AnalyzerError, VideoValidationError
from src.core.types import AnalysisStatus
from src.database import repositories
from src.pipeline.launcher import cancel_run, start_analysis_process
from src.pipeline.storage import save_uploaded_video
from src.ui import common
from src.video.video_loader import validate_video

logger = logging.getLogger(__name__)

IMGSZ_OPTIONS = [640, 960, 1280]
DEVICE_OPTIONS = {"auto": "Automatisk (GPU hvis tilgængelig)", "cpu": "CPU", "cuda": "NVIDIA GPU (cuda)"}


def _upload_section(settings: Settings, match: dict[str, Any], video: dict[str, Any] | None) -> None:
    mid = match["id"]
    st.subheader("1. Video")
    if video:
        st.success(f"Video uploadet: **{video.get('original_filename')}**")
        st.dataframe(common.video_metadata_table(video), hide_index=True, width="stretch")
        if common.existing_file(video.get("file_path")) is None:
            st.warning("Videofilen findes ikke længere på disken. Upload den igen.")
    label = "Upload en anden video" if video else "Upload video"
    with st.expander(label, expanded=video is None):
        st.caption(
            f"Kun MP4-filer. Maks. {settings.max_upload_mb} MB pr. fil "
            "(serverens grænse sættes med `server.maxUploadSize` i `.streamlit/config.toml`). "
            "Den originale video gemmes uændret og overskrives aldrig af en analyse."
        )
        n = st.session_state.get("_uploader_counter", 0)
        uploaded = st.file_uploader("Vælg MP4-fil", type=["mp4"], key=f"uploader_{mid}_{n}")
        if uploaded is not None and st.button("Gem video", type="primary", key=f"save_video_{mid}"):
            _save_upload(settings, mid, uploaded)


def _save_upload(settings: Settings, match_id: int, uploaded: Any) -> None:
    path: Path | None = None
    try:
        with st.spinner("Gemmer og kontrollerer videoen …"):
            uploaded.seek(0)
            path = save_uploaded_video(match_id, uploaded.name, uploaded, settings)
            meta = validate_video(path, settings.allowed_extensions, settings.max_upload_mb)
        with common.db(settings) as conn:
            repositories.add_video(conn, match_id, path, uploaded.name, meta)
    except VideoValidationError as exc:
        if path is not None:
            Path(path).unlink(missing_ok=True)
        st.error(f"Videoen kunne ikke bruges: {exc}")
        return
    except AnalyzerError as exc:
        if path is not None:
            Path(path).unlink(missing_ok=True)
        st.error(str(exc))
        return
    except OSError as exc:
        logger.exception("Upload fejlede")
        if path is not None:
            Path(path).unlink(missing_ok=True)
        st.error(f"Videoen kunne ikke gemmes på disken: {exc}")
        return
    logger.info("Video gemt for kamp %s: %s", match_id, path)
    # Nyt widget-key tømmer uploaderen, så samme fil ikke gemmes to gange.
    st.session_state["_uploader_counter"] = st.session_state.get("_uploader_counter", 0) + 1
    common.flash("Videoen er gemt og kontrolleret. Du kan nu starte analysen.")
    st.rerun()


def _settings_section(settings: Settings, match: dict[str, Any], video: dict[str, Any] | None,
                      active_run: dict[str, Any] | None) -> None:
    mid = match["id"]
    st.subheader("2. Analyse")
    default_fps = float(min(25.0, max(1.0, settings.sample_fps)))
    c1, c2, c3 = st.columns(3)
    sample_fps = c1.slider(
        "Analyserede billeder pr. sekund", min_value=1.0, max_value=25.0, value=default_fps,
        step=1.0, key=f"fps_{mid}",
        help="Flere billeder giver mere stabil tracking, men analysen tager længere tid.",
    )
    imgsz = c2.selectbox(
        "Billedstørrelse til YOLO (imgsz)", IMGSZ_OPTIONS,
        index=IMGSZ_OPTIONS.index(settings.imgsz) if settings.imgsz in IMGSZ_OPTIONS else 1,
        key=f"imgsz_{mid}",
        help="Større værdi finder små objekter (fx bolden) bedre, men er langsommere.",
    )
    device_keys = list(DEVICE_OPTIONS)
    device = c3.selectbox(
        "Beregningsenhed", device_keys, format_func=DEVICE_OPTIONS.get,
        index=device_keys.index(settings.device) if settings.device in device_keys else 0,
        key=f"device_{mid}",
    )
    c4, c5 = st.columns([1, 2])
    limit = c4.checkbox("Analysér kun de første N sekunder", key=f"limit_{mid}",
                        help="Nyttigt til en hurtig test af indstillingerne.")
    max_seconds = None
    if limit:
        max_dur = float(video.get("duration_s") or 0) if video else 0.0
        max_seconds = c5.number_input(
            "Antal sekunder", min_value=1.0, max_value=max(max_dur, 1.0) if max_dur else None,
            value=min(60.0, max_dur) if max_dur else 60.0, step=10.0, key=f"maxsec_{mid}",
        )

    if video and video.get("duration_s"):
        dur = float(max_seconds or video["duration_s"])
        st.caption(f"Analysen behandler ca. {int(dur * sample_fps):,} billeder.".replace(",", "."))

    disabled = video is None or active_run is not None
    if video is None:
        st.info("Upload en video, før du kan starte analysen.")
    elif active_run is not None:
        st.caption("En analyse kører allerede for denne kamp.")
    if st.button("▶️ Start analyse", type="primary", disabled=disabled, key=f"start_{mid}"):
        overrides = {"sample_fps": float(sample_fps), "imgsz": int(imgsz), "device": str(device),
                     "max_seconds": float(max_seconds) if max_seconds else None}
        try:
            run_id = start_analysis_process(mid, settings, overrides)
        except AnalyzerError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 – vis forståelig fejl frem for stacktrace
            logger.exception("Kunne ikke starte analyse")
            st.error(f"Analysen kunne ikke startes: {exc}")
            return
        common.flash(f"Analysekørsel #{run_id} er startet. Du kan følge fremdriften nedenfor.", "info")
        st.rerun()


def _progress_body(settings: Settings, run_id: int, was_active: bool) -> None:
    with common.db(settings) as conn:
        run = repositories.get_run(conn, run_id)
    if run is None:
        return
    status = run.get("status")
    if was_active and status not in common.ACTIVE_STATUSES:
        st.rerun(scope="app")
    progress = float(run.get("progress") or 0.0)
    st.markdown(f"**Analysekørsel #{run_id}** – {common.status_label(status)}")
    st.progress(min(max(progress, 0.0), 1.0), text=f"{progress * 100:.0f} % – {run.get('message') or ''}")
    if st.button("⏹️ Stop analyse", key=f"cancel_{run_id}"):
        try:
            ok = cancel_run(run_id, settings)
        except AnalyzerError as exc:
            st.error(str(exc))
            return
        common.flash("Analysen er stoppet." if ok else "Analysen kunne ikke stoppes (den er måske allerede færdig).",
                     "info" if ok else "warning")
        st.rerun(scope="app")


@st.fragment(run_every=2)
def _live_progress(settings: Settings, run_id: int) -> None:
    """Opdateres automatisk hvert 2. sekund, mens analysen kører."""
    _progress_body(settings, run_id, was_active=True)


def _status_section(settings: Settings, latest: dict[str, Any] | None,
                    active_run: dict[str, Any] | None) -> None:
    if active_run is not None:
        _live_progress(settings, int(active_run["id"]))
        st.caption("Siden opdateres automatisk. Du kan roligt skifte side – analysen kører videre i baggrunden.")
        return
    if latest is None:
        return
    status = latest.get("status")
    if status == AnalysisStatus.FAILED.value:
        st.error(f"Seneste analyse (#{latest['id']}) fejlede: "
                 f"{latest.get('error') or latest.get('message') or 'ukendt fejl'}")
    elif status == AnalysisStatus.DONE.value:
        st.success(f"Seneste analyse (#{latest['id']}) er færdig. Se resultaterne under **Video**, "
                   "**Hold**, **Statistik**, **Heatmaps** og **Rapport**.")


def _runs_table(runs: list[dict[str, Any]]) -> None:
    st.subheader("Tidligere analysekørsler")
    if not runs:
        st.caption("Ingen analyser endnu.")
        return
    rows = []
    for r in runs:
        s = r.get("settings") or {}
        max_s = s.get("max_seconds")
        rows.append({
            "Kørsel": r["id"],
            "Status": common.status_label(r.get("status")),
            "Fremdrift": f"{float(r.get('progress') or 0) * 100:.0f} %",
            "Startet": (r.get("started_at") or "")[:19].replace("T", " "),
            "Afsluttet": (r.get("finished_at") or "")[:19].replace("T", " "),
            "Billeder/s": s.get("sample_fps", ""),
            "imgsz": s.get("imgsz", ""),
            "Enhed": s.get("device", ""),
            "Begrænset til": f"{max_s:g} s" if isinstance(max_s, (int, float)) else "hele videoen",
            "Besked": r.get("error") or r.get("message") or "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Hver analyse gemmes i sin egen mappe; en ny analyse overskriver hverken den "
               "originale video eller tidligere kørsler.")


def render(settings: Settings) -> None:
    st.title("Upload & analyse")
    common.show_flash()
    match = common.require_match(settings)
    if match is None:
        return
    mid = match["id"]
    st.caption(f"{match['home_team']} – {match['away_team']} ({match.get('match_date') or 'uden dato'})")

    with common.db(settings) as conn:
        video = repositories.get_video_for_match(conn, mid)
        runs = repositories.list_runs(conn, mid)
    latest = runs[0] if runs else None
    active_run = next((r for r in runs if r.get("status") in common.ACTIVE_STATUSES), None)

    _upload_section(settings, match, video)
    st.divider()
    _settings_section(settings, match, video, active_run)
    _status_section(settings, latest, active_run)
    st.divider()
    _runs_table(runs)
