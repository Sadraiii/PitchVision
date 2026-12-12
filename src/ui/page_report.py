"""Side: Rapport – vis Markdown-rapport, heatmaps og download."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import streamlit as st

from config import Settings
from src.database import repositories
from src.ui import common

_IMAGE_MD = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _strip_images(markdown: str) -> str:
    """Erstat billedlinks (relative filnavne virker ikke i st.markdown) med en henvisning."""
    return _IMAGE_MD.sub(lambda m: f"_[Billede: {m.group(1) or Path(m.group(2)).name} – se nedenfor]_", markdown)


def _zip_bundle(report_path: Path, images: list[Path]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(report_path, report_path.name)
        for img in images:
            zf.write(img, img.name)
    return buf.getvalue()


def render(settings: Settings) -> None:
    st.title("Rapport")
    match = common.require_match(settings)
    if match is None:
        return
    run = common.require_finished_run(settings, match["id"])
    if run is None:
        return
    report_path = common.existing_file(run.get("report_path"))
    if report_path is None:
        st.warning("Rapportfilen for denne analysekørsel blev ikke fundet.")
        return
    markdown = report_path.read_text(encoding="utf-8")
    names = common.team_names(match)
    with common.db(settings) as conn:
        heatmaps = repositories.list_heatmaps(conn, int(run["id"]))
    images = [p for p in (common.existing_file(h.get("file_path")) for h in heatmaps
                          if h.get("scope") in ("all", "team")) if p is not None]
    all_images = [p for p in (common.existing_file(h.get("file_path")) for h in heatmaps) if p is not None]

    base = f"rapport_kamp_{match['id']}_run_{run['id']}"
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download rapport (Markdown)", data=markdown.encode("utf-8"),
                       file_name=f"{base}.md", mime="text/markdown")
    if all_images:
        c2.download_button("⬇️ Download rapport + heatmaps (ZIP)", data=_zip_bundle(report_path, all_images),
                           file_name=f"{base}.zip", mime="application/zip",
                           help="Markdown-filen og billederne i samme mappe, så billedlinks virker.")
    st.divider()

    st.markdown(_strip_images(markdown))

    if images:
        st.divider()
        st.subheader("Heatmaps")
        st.caption(common.IMAGE_COORD_WARNING)
        cols = st.columns(min(3, len(images)))
        labels = {"all": "Alle spillere"}
        for i, (h, p) in enumerate((h, common.existing_file(h.get("file_path"))) for h in heatmaps
                                   if h.get("scope") in ("all", "team")):
            if p is None:
                continue
            caption = labels.get(h["scope"]) or names.get(h.get("scope_value"), h.get("scope_value"))
            cols[i % len(cols)].image(str(p), caption=caption, width="stretch")
