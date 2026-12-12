"""Genberegning efter manuelle rettelser (uden at køre YOLO igen)."""

from __future__ import annotations

import logging

from config import Settings
from src.core.types import AnalysisStatus
from src.database import repositories as repo
from src.database.db import get_connection
from src.pipeline.outputs import build_outputs

logger = logging.getLogger(__name__)


def recompute_after_corrections(run_id: int, settings: Settings) -> None:
    """Genberegn statistik, heatmaps, datakvalitetshændelser og rapport for en færdig kørsel.

    Bruger de gemte detektioner og de aktuelle (evt. manuelt rettede) holdtilknytninger.
    Manuelle og bekræftede hændelser bevares; kun automatiske hændelser for kørslen
    genskabes.

    Raises:
        ValueError: Hvis kørslen ikke findes eller ikke er færdig.
    """
    conn = get_connection(settings.database_path)
    try:
        run = repo.get_run(conn, run_id)
        if run is None:
            raise ValueError(f"Analysekørsel {run_id} findes ikke.")
        if run.get("status") != AnalysisStatus.DONE.value:
            raise ValueError("Kun færdige analyser kan genberegnes.")
        build_outputs(conn, run_id, bins=settings.heatmap_bins)
        logger.info("Kørsel %s genberegnet efter manuelle rettelser", run_id)
    finally:
        conn.close()
