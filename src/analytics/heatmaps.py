"""Heatmaps over registrerede spillerpositioner i *billedkoordinater*.

Positionerne er fodpunktet (bundmidt) af hver spillerboks, normaliseret til 0–1
i forhold til videoens bredde/højde. Der er ingen kalibrering til banen
(ingen homografi), og kameraet kan panorere/zoome. En heatmap viser derfor, hvor
i *billedet* spillerne blev registreret – ikke hvor på banen de var.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core.types import CLASS_PLAYER  # noqa: E402

CALIBRATION_NOTE = "Billedkoordinater – ikke kalibreret til banen"


def positions_from_detections(
    detections_df: pd.DataFrame,
    width: int,
    height: int,
    team_by_track: dict[int, str] | None = None,
    team: str | None = None,
    track_id: int | None = None,
) -> np.ndarray:
    """Udtræk normaliserede fodpunkter (x, y) for spillerdetektioner.

    Args:
        detections_df: Detektioner med kolonnerne ``class_name, x1, y1, x2, y2, track_id``.
        width: Videobredde i pixels (>0).
        height: Videohøjde i pixels (>0).
        team_by_track: Mapping track_id → hold. Påkrævet når ``team`` angives.
        team: Filtrér til dette hold (fx ``TEAM_HOME``). Kræver ``team_by_track``.
        track_id: Filtrér til ét track.

    Returns:
        Array med shape (N, 2) af float i intervallet [0, 1]; (0, 2) hvis intet matcher.
    """
    empty = np.zeros((0, 2), dtype=float)
    if detections_df is None or detections_df.empty or width <= 0 or height <= 0:
        return empty
    required = {"class_name", "x1", "x2", "y2"}
    if not required.issubset(detections_df.columns):
        return empty

    df = detections_df.loc[detections_df["class_name"] == CLASS_PLAYER]
    if track_id is not None or team is not None:
        if "track_id" not in df.columns:
            return empty
        df = df.loc[df["track_id"].notna()]
        tids = df["track_id"].astype("int64")
        if track_id is not None:
            df = df.loc[tids == int(track_id)]
            tids = tids.loc[df.index]
        if team is not None:
            if not team_by_track:
                return empty
            mask = tids.map(lambda t: team_by_track.get(int(t)) == team)
            df = df.loc[mask.astype(bool)]
    if df.empty:
        return empty

    x = ((df["x1"].to_numpy(dtype=float) + df["x2"].to_numpy(dtype=float)) / 2.0) / float(width)
    y = df["y2"].to_numpy(dtype=float) / float(height)
    pts = np.column_stack([x, y])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return np.clip(pts, 0.0, 1.0)


def compute_heatmap(
    points: np.ndarray, bins: tuple[int, int] = (64, 40), sigma: float = 1.5
) -> np.ndarray:
    """Beregn en udglattet, normaliseret 2D-tæthed af punkter.

    Args:
        points: (N, 2) array med normaliserede (x, y) i [0, 1].
        bins: (bins_x, bins_y) antal felter.
        sigma: Standardafvigelse (i felter) for gaussisk udglatning; <=0 slår den fra.

    Returns:
        Array med shape (bins_y, bins_x). Summer til 1, eller nuller hvis ingen punkter.
    """
    bins_x, bins_y = int(bins[0]), int(bins[1])
    heat = np.zeros((bins_y, bins_x), dtype=np.float64)
    pts = np.asarray(points, dtype=float).reshape(-1, 2) if np.size(points) else np.zeros((0, 2))
    if pts.shape[0] == 0:
        return heat
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] == 0:
        return heat
    pts = np.clip(pts, 0.0, 1.0)
    hist, _, _ = np.histogram2d(
        pts[:, 1], pts[:, 0], bins=[bins_y, bins_x], range=[[0.0, 1.0], [0.0, 1.0]]
    )
    heat = hist.astype(np.float64)
    if sigma > 0:
        ksize = int(2 * round(3 * sigma) + 1)
        heat = cv2.GaussianBlur(
            heat, (ksize, ksize), sigmaX=float(sigma), sigmaY=float(sigma),
            borderType=cv2.BORDER_REPLICATE,
        )
    total = float(heat.sum())
    if total <= 0 or not np.isfinite(total):
        return np.zeros((bins_y, bins_x), dtype=np.float64)
    return heat / total


def render_heatmap(
    heat: np.ndarray,
    out_path: Path,
    background_bgr: np.ndarray | None = None,
    title: str = "",
) -> Path:
    """Gem en heatmap som PNG (matplotlib, Agg-backend).

    Args:
        heat: Array fra :func:`compute_heatmap` (bins_y, bins_x).
        out_path: Destination (.png). Mapper oprettes efter behov.
        background_bgr: Valgfrit videoframe (BGR) som baggrund.
        title: Titel over figuren.

    Returns:
        Stien til den skrevne PNG-fil.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heat = np.asarray(heat, dtype=float)

    if background_bgr is not None and background_bgr.ndim == 3:
        h, w = background_bgr.shape[:2]
        aspect = h / w if w else 0.5625
    else:
        aspect = heat.shape[0] / heat.shape[1] if heat.size else 0.5625

    fig_w = 8.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * aspect + 0.9))
    try:
        extent = (0.0, 1.0, 1.0, 0.0)
        if background_bgr is not None and background_bgr.ndim == 3:
            rgb = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb, extent=extent, aspect="auto")
            alpha = 0.6
        else:
            ax.set_facecolor("#1f3d1f")
            alpha = 1.0
        if heat.size and float(heat.max()) > 0:
            masked = np.ma.masked_where(heat <= heat.max() * 0.02, heat)
            img = ax.imshow(masked, extent=extent, cmap="inferno", alpha=alpha,
                            aspect="auto", interpolation="bilinear")
            cbar = fig.colorbar(img, ax=ax, fraction=0.035, pad=0.02)
            cbar.set_label("Andel af registrerede positioner")
        else:
            ax.text(0.5, 0.5, "Ingen registrerede positioner", ha="center", va="center",
                    color="white", fontsize=12, transform=ax.transAxes)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title)
        fig.text(0.5, 0.01, CALIBRATION_NOTE, ha="center", va="bottom", fontsize=9, color="#444444")
        fig.savefig(out_path, format="png", dpi=100, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path
