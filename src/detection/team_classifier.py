# Dele tilpasset fra AdnaneBJA/soccer-vision (AGPL-3.0): src/soccer_vision/teams/classifier.py
"""Farvebaseret holdklassifikation (forslag) ud fra trøjefarver.

Fremgangsmåde:
1. :func:`extract_jersey_color` tager median-Lab-farven af overkroppen i en
   spillerboks og maskerer græs (grønne pixels i HSV) ud.
2. :class:`TeamColorAccumulator` samler farver pr. track og giver en robust
   median pr. track.
3. :func:`classify_teams` kører deterministisk k-means (k=2) på track-farverne.
   Den største klynge foreslås som hjemmehold. Tracks langt fra begge
   holdcentroider (dommere, målmænd, fejl) markeres ``TEAM_OTHER``.

Resultatet er kun et *forslag* – brugeren kan bytte hold (:func:`swap_teams`)
eller rette enkelte tracks manuelt.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np

from src.core.types import TEAM_AWAY, TEAM_HOME, TEAM_OTHER, TEAM_UNKNOWN, TeamAssignment

logger = logging.getLogger(__name__)

METHOD_NAME = "kmeans_jersey_color_v1"

#: Lodret udsnit af boksen der bruges som "trøje" (andel af boksens højde).
TORSO_Y_RANGE: tuple[float, float] = (0.15, 0.50)
#: Vandret udsnit (midterste 60 %).
TORSO_X_RANGE: tuple[float, float] = (0.20, 0.80)
#: HSV-grænser (OpenCV: H 0–180) for græs.
GRASS_HUE_RANGE: tuple[int, int] = (30, 90)
GRASS_MIN_SATURATION: int = 50
GRASS_MIN_VALUE: int = 30
#: Lab-afstand inden for hvilken en grønlig pixel regnes som græs (lokalt estimat).
GRASS_LAB_DISTANCE: float = 35.0
#: Minimum antal grønlige pixels omkring boksen for at bruge lokalt græsestimat.
MIN_GRASS_RING_PIXELS: int = 30
#: Minimum antal ikke-græs-pixels for at farven regnes som pålidelig.
MIN_JERSEY_PIXELS: int = 12
#: Minimum antal tracks for at forsøge klassifikation.
MIN_TRACKS_FOR_CLASSIFICATION: int = 4
#: Nedre grænse for afstandsskala i Lab (8-bit skala), så identiske farver ikke giver skala 0.
MIN_SCALE_LAB: float = 6.0
#: Under denne centroidafstand (Lab) er holdene næppe skelnelige.
MIN_TEAM_SEPARATION_LAB: float = 12.0
#: Vægte for (L, a, b) ved klyngedannelse og afstande (L nedvægtes pga. lys/skygge).
LAB_WEIGHTS: np.ndarray = np.array([0.5, 1.0, 1.0], dtype=np.float32)
#: k=3 vælges kun hvis dens kompakthed er under denne andel af k=2's.
THREE_GROUP_RATIO: float = 0.4
_KMEANS_SEED: int = 12345


def _greenish(hsv: np.ndarray) -> np.ndarray:
    """Statisk HSV-maske for "grønlige" pixels (mulig græs)."""
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (
        (hue >= GRASS_HUE_RANGE[0]) & (hue <= GRASS_HUE_RANGE[1])
        & (sat >= GRASS_MIN_SATURATION) & (val >= GRASS_MIN_VALUE)
    )


def _estimate_local_grass_lab(
    image: np.ndarray, x1: float, y1: float, x2: float, y2: float
) -> np.ndarray | None:
    """Estimér græssets Lab-farve lige omkring spilleren (strimler til venstre/højre for boksen).

    Returns:
        Median-Lab af de grønlige pixels i strimlerne, eller None hvis der er for få.
    """
    h_img, w_img = image.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad = max(6.0, 0.5 * bw)
    ry0, ry1 = max(0, int(y1 + 0.1 * bh)), min(h_img, int(y2))
    strips = []
    for sx0, sx1 in ((x1 - pad, x1 - 1), (x2 + 1, x2 + pad)):
        a, b = max(0, int(sx0)), min(w_img, int(sx1))
        if b - a >= 1 and ry1 - ry0 >= 1:
            strips.append(image[ry0:ry1, a:b].reshape(-1, 3))
    if not strips:
        return None
    ring = np.ascontiguousarray(np.concatenate(strips, axis=0)).reshape(-1, 1, 3)
    if ring.dtype != np.uint8:
        ring = np.clip(ring, 0, 255).astype(np.uint8)
    green = _greenish(cv2.cvtColor(ring, cv2.COLOR_BGR2HSV)).reshape(-1)
    if int(green.sum()) < MIN_GRASS_RING_PIXELS:
        return None
    lab = cv2.cvtColor(ring, cv2.COLOR_BGR2LAB).reshape(-1, 3)[green].astype(np.float32)
    return np.median(lab, axis=0)


def _grass_mask(crop: np.ndarray, grass_lab: np.ndarray | None) -> np.ndarray:
    """Maske for græspixels i et udsnit.

    Med et lokalt græsestimat maskeres kun grønlige pixels tæt på græssets Lab-farve,
    så fx neongrønne/limegrønne trøjer (samme farvetone som græs, men meget lysere)
    bevares. Uden estimat bruges den statiske HSV-maske.
    """
    greenish = _greenish(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    if grass_lab is None:
        return greenish
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    near = np.linalg.norm(lab - grass_lab.reshape(1, 1, 3), axis=2) <= GRASS_LAB_DISTANCE
    return greenish & near


def extract_jersey_color(
    image: np.ndarray, bbox: tuple[float, float, float, float]
) -> np.ndarray | None:
    """Beregn median-trøjefarve (Lab) for en spillerboks.

    Græs maskeres ud: græssets farve estimeres lokalt fra strimler til venstre og højre
    for boksen, og kun grønlige pixels tæt på den farve fjernes (så limegrønne trøjer
    ikke forsvinder). Findes der intet lokalt græs, bruges en statisk HSV-grænse.

    Args:
        image: BGR-billede (H, W, 3), uint8 (hele framet, så omgivelserne kan bruges).
        bbox: (x1, y1, x2, y2) i pixels.

    Returns:
        Lab-farve som float32 array med shape (3,) (OpenCV 8-bit Lab-skala, 0–255),
        eller None hvis boksen er for lille / har for få ikke-græs-pixels.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not np.all(np.isfinite([x1, y1, x2, y2])):
        return None
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1 or bh <= 1:
        return None
    ty0 = int(round(y1 + TORSO_Y_RANGE[0] * bh))
    ty1 = int(round(y1 + TORSO_Y_RANGE[1] * bh))
    tx0 = int(round(x1 + TORSO_X_RANGE[0] * bw))
    tx1 = int(round(x1 + TORSO_X_RANGE[1] * bw))
    ty0, ty1 = max(0, ty0), min(h_img, ty1)
    tx0, tx1 = max(0, tx0), min(w_img, tx1)
    if ty1 - ty0 < 1 or tx1 - tx0 < 1:
        return None
    crop = np.ascontiguousarray(image[ty0:ty1, tx0:tx1])
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    grass = _grass_mask(crop, _estimate_local_grass_lab(image, x1, y1, x2, y2))
    pixels = crop[~grass]
    if pixels.shape[0] < MIN_JERSEY_PIXELS:
        return None
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab.astype(np.float32), axis=0).astype(np.float32)


class TeamColorAccumulator:
    """Samler trøjefarver pr. track over hele videoen."""

    def __init__(self) -> None:
        self._colors: dict[int, list[np.ndarray]] = defaultdict(list)

    def add(self, track_id: int, color: np.ndarray | None) -> None:
        """Tilføj en farveprøve (Lab, shape (3,)) for et track. None ignoreres."""
        if color is None:
            return
        arr = np.asarray(color, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 3 or not np.all(np.isfinite(arr)):
            return
        self._colors[int(track_id)].append(arr)

    def sample_counts(self) -> dict[int, int]:
        """Antal farveprøver pr. track."""
        return {tid: len(v) for tid, v in self._colors.items()}

    def track_colors(self, min_samples: int = 3) -> dict[int, np.ndarray]:
        """Median-farve pr. track med mindst ``min_samples`` prøver.

        Returns:
            track_id → Lab float32 shape (3,), sorteret efter track_id.
        """
        out: dict[int, np.ndarray] = {}
        for tid in sorted(self._colors):
            samples = self._colors[tid]
            if len(samples) >= max(1, min_samples):
                out[tid] = np.median(np.stack(samples), axis=0).astype(np.float32)
        return out

    def __len__(self) -> int:
        return len(self._colors)


def _lab_to_bgr(lab: np.ndarray) -> tuple[int, int, int]:
    """Konvertér én Lab-farve (8-bit skala) til BGR-tuple."""
    px = np.clip(np.round(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR).reshape(3)
    return int(b), int(g), int(r)


def _kmeans(data: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministisk k-means (cv2.kmeans med fast seed og k-means++-init).

    Returns:
        (labels shape (N,), centers shape (k,3), compactness = sum af kvadrerede afstande).
    """
    cv2.setRNGSeed(_KMEANS_SEED)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    compactness, labels, centers = cv2.kmeans(
        np.ascontiguousarray(data, dtype=np.float32), k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )
    return labels.reshape(-1).astype(int), centers.astype(np.float32), float(compactness)


def _unknown_assignment(track_ids: list[int], note: str) -> TeamAssignment:
    return TeamAssignment(
        track_team={tid: TEAM_UNKNOWN for tid in track_ids},
        track_confidence={tid: 0.0 for tid in track_ids},
        team_colors_bgr={},
        method=METHOD_NAME,
        notes=[note],
    )


def _order_clusters(sizes: np.ndarray, centers: np.ndarray) -> list[int]:
    """Klynge-indeks sorteret efter størrelse (faldende), ved lighed lysest (Lab L) først."""
    return sorted(range(len(sizes)), key=lambda k: (-int(sizes[k]), -float(centers[k, 0]), k))


def classify_teams(
    track_colors: dict[int, np.ndarray], outlier_factor: float = 2.5
) -> TeamAssignment:
    """Foreslå holdtilknytning ud fra track-farver.

    Algoritme (deterministisk):
      1. k-means (k=2) på Lab-farverne med nedvægtet lyshed (``LAB_WEIGHTS``);
         inputtet sorteres efter track_id. Alle afstande nedenfor er i dette rum.
      2. Meget små klynger (< 2 tracks eller < 15 % af tracks) betragtes som
         enkeltstående afvigere, og k-means køres igen uden dem (højst 3 gange).
      3. Tredje farvegruppe: i tv-billeder ses ofte en tredje gruppe (dommere,
         trænere, ledere ved sidelinjen). Hvis k=3 forklarer farverne markant bedre
         end k=2 (kompakthed < ``THREE_GROUP_RATIO`` × k=2), og den mindste af de
         tre klynger har mindst 10 % af sporene, bliver de to største klynger hold
         og den mindste ``TEAM_OTHER``.
      4. Afstandsskala pr. holdklynge = median afstand til centroiden (mindst
         ``MIN_SCALE_LAB`` og 10 % af centroidafstanden). Tracks med afstand til
         nærmeste holdcentroide > ``outlier_factor`` × skala → ``TEAM_OTHER``.
      5. Holdklyngen med flest tracks → ``TEAM_HOME`` (ved lighed: lysest først).

    Confidence for holdtracks er ``(d_anden - d_egen) / (d_anden + d_egen)``
    (0 = midt imellem, 1 = på centroiden). For ``TEAM_OTHER`` angiver den, hvor
    tydeligt tracket ligger uden for holdklyngerne.

    Args:
        track_colors: track_id → Lab-farve (shape (3,)).
        outlier_factor: Hvor mange skala-enheder en track må ligge fra centroiden.

    Returns:
        :class:`TeamAssignment`.
    """
    track_ids = sorted(int(t) for t in track_colors)
    if len(track_ids) < MIN_TRACKS_FOR_CLASSIFICATION:
        return _unknown_assignment(
            track_ids,
            f"For få spillerspor med farvedata ({len(track_ids)} < {MIN_TRACKS_FOR_CLASSIFICATION}) "
            "til at foreslå hold. Holdtilknytning skal angives manuelt.",
        )
    lab_data = np.stack([np.asarray(track_colors[t], dtype=np.float32).reshape(3) for t in track_ids])
    # Klyngedannelse i vægtet Lab: lysheden (L) nedvægtes, da den varierer meget med
    # skygge/sol, mens farvetonen (a, b) bedre adskiller trøjer.
    data = lab_data * LAB_WEIGHTS
    n = len(track_ids)
    notes: list[str] = []

    # 1-2. Fjern meget små klynger (enkelte afvigere) og kør k-means igen.
    active = np.ones(n, dtype=bool)
    for _ in range(3):
        idx = np.flatnonzero(active)
        if idx.size < MIN_TRACKS_FOR_CLASSIFICATION:
            break
        labels, _, _ = _kmeans(data[idx], 2)
        sizes = np.bincount(labels, minlength=2)
        min_size = max(2, int(np.ceil(0.15 * idx.size)))
        small = [k for k in range(2) if sizes[k] < min_size]
        if not small:
            break
        for k in small:
            active[idx[labels == k]] = False

    idx = np.flatnonzero(active)
    if idx.size < MIN_TRACKS_FOR_CLASSIFICATION:
        return _unknown_assignment(
            track_ids,
            "Trøjefarverne kunne ikke deles i to tydelige hold (for mange afvigende spor). "
            "Holdtilknytning skal angives manuelt.",
        )
    labels2, centers2, compact2 = _kmeans(data[idx], 2)
    sizes2 = np.bincount(labels2, minlength=2)
    order = _order_clusters(sizes2, centers2)
    team_centers = centers2[order]                       # [home, away]
    member_team = np.full(n, -1, dtype=int)             # 0=home, 1=away, 2=tredje gruppe, -1=ingen
    for rank, k in enumerate(order):
        member_team[idx[labels2 == k]] = rank

    # 3. Tredje farvegruppe (dommere/ledere ved sidelinjen)?
    third_group = False
    if idx.size >= 2 * MIN_TRACKS_FOR_CLASSIFICATION and compact2 > 0:
        labels3, centers3, compact3 = _kmeans(data[idx], 3)
        sizes3 = np.bincount(labels3, minlength=3)
        order3 = _order_clusters(sizes3, centers3)
        min3 = max(2, int(np.ceil(0.10 * idx.size)))
        third = order3[2]
        third_sep = min(
            float(np.linalg.norm(centers3[third] - centers3[order3[0]])),
            float(np.linalg.norm(centers3[third] - centers3[order3[1]])),
        )
        if (
            compact3 < THREE_GROUP_RATIO * compact2
            and int(sizes3[third]) >= min3
            and third_sep >= MIN_TEAM_SEPARATION_LAB
        ):
            third_group = True
            team_centers = centers3[order3[:2]]
            for rank, k in enumerate(order3):
                member_team[idx[labels3 == k]] = rank
            notes.append(
                f"En tredje farvegruppe ({int(sizes3[third])} spor, fx dommere, trænere eller "
                "personer ved sidelinjen) er markeret som 'andet'."
            )

    separation = float(np.linalg.norm(team_centers[0] - team_centers[1]))
    if separation < MIN_TEAM_SEPARATION_LAB:
        notes.append(
            "De to farveklynger ligger meget tæt (holdfarverne ligner hinanden); "
            "holdforslaget er usikkert og bør kontrolleres manuelt."
        )

    # 4. Outliers ud fra afstand til holdcentroiderne.
    dists = np.linalg.norm(data[:, None, :] - team_centers[None, :, :], axis=2)  # (n,2)
    nearest = np.argmin(dists, axis=1)
    scales = np.zeros(2, dtype=np.float32)
    for k in range(2):
        member_d = dists[member_team == k, k]
        med = float(np.median(member_d)) if member_d.size else 0.0
        scales[k] = max(med, MIN_SCALE_LAB, 0.10 * separation)

    team_label = (TEAM_HOME, TEAM_AWAY)
    track_team: dict[int, str] = {}
    track_conf: dict[int, float] = {}
    n_other = 0
    for i, tid in enumerate(track_ids):
        k = int(nearest[i])
        d_own, d_other = float(dists[i, k]), float(dists[i, 1 - k])
        threshold = outlier_factor * float(scales[k])
        if member_team[i] == 2:
            track_team[tid] = TEAM_OTHER
            track_conf[tid] = float(np.clip(d_own / (threshold + 1e-6), 0.0, 1.0))
        elif d_own > threshold:
            track_team[tid] = TEAM_OTHER
            track_conf[tid] = float(np.clip((d_own - threshold) / threshold + 0.5, 0.0, 1.0))
            n_other += 1
        else:
            track_team[tid] = team_label[k]
            track_conf[tid] = float(np.clip((d_other - d_own) / (d_other + d_own + 1e-6), 0.0, 1.0))

    if n_other:
        notes.append(
            f"{n_other} spor afviger tydeligt fra begge holdfarver og er markeret som 'andet' "
            "(fx dommer, målmand eller personer uden for banen) – kontrollér dem manuelt."
        )
    notes.append(
        "Hjemmehold er foreslået som den største farveklynge – det er kun et forslag; byt holdene, "
        "hvis det er forkert."
    )
    colors: dict[str, tuple[int, int, int]] = {}
    for k, team in enumerate(team_label):
        members = [i for i, tid in enumerate(track_ids) if track_team[tid] == team]
        # Holdfarve = median af holdets tracks (outliers indgår ikke).
        center = np.median(lab_data[members], axis=0) if members else team_centers[k] / LAB_WEIGHTS
        colors[team] = _lab_to_bgr(center)
    n_other_total = sum(v == TEAM_OTHER for v in track_team.values())
    logger.info(
        "Holdklassifikation: %d hjemme, %d ude, %d andet (centroidafstand %.1f Lab, tredje gruppe=%s)",
        sum(v == TEAM_HOME for v in track_team.values()),
        sum(v == TEAM_AWAY for v in track_team.values()),
        n_other_total, separation, third_group,
    )
    return TeamAssignment(
        track_team=track_team,
        track_confidence=track_conf,
        team_colors_bgr=colors,
        method=METHOD_NAME,
        notes=notes,
    )


def swap_teams(assignment: TeamAssignment) -> TeamAssignment:
    """Returnér en kopi hvor hjemme- og udehold er byttet (inkl. holdfarver)."""
    swap = {TEAM_HOME: TEAM_AWAY, TEAM_AWAY: TEAM_HOME}
    track_team = {tid: swap.get(team, team) for tid, team in assignment.track_team.items()}
    colors = {swap.get(team, team): c for team, c in assignment.team_colors_bgr.items()}
    return replace(
        assignment,
        track_team=track_team,
        track_confidence=dict(assignment.track_confidence),
        team_colors_bgr=colors,
        notes=list(assignment.notes) + ["Hjemme- og udehold er byttet manuelt."],
    )
