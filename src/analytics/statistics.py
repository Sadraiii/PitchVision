"""Niveau 1-statistik ud fra detektioner og tracks.

Grundprincip: ingen opfundne tal. Hver måling returneres som en
:class:`~src.core.types.StatResult` med metode, kategori (observeret/beregnet/
fortolkning), kvalitet og en dansk note. Kan noget ikke beregnes pålideligt, er
``value=None`` og ``quality=INSUFFICIENT``.

Vigtige forbehold, som gentages i noterne:

* Positioner er **billedkoordinater** (normaliseret 0–1). Der er ingen kalibrering
  til banen, og kameraet kan panorere/zoome – "venstre tredjedel" betyder venstre
  del af *billedet*, ikke af banen.
* "Synlig tid" for et track er den tid, en person var detekteret og fulgt i
  billedet – **ikke spilletid**.
* "Spillere" er COCO-klassen *person*; dommere, målmænd, trænere og tilskuere
  kan indgå.

Kvalitetsheuristikker (konservative)
-----------------------------------
* Færre end :data:`MIN_FRAMES_RELIABLE` (25) analyserede frames → højst *usikker*
  for alle målinger.
* Mindre end 50 % af frames med mindst én spiller → højst *usikker* for alle
  målinger.
* Bolden detekteret i < 20 % af frames → boldafhængige gennemsnit får
  ``value=None`` og *utilstraekkelig*. Selve detektionsandelen er observeret data
  og rapporteres stadig.
* Holdbaserede målinger kræver holdtildeling og mindst 2 tracks pr. hold
  (hjemme og ude); ellers ``value=None``/*utilstraekkelig*. Holdtildelingen er et
  farvebaseret forslag, så holdmålinger er højst *usikker* når den gennemsnitlige
  holdconfidence er < 0,5.
* Track-fragmentering (tracks pr. maksimalt samtidigt synlige personer) > 3 →
  note om sandsynlige ID-skift og track-baserede målinger nedgraderes til *usikker*.
* Billedpositioner er altid højst *usikker* (ukalibreret, bevægeligt kamera), og
  *utilstraekkelig* ved færre end :data:`MIN_POSITIONS` (25) positioner.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.core.types import (
    CLASS_BALL,
    CLASS_PLAYER,
    TEAM_AWAY,
    TEAM_HOME,
    TEAM_OTHER,
    TEAM_UNKNOWN,
    DataCategory,
    DataQuality,
    StatResult,
    VideoMetadata,
)

MIN_FRAMES_RELIABLE = 25
MIN_PLAYER_FRAME_SHARE = 0.5
MIN_BALL_SHARE = 0.20
MIN_TRACKS_PER_TEAM = 2
FRAGMENTATION_WARN = 3.0
MIN_POSITIONS = 25
MIN_TEAM_CONFIDENCE = 0.5
INTERPRETATION_MIN_DIFF_PCT = 10.0

IMAGE_COORD_NOTE = (
    "Billedkoordinater (0–1) – ikke kalibreret til banen; kameraet kan panorere og zoome, "
    "så positionen afspejler også kameraets retning."
)
PERSON_NOTE = "Detektionen 'spiller' er COCO-klassen person og kan omfatte dommere og målmænd."

_QUALITY_ORDER = {DataQuality.GOOD: 0, DataQuality.UNCERTAIN: 1, DataQuality.INSUFFICIENT: 2}

TEAM_LABELS_DA: dict[str, str] = {
    TEAM_HOME: "hjemmehold (forslag)",
    TEAM_AWAY: "udehold (forslag)",
    TEAM_OTHER: "andet (dommer/målmand/outlier)",
    TEAM_UNKNOWN: "ukendt hold",
}

STATS_DF_COLUMNS = ["Måling", "Værdi", "Enhed", "Hold", "Niveau", "Kategori", "Kvalitet", "Metode", "Note"]


# --------------------------------------------------------------------------- helpers


def worst_quality(*qualities: DataQuality) -> DataQuality:
    """Returnér den dårligste af flere kvaliteter."""
    if not qualities:
        return DataQuality.GOOD
    return max(qualities, key=lambda q: _QUALITY_ORDER[DataQuality(q)])


def _join_notes(*notes: str) -> str:
    return " ".join(n.strip() for n in notes if n and n.strip())


def _round(value: float | None, ndigits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _frame_step(video_fps: float, sample_fps: float | None) -> int:
    """Frame-skridt som i frame_extractor (lokal kopi for at undgå afhængighed)."""
    try:
        from src.video.frame_extractor import compute_frame_step  # type: ignore

        return max(1, int(compute_frame_step(video_fps, sample_fps)))
    except Exception:  # noqa: BLE001 – modulet findes måske ikke endnu
        if not sample_fps or sample_fps <= 0 or not video_fps or video_fps <= 0:
            return 1
        return max(1, int(round(float(video_fps) / float(sample_fps))))


def _empty_detections() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame_index": pd.Series(dtype="int64"),
            "timestamp_s": pd.Series(dtype="float64"),
            "class_name": pd.Series(dtype="object"),
            "confidence": pd.Series(dtype="float64"),
            "x1": pd.Series(dtype="float64"),
            "y1": pd.Series(dtype="float64"),
            "x2": pd.Series(dtype="float64"),
            "y2": pd.Series(dtype="float64"),
            "track_id": pd.Series(dtype="float64"),
        }
    )


def _normalize_detections(detections_df: pd.DataFrame | None) -> pd.DataFrame:
    """Returnér en kopi med de forventede kolonner (manglende kolonner tilføjes som NaN)."""
    if detections_df is None or detections_df.empty:
        return _empty_detections()
    df = detections_df.copy()
    for col in _empty_detections().columns:
        if col not in df.columns:
            df[col] = np.nan
    return df


def team_by_track_from_tracks(tracks_df: pd.DataFrame | None) -> dict[int, str]:
    """Byg mapping track_id → hold ud fra tracks_df (rækker uden hold udelades)."""
    if tracks_df is None or tracks_df.empty or not {"track_id", "team"}.issubset(tracks_df.columns):
        return {}
    out: dict[int, str] = {}
    for tid, team in zip(tracks_df["track_id"], tracks_df["team"]):
        if pd.isna(tid) or team is None or (isinstance(team, float) and math.isnan(team)):
            continue
        team_s = str(team).strip()
        if team_s:
            out[int(tid)] = team_s
    return out


def _stat(
    key: str,
    label: str,
    value: Any,
    unit: str,
    category: DataCategory,
    method: str,
    quality: DataQuality,
    note: str = "",
    team: str | None = None,
) -> StatResult:
    if value is None:
        quality = DataQuality.INSUFFICIENT
    return StatResult(
        key=key, label=label, value=value, unit=unit, level=1, category=category,
        method=method, quality=quality, note=note, team=team,
    )


# --------------------------------------------------------------------------- public helpers


def track_summary(detections_df: pd.DataFrame) -> pd.DataFrame:
    """Opsummér tracks ud fra detektioner med track-ID.

    ``duration_s = last_s - first_s`` er *synlig tid* i analysen (spænd mellem
    første og sidste detektion), ikke spilletid. Huller i tracket tælles med.

    Returns:
        DataFrame med kolonnerne ``track_id, first_s, last_s, duration_s,
        n_detections, mean_conf`` sorteret efter track_id (tom hvis ingen tracks).
    """
    cols = ["track_id", "first_s", "last_s", "duration_s", "n_detections", "mean_conf"]
    df = _normalize_detections(detections_df)
    df = df.loc[df["track_id"].notna()]
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c in ("track_id", "n_detections") else "float64")
                             for c in cols})
    df = df.assign(track_id=df["track_id"].astype("int64"))
    g = df.groupby("track_id", sort=True)
    out = pd.DataFrame(
        {
            "first_s": g["timestamp_s"].min().astype(float),
            "last_s": g["timestamp_s"].max().astype(float),
            "n_detections": g.size().astype("int64"),
            "mean_conf": g["confidence"].mean().astype(float),
        }
    ).reset_index()
    out = out.assign(duration_s=out["last_s"] - out["first_s"])
    return out[cols].reset_index(drop=True)


def timeseries_players_per_team(
    detections_df: pd.DataFrame, team_by_track: dict[int, str] | None
) -> pd.DataFrame:
    """Antal detekterede spillere pr. hold pr. analyseret frame (til grafer).

    Spillerdetektioner uden track-ID eller uden holdtildeling tælles som
    ``TEAM_UNKNOWN``. Frames uden spillerdetektioner findes ikke i detektionsdata
    og indgår derfor ikke i tidsserien.

    Returns:
        DataFrame i langt format med kolonnerne ``timestamp_s, team, n_players``
        (ét række pr. frame × hold; 0 når holdet ikke var synligt i framet).
    """
    df = _normalize_detections(detections_df)
    df = df.loc[df["class_name"] == CLASS_PLAYER]
    if df.empty:
        return pd.DataFrame({"timestamp_s": pd.Series(dtype="float64"),
                             "team": pd.Series(dtype="object"),
                             "n_players": pd.Series(dtype="int64")})
    mapping = team_by_track or {}
    teams = df["track_id"].map(lambda t: mapping.get(int(t), TEAM_UNKNOWN) if pd.notna(t) else TEAM_UNKNOWN)
    df = df.assign(team=teams.astype(object))
    counts = df.groupby(["timestamp_s", "team"]).size().unstack(fill_value=0)
    for t in sorted(set(mapping.values())):
        if t not in counts.columns:
            counts[t] = 0
    counts = counts.sort_index()
    out = counts.reset_index().melt(id_vars="timestamp_s", var_name="team", value_name="n_players")
    out = out.assign(n_players=out["n_players"].astype("int64"), team=out["team"].astype(object))
    return out.sort_values(["timestamp_s", "team"]).reset_index(drop=True)


# --------------------------------------------------------------------------- main


def compute_level1_statistics(
    detections_df: pd.DataFrame,
    tracks_df: pd.DataFrame | None,
    video_meta: VideoMetadata,
    sample_fps: float,
    min_track_seconds: float = 1.0,
) -> list[StatResult]:
    """Beregn niveau 1-statistik (se modulets docstring for kvalitetsheuristikker).

    Antal analyserede frames estimeres som ``ceil(frame_count / frame_step)`` ud fra
    videoens metadata og ``sample_fps`` (frames uden detektioner gemmes ikke), dog
    mindst antallet af frames med detektioner.

    Nøgler (stabile): ``analysed_frames``, ``frames_with_players_pct``,
    ``players_per_frame_mean``, ``players_per_frame_median``, ``players_per_frame_max``,
    ``tracks_total``, ``tracks_min_duration``, ``track_duration_median_s``,
    ``max_simultaneous_tracks``, ``track_fragmentation_ratio``, ``ball_detected_pct``,
    ``ball_confidence_mean``, ``team_tracks_<hold>`` (home/away/other/unknown),
    ``players_per_frame_mean_<home|away>``, ``position_mean_x_<scope>``,
    ``position_mean_y_<scope>``, ``third_left_pct_<scope>``, ``third_middle_pct_<scope>``,
    ``third_right_pct_<scope>`` hvor scope ∈ {all, home, away}.

    Args:
        detections_df: Detektioner (``frame_index, timestamp_s, class_name, confidence,
            x1, y1, x2, y2, track_id``).
        tracks_df: Tracks (``track_id, first_s, last_s, n_detections, team, team_confidence``)
            eller None.
        video_meta: Videoens metadata (bruges til bredde/højde og frameantal).
        sample_fps: Analyserede frames pr. sekund.
        min_track_seconds: Mindste synlige tid for at et track tælles som "stabilt".

    Returns:
        Liste af StatResult (niveau 1).
    """
    df = _normalize_detections(detections_df)
    stats: list[StatResult] = []
    O, C = DataCategory.OBSERVED, DataCategory.COMPUTED
    G, U, I = DataQuality.GOOD, DataQuality.UNCERTAIN, DataQuality.INSUFFICIENT

    players = df.loc[df["class_name"] == CLASS_PLAYER]
    balls = df.loc[df["class_name"] == CLASS_BALL]

    # ---------------- frames
    n_obs_frames = int(df["frame_index"].nunique()) if not df.empty else 0
    step = _frame_step(video_meta.fps, sample_fps)
    expected = int(math.ceil(video_meta.frame_count / step)) if video_meta.frame_count > 0 else 0
    n_frames = max(n_obs_frames, expected)

    frames_method = ("ceil(frame_count / frame_step) fra videometadata og sample_fps; "
                     "mindst antal frames med detektioner")
    stats.append(_stat(
        "analysed_frames", "Analyserede frames", n_frames if n_frames > 0 else None, "frames", O,
        frames_method, G if n_frames >= MIN_FRAMES_RELIABLE else U,
        _join_notes(
            f"Hvert {step}. frame analyseres (ca. {sample_fps:g} pr. sekund)." if sample_fps else "",
            "Frames uden detektioner gemmes ikke, så tallet er beregnet ud fra videolængden.",
            f"Under {MIN_FRAMES_RELIABLE} frames: alle målinger er usikre." if 0 < n_frames < MIN_FRAMES_RELIABLE else "",
            "Ingen frames analyseret." if n_frames == 0 else "",
        ),
    ))

    if n_frames == 0:
        global_q = I
    else:
        global_q = G if n_frames >= MIN_FRAMES_RELIABLE else U

    # ---------------- players per frame
    counts = players.groupby("frame_index").size() if not players.empty else pd.Series(dtype="int64")
    n_frames_with_players = int(len(counts))
    if n_frames > 0:
        zeros = np.zeros(max(n_frames - n_frames_with_players, 0), dtype=float)
        per_frame = np.concatenate([counts.to_numpy(dtype=float), zeros])
        player_share = n_frames_with_players / n_frames
    else:
        per_frame = np.zeros(0, dtype=float)
        player_share = None
    if player_share is not None and player_share < MIN_PLAYER_FRAME_SHARE:
        global_q = worst_quality(global_q, U)

    low_share_note = ("Under 50 % af frames har spillerdetektioner – alle målinger er usikre."
                      if player_share is not None and player_share < MIN_PLAYER_FRAME_SHARE else "")
    stats.append(_stat(
        "frames_with_players_pct", "Andel frames med mindst én spiller",
        _round(player_share * 100.0, 1) if player_share is not None else None, "%", O,
        "antal frames med ≥1 spillerdetektion / analyserede frames",
        global_q, _join_notes(low_share_note, PERSON_NOTE),
    ))

    have_players = n_frames_with_players > 0
    pf_note = _join_notes(
        "Tæller detekterede personer i billedet, ikke antal spillere på banen.", PERSON_NOTE,
        "" if have_players else "Ingen spillerdetektioner – kan ikke beregnes.",
    )
    stats.append(_stat(
        "players_per_frame_mean", "Detekterede spillere pr. frame (gennemsnit)",
        _round(per_frame.mean()) if have_players else None, "spillere", C,
        "gennemsnit af antal spillerdetektioner pr. analyseret frame (frames uden detektioner = 0)",
        global_q, pf_note,
    ))
    stats.append(_stat(
        "players_per_frame_median", "Detekterede spillere pr. frame (median)",
        _round(float(np.median(per_frame))) if have_players else None, "spillere", C,
        "median af antal spillerdetektioner pr. analyseret frame (frames uden detektioner = 0)",
        global_q, pf_note,
    ))
    stats.append(_stat(
        "players_per_frame_max", "Detekterede spillere pr. frame (max)",
        int(per_frame.max()) if have_players else None, "spillere", O,
        "maksimalt antal spillerdetektioner i ét frame", global_q, pf_note,
    ))

    # ---------------- tracks
    tsum = track_summary(players)
    n_tracks = int(len(tsum))
    tracked = players.loc[players["track_id"].notna()]
    max_simul = int(tracked.groupby("frame_index")["track_id"].nunique().max()) if not tracked.empty else 0
    frag = (n_tracks / max_simul) if max_simul > 0 else None
    fragmented = frag is not None and frag > FRAGMENTATION_WARN
    frag_note = ("Mange tracks i forhold til samtidigt synlige personer tyder på ID-skift "
                 "(samme person får flere track-ID'er); track-tal er derfor usikre." if fragmented else "")
    track_q = worst_quality(global_q, U) if fragmented else global_q

    stats.append(_stat(
        "tracks_total", "Antal tracks i alt", n_tracks if n_tracks > 0 else None, "tracks", O,
        "antal unikke track-ID'er blandt spillerdetektioner", track_q,
        _join_notes("Et track er ikke det samme som en spiller; en person kan få flere ID'er.", frag_note,
                    "" if n_tracks else "Ingen tracks."),
    ))
    n_stable = int((tsum["duration_s"] >= float(min_track_seconds)).sum()) if n_tracks else None
    stats.append(_stat(
        "tracks_min_duration", f"Tracks synlige ≥ {min_track_seconds:g} s", n_stable, "tracks", C,
        f"antal tracks med synlig tid (sidste - første detektion) ≥ {min_track_seconds:g} s", track_q,
        _join_notes("Korte tracks er ofte støj eller ID-skift.", frag_note),
    ))
    stats.append(_stat(
        "track_duration_median_s", "Median synlig tid pr. track",
        _round(float(tsum["duration_s"].median())) if n_tracks else None, "s", C,
        "median af (sidste - første detektionstidspunkt) pr. track", track_q,
        _join_notes("Synlig tid i billedet – IKKE spilletid.", frag_note),
    ))
    stats.append(_stat(
        "max_simultaneous_tracks", "Maks. samtidigt synlige tracks", max_simul if max_simul > 0 else None,
        "tracks", O, "maksimalt antal forskellige track-ID'er i ét frame", global_q, PERSON_NOTE,
    ))
    stats.append(_stat(
        "track_fragmentation_ratio", "Track-fragmentering", _round(frag), "tracks pr. samtidig person", C,
        "antal tracks / maks. samtidigt synlige tracks", track_q,
        _join_notes(
            f"Over {FRAGMENTATION_WARN:g} indikerer hyppige ID-skift." if not fragmented else frag_note,
            "Høj værdi kan også skyldes udskiftninger eller at kameraet viser forskellige dele af banen.",
        ),
    ))

    # ---------------- ball
    n_ball_frames = int(balls["frame_index"].nunique()) if not balls.empty else 0
    ball_share = (n_ball_frames / n_frames) if n_frames > 0 else None
    ball_ok = ball_share is not None and ball_share >= MIN_BALL_SHARE
    stats.append(_stat(
        "ball_detected_pct", "Andel frames med bold detekteret",
        _round(ball_share * 100.0, 1) if ball_share is not None else None, "%", O,
        "antal frames med ≥1 bolddetektion / analyserede frames", global_q,
        _join_notes(
            "Bolden er lille og detekteres ofte ikke; lav andel betyder ikke at bolden var ude af spil.",
            f"Under {MIN_BALL_SHARE * 100:.0f} %: boldbaserede målinger beregnes ikke." if not ball_ok else "",
        ),
    ))
    stats.append(_stat(
        "ball_confidence_mean", "Gennemsnitlig boldconfidence",
        _round(float(balls["confidence"].mean()), 3) if ball_ok and not balls.empty else None, "", C,
        "gennemsnit af modellens confidence for bolddetektioner",
        global_q if ball_ok else I,
        "Modellens sikkerhed, ikke en sandsynlighed for korrekt detektion." if ball_ok
        else f"Bolden er detekteret i under {MIN_BALL_SHARE * 100:.0f} % af frames – for lidt data.",
    ))

    # ---------------- teams
    team_by_track = team_by_track_from_tracks(tracks_df)
    tracks_by_team: dict[str, int] = {}
    for team in team_by_track.values():
        tracks_by_team[team] = tracks_by_team.get(team, 0) + 1
    teams_ok = (tracks_by_team.get(TEAM_HOME, 0) >= MIN_TRACKS_PER_TEAM
                and tracks_by_team.get(TEAM_AWAY, 0) >= MIN_TRACKS_PER_TEAM)
    team_q = global_q
    team_conf_note = ""
    if tracks_df is not None and not tracks_df.empty and "team_confidence" in tracks_df.columns:
        conf = pd.to_numeric(tracks_df["team_confidence"], errors="coerce").dropna()
        if not conf.empty and float(conf.mean()) < MIN_TEAM_CONFIDENCE:
            team_q = worst_quality(team_q, U)
            team_conf_note = f"Lav gennemsnitlig holdconfidence ({float(conf.mean()):.2f})."
    team_reason = ("" if teams_ok else
                   f"Kræver holdtildeling med mindst {MIN_TRACKS_PER_TEAM} tracks pr. hold (hjemme og ude).")
    team_note_base = "Holdtildelingen er et farvebaseret forslag og kan være rettet manuelt."

    for team in (TEAM_HOME, TEAM_AWAY, TEAM_OTHER, TEAM_UNKNOWN):
        n = tracks_by_team.get(team, 0)
        if team in (TEAM_HOME, TEAM_AWAY) or n > 0:
            stats.append(_stat(
                f"team_tracks_{team}", f"Tracks tildelt {TEAM_LABELS_DA[team]}",
                n if team_by_track else None, "tracks", C,
                "antal tracks med denne holdtildeling", team_q if team_by_track else I,
                _join_notes(team_note_base, team_conf_note,
                            "" if team_by_track else "Ingen holdtildeling."),
                team=team,
            ))

    tracked_team = tracked.assign(
        team=tracked["track_id"].map(lambda t: team_by_track.get(int(t), TEAM_UNKNOWN)).astype(object)
    ) if not tracked.empty else tracked.assign(team=pd.Series(dtype="object"))

    for team in (TEAM_HOME, TEAM_AWAY):
        value = None
        if teams_ok and n_frames > 0:
            n_team_dets = int((tracked_team["team"] == team).sum())
            value = _round(n_team_dets / n_frames)
        stats.append(_stat(
            f"players_per_frame_mean_{team}",
            f"Detekterede spillere pr. frame – {TEAM_LABELS_DA[team]}",
            value, "spillere", C,
            "antal spillerdetektioner med holdets tracks / analyserede frames",
            team_q, _join_notes("Synlighed i billedet, ikke antal spillere på banen.",
                                team_note_base, team_conf_note, team_reason),
            team=team,
        ))

    # ---------------- positions (image coordinates)
    W, H = float(video_meta.width or 0), float(video_meta.height or 0)
    scopes: list[tuple[str, str | None, pd.DataFrame, str]] = [("all", None, players, "")]
    for team in (TEAM_HOME, TEAM_AWAY):
        sub = tracked_team.loc[tracked_team["team"] == team] if teams_ok else tracked_team.iloc[0:0]
        scopes.append((team, team, sub, team_reason))

    for scope, team, sub, reason in scopes:
        label_sfx = "alle spillere" if team is None else TEAM_LABELS_DA[team]
        pts = None
        if W > 0 and H > 0 and not sub.empty:
            x = ((sub["x1"].to_numpy(dtype=float) + sub["x2"].to_numpy(dtype=float)) / 2.0) / W
            y = sub["y2"].to_numpy(dtype=float) / H
            ok = np.isfinite(x) & np.isfinite(y)
            pts = np.column_stack([np.clip(x[ok], 0, 1), np.clip(y[ok], 0, 1)])
        n_pts = 0 if pts is None else int(pts.shape[0])
        enough = n_pts >= MIN_POSITIONS and (team is None or teams_ok)
        pos_q = worst_quality(global_q, U, team_q if team else G) if enough else I
        missing = "" if enough else (reason or f"For få positioner ({n_pts} < {MIN_POSITIONS}).")
        base_note = _join_notes(IMAGE_COORD_NOTE, f"Baseret på {n_pts} fodpunkter.", missing)
        mx = _round(float(pts[:, 0].mean()), 3) if enough else None
        my = _round(float(pts[:, 1].mean()), 3) if enough else None
        stats.append(_stat(
            f"position_mean_x_{scope}", f"Gns. vandret billedposition – {label_sfx}", mx, "andel af bredde", C,
            "gennemsnit af fodpunktets x (bundmidt af boks) / billedbredde", pos_q,
            _join_notes(base_note, "0 = venstre kant, 1 = højre kant."), team=team,
        ))
        stats.append(_stat(
            f"position_mean_y_{scope}", f"Gns. lodret billedposition – {label_sfx}", my, "andel af højde", C,
            "gennemsnit af fodpunktets y (bund af boks) / billedhøjde", pos_q,
            _join_notes(base_note, "0 = øverste kant, 1 = nederste kant."), team=team,
        ))
        for name, lo, hi, da in (("left", 0.0, 1 / 3, "venstre"), ("middle", 1 / 3, 2 / 3, "midterste"),
                                 ("right", 2 / 3, 1.01, "højre")):
            val = None
            if enough:
                xs = pts[:, 0]
                val = _round(float(((xs >= lo) & (xs < hi)).mean() * 100.0), 1)
            stats.append(_stat(
                f"third_{name}_pct_{scope}", f"Andel positioner i {da} tredjedel af billedet – {label_sfx}",
                val, "%", C, f"andel fodpunkter med x i [{lo:.2f}; {min(hi, 1.0):.2f}) af billedbredden",
                pos_q, base_note, team=team,
            ))

    return stats


# --------------------------------------------------------------------------- interpretations


def _index(stats: Iterable[StatResult]) -> dict[str, StatResult]:
    return {s.key: s for s in stats}


def _usable(s: StatResult | None) -> bool:
    return (s is not None and s.value is not None and not isinstance(s.value, str)
            and DataQuality(s.quality) != DataQuality.INSUFFICIENT)


def _pct(v: float) -> str:
    return f"{float(v):.0f} %"


def _num(v: float) -> str:
    """Ét decimal med dansk decimalkomma."""
    return f"{float(v):.1f}".replace(".", ",")


def derive_interpretations(stats: list[StatResult]) -> list[StatResult]:
    """Lav forsigtige, regelbaserede danske fortolkninger (kategori *fortolkning*).

    Der laves kun en sætning, når de underliggende målinger findes og ikke er
    *utilstraekkelig*. Kvaliteten er den dårligste af kildernes. Sætningerne
    beskriver registrerede data og fastslår aldrig taktik.

    Regler:
    * Tredjedele (pr. scope all/home/away): forskel mellem venstre og højre
      ≥ 10 procentpoint → "oftere i venstre/højre tredjedel"; ellers "nogenlunde
      ligeligt fordelt".
    * Spillere pr. frame hjemme vs. ude: forskel ≥ 1 → hvilket hold oftere var synligt.
    * Bold detekteret i < 20 % → advarsel om boldmålinger.
    * Track-fragmentering > 3 → advarsel om ID-skift.
    """
    idx = _index(stats)
    out: list[StatResult] = []
    I_ = DataCategory.INTERPRETATION
    scope_subject = {
        "all": ("Alle registrerede spilleres", None),
        TEAM_HOME: ("Hjemmeholdets (forslag)", TEAM_HOME),
        TEAM_AWAY: ("Udeholdets (forslag)", TEAM_AWAY),
    }
    for scope, (subject, team) in scope_subject.items():
        left, mid, right = (idx.get(f"third_{n}_pct_{scope}") for n in ("left", "middle", "right"))
        if not (_usable(left) and _usable(right)):
            continue
        q = worst_quality(left.quality, right.quality, DataQuality.UNCERTAIN)
        lv, rv = float(left.value), float(right.value)
        if abs(lv - rv) >= INTERPRETATION_MIN_DIFF_PCT:
            if lv > rv:
                text = (f"{subject} registrerede positioner (i billedet) var oftere i venstre tredjedel "
                        f"({_pct(lv)}) end i højre ({_pct(rv)}).")
            else:
                text = (f"{subject} registrerede positioner (i billedet) var oftere i højre tredjedel "
                        f"({_pct(rv)}) end i venstre ({_pct(lv)}).")
        else:
            mv = f", midten {_pct(float(mid.value))}" if _usable(mid) else ""
            text = (f"{subject} registrerede positioner (i billedet) var nogenlunde ligeligt fordelt "
                    f"mellem venstre ({_pct(lv)}) og højre tredjedel ({_pct(rv)}){mv}.")
        out.append(StatResult(
            key=f"interp_thirds_{scope}", label="Fordeling i billedet", value=text, unit="", level=1,
            category=I_, method="regel: forskel mellem venstre og højre tredjedel ≥ 10 procentpoint",
            quality=q, note=_join_notes(IMAGE_COORD_NOTE, "Siger intet sikkert om taktik eller banepositioner."),
            team=team,
        ))

    home, away = idx.get(f"players_per_frame_mean_{TEAM_HOME}"), idx.get(f"players_per_frame_mean_{TEAM_AWAY}")
    if _usable(home) and _usable(away):
        hv, av = float(home.value), float(away.value)
        q = worst_quality(home.quality, away.quality)
        if abs(hv - av) >= 1.0:
            more, less, mv, lv = (("hjemmeholdet", "udeholdet", hv, av) if hv > av
                                  else ("udeholdet", "hjemmeholdet", av, hv))
            text = (f"Der blev i gennemsnit registreret flere spillere fra {more} ({_num(mv)}) end fra "
                    f"{less} ({_num(lv)}) pr. frame.")
        else:
            text = (f"Der blev i gennemsnit registreret omtrent lige mange spillere fra hjemmeholdet "
                    f"({_num(hv)}) og udeholdet ({_num(av)}) pr. frame.")
        out.append(StatResult(
            key="interp_team_visibility", label="Synlighed pr. hold", value=text, unit="", level=1,
            category=I_, method="regel: forskel i gns. detekterede spillere pr. frame ≥ 1",
            quality=q, note=("Afspejler hvem kameraet viste og detektorens træfsikkerhed – "
                             "ikke antal spillere på banen eller boldbesiddelse. Holdtildeling er et forslag."),
        ))

    ball = idx.get("ball_detected_pct")
    if _usable(ball) and float(ball.value) < MIN_BALL_SHARE * 100.0:
        out.append(StatResult(
            key="interp_ball_coverage", label="Bolddækning", value=(
                f"Bolden blev kun fundet i {_pct(float(ball.value))} af de analyserede frames; "
                "boldbaserede målinger er ikke pålidelige for denne video."),
            unit="", level=1, category=I_, method="regel: boldandel < 20 %", quality=ball.quality,
            note="Lav bolddækning er typisk for små bolde i vidvinkel og betyder ikke, at bolden var ude af spil.",
        ))

    frag = idx.get("track_fragmentation_ratio")
    if _usable(frag) and float(frag.value) > FRAGMENTATION_WARN:
        out.append(StatResult(
            key="interp_id_switches", label="Track-stabilitet", value=(
                f"Der er {_num(float(frag.value))} tracks pr. samtidigt synlig person, hvilket tyder på "
                "hyppige ID-skift; track-baserede tal (fx synlig tid) bør læses med forsigtighed."),
            unit="", level=1, category=I_, method="regel: track-fragmentering > 3",
            quality=worst_quality(frag.quality, DataQuality.UNCERTAIN),
            note="Kan også skyldes udskiftninger eller at kameraet viser forskellige dele af banen.",
        ))
    return out


# --------------------------------------------------------------------------- display


def format_value(value: Any) -> str:
    """Formatér en værdi til visning (dansk decimalkomma, None → "ukendt")."""
    if value is None:
        return "ukendt"
    if isinstance(value, float) and not math.isfinite(value):
        return "ukendt"
    if isinstance(value, bool):
        return "ja" if value else "nej"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if f.is_integer():
            return str(int(f))
        txt = f"{f:.3f}".rstrip("0").rstrip(".")
        return txt.replace(".", ",")
    return str(value)


def team_display_name(team: str | None, team_names: dict[str, str] | None = None) -> str:
    """Dansk visningsnavn for et hold (None → "Alle")."""
    if team is None or team == "":
        return "Alle"
    if team_names and team in team_names and team_names[team]:
        return str(team_names[team])
    return {TEAM_HOME: "Hjemme", TEAM_AWAY: "Ude", TEAM_OTHER: "Andet", TEAM_UNKNOWN: "Ukendt hold"}.get(team, team)


def _enum_value(v: Any) -> str:
    return str(v.value) if hasattr(v, "value") else str(v)


def stats_to_dataframe(stats: list[StatResult], team_names: dict[str, str] | None = None) -> pd.DataFrame:
    """Konvertér StatResults til en visningstabel for UI'et.

    Kolonner: Måling, Værdi, Enhed, Hold, Niveau, Kategori, Kvalitet, Metode, Note.
    ``None`` vises som "ukendt". Alle kolonner undtagen Niveau er tekst.
    """
    rows = []
    for s in stats or []:
        rows.append({
            "Måling": s.label,
            "Værdi": format_value(s.value),
            "Enhed": s.unit or "",
            "Hold": team_display_name(s.team, team_names),
            "Niveau": int(s.level),
            "Kategori": _enum_value(s.category),
            "Kvalitet": _enum_value(s.quality),
            "Metode": s.method,
            "Note": s.note,
        })
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c == "Niveau" else "object") for c in STATS_DF_COLUMNS})
    return pd.DataFrame(rows, columns=STATS_DF_COLUMNS)
