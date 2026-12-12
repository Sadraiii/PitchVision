"""Tests for src.detection.team_classifier med syntetiske spillerudsnit."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.types import TEAM_AWAY, TEAM_HOME, TEAM_OTHER, TEAM_UNKNOWN
from src.detection.team_classifier import (
    TeamColorAccumulator,
    classify_teams,
    extract_jersey_color,
    swap_teams,
)

GREEN = (40, 140, 40)    # BGR græs
RED = (30, 30, 200)
BLUE = (200, 60, 30)
YELLOW = (20, 220, 230)
LIME = (90, 245, 200)    # neongrøn trøje (samme farvetone som græs, men meget lysere)
WHITE = (235, 235, 235)


def _frame_with_player(shirt_bgr: tuple[int, int, int], noise_seed: int = 0) -> tuple[np.ndarray, tuple]:
    """Græsbaggrund med en 'spiller': trøje øverst, mørke shorts/ben, græs rundt om."""
    rng = np.random.default_rng(noise_seed)
    img = np.empty((200, 200, 3), dtype=np.uint8)
    img[:] = GREEN
    x1, y1, x2, y2 = 80, 40, 120, 160
    h = y2 - y1
    # trøje: ca. 10-55 % af højden, smallere end boksen (græs i siderne)
    img[y1 + int(0.10 * h): y1 + int(0.55 * h), x1 + 10: x2 - 10] = shirt_bgr
    img[y1 + int(0.55 * h): y2, x1 + 12: x2 - 12] = (20, 20, 20)
    noise = rng.integers(-6, 7, size=img.shape)
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
    return img, (float(x1), float(y1), float(x2), float(y2))


def _lab(bgr: tuple[int, int, int]) -> np.ndarray:
    import cv2

    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)


def test_extract_masks_grass_and_returns_shirt_color() -> None:
    img, box = _frame_with_player(RED)
    color = extract_jersey_color(img, box)
    assert color is not None
    assert color.shape == (3,) and color.dtype == np.float32
    # Tættere på rød end på græs – græsset i siderne af udsnittet er maskeret ud
    assert np.linalg.norm(color - _lab(RED)) < 10
    assert np.linalg.norm(color - _lab(RED)) < np.linalg.norm(color - _lab(GREEN))


def test_extract_keeps_lime_jersey_on_grass() -> None:
    img, box = _frame_with_player(LIME)
    color = extract_jersey_color(img, box)
    assert color is not None
    assert np.linalg.norm(color - _lab(LIME)) < 10


def test_classify_white_vs_lime() -> None:
    spec = {i: WHITE for i in range(1, 6)}
    spec.update({i: LIME for i in range(6, 10)})
    result = classify_teams(_accumulate(spec))
    assert all(result.track_team[i] == TEAM_HOME for i in range(1, 6))
    assert all(result.track_team[i] == TEAM_AWAY for i in range(6, 10))
    assert np.abs(np.array(result.team_colors_bgr[TEAM_AWAY]) - np.array(LIME)).max() < 25


def test_extract_returns_none_for_only_grass_or_tiny_box() -> None:
    img = np.empty((100, 100, 3), dtype=np.uint8)
    img[:] = GREEN
    assert extract_jersey_color(img, (10, 10, 60, 90)) is None
    assert extract_jersey_color(img, (10, 10, 11, 11)) is None
    assert extract_jersey_color(img, (500, 500, 600, 600)) is None


def test_accumulator_median_and_min_samples() -> None:
    acc = TeamColorAccumulator()
    for v in (10, 20, 30):
        acc.add(1, np.array([v, v, v], dtype=np.float32))
    acc.add(2, np.array([1, 2, 3], dtype=np.float32))
    acc.add(3, None)
    colors = acc.track_colors(min_samples=3)
    assert list(colors) == [1]
    np.testing.assert_allclose(colors[1], [20, 20, 20])
    assert set(acc.track_colors(min_samples=1)) == {1, 2}


def _accumulate(colors_by_track: dict[int, tuple[int, int, int]]) -> dict[int, np.ndarray]:
    acc = TeamColorAccumulator()
    for tid, bgr in colors_by_track.items():
        for s in range(3):
            img, box = _frame_with_player(bgr, noise_seed=tid * 10 + s)
            acc.add(tid, extract_jersey_color(img, box))
    return acc.track_colors(min_samples=3)


def test_classify_red_vs_blue_with_referee_outlier() -> None:
    spec = {i: RED for i in range(1, 7)}           # 6 røde
    spec.update({i: BLUE for i in range(7, 12)})   # 5 blå
    spec[99] = YELLOW                              # dommer
    result = classify_teams(_accumulate(spec))
    assert all(result.track_team[i] == TEAM_HOME for i in range(1, 7))
    assert all(result.track_team[i] == TEAM_AWAY for i in range(7, 12))
    assert result.track_team[99] == TEAM_OTHER
    home_bgr = np.array(result.team_colors_bgr[TEAM_HOME])
    away_bgr = np.array(result.team_colors_bgr[TEAM_AWAY])
    assert np.abs(home_bgr - np.array(RED)).max() < 25
    assert np.abs(away_bgr - np.array(BLUE)).max() < 25
    assert all(0.0 <= c <= 1.0 for c in result.track_confidence.values())
    assert min(result.track_confidence[i] for i in range(1, 12)) > 0.5


def test_classify_is_deterministic_and_order_independent() -> None:
    spec = {i: (RED if i % 2 else BLUE) for i in range(1, 13)}
    spec[50] = YELLOW
    colors = _accumulate(spec)
    a = classify_teams(colors)
    b = classify_teams(dict(reversed(list(colors.items()))))
    assert a.track_team == b.track_team
    assert a.team_colors_bgr == b.team_colors_bgr
    assert a.track_confidence == pytest.approx(b.track_confidence)


def test_fewer_than_four_tracks_gives_unknown() -> None:
    colors = _accumulate({1: RED, 2: BLUE, 3: RED})
    result = classify_teams(colors)
    assert set(result.track_team.values()) == {TEAM_UNKNOWN}
    assert result.team_colors_bgr == {}
    assert result.notes and "For få" in result.notes[0]


def test_swap_teams() -> None:
    spec = {i: RED for i in range(1, 6)}
    spec.update({i: BLUE for i in range(6, 9)})
    result = classify_teams(_accumulate(spec))
    swapped = swap_teams(result)
    assert all(swapped.track_team[i] == TEAM_AWAY for i in range(1, 6))
    assert all(swapped.track_team[i] == TEAM_HOME for i in range(6, 9))
    assert swapped.team_colors_bgr[TEAM_AWAY] == result.team_colors_bgr[TEAM_HOME]
    assert result.track_team[1] == TEAM_HOME  # originalen er uændret


def test_third_color_group_becomes_other() -> None:
    spec = {i: WHITE for i in range(1, 8)}               # 7 hvide
    spec.update({i: LIME for i in range(8, 14)})         # 6 limegrønne
    spec.update({i: (25, 25, 25) for i in range(20, 24)})  # 4 mørkt klædte (ledere/dommere)
    result = classify_teams(_accumulate(spec))
    assert all(result.track_team[i] == TEAM_HOME for i in range(1, 8))
    assert all(result.track_team[i] == TEAM_AWAY for i in range(8, 14))
    assert all(result.track_team[i] == TEAM_OTHER for i in range(20, 24))
    assert any("tredje farvegruppe" in n for n in result.notes)
