"""Tests for src.detection.yolo_detector og src.tracking.player_tracker."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from src.core.errors import ModelLoadError
from src.core.types import CLASS_BALL, CLASS_PLAYER, Detection, FrameSample
from src.detection.yolo_detector import COCO_CLASS_MAP, filter_detections, load_yolo_model, select_device

MODEL_PATH = Path(os.environ.get("FMA_TEST_MODEL", "/home/claude/testdata/yolo11n.pt"))
CLIP_PATH = Path(os.environ.get("FMA_TEST_VIDEO", "/home/claude/testdata/clip10s.mp4"))
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="YOLO-vægte ikke tilgængelige")


def test_select_device_cpu_here() -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA findes på denne maskine")
    assert select_device("auto") in ("cpu", "mps")
    assert select_device("cpu") == "cpu"
    assert select_device("cuda") == "cpu"      # fallback med advarsel
    assert select_device("cuda:0") == "cpu"


def test_coco_class_map() -> None:
    assert COCO_CLASS_MAP == {0: CLASS_PLAYER, 32: CLASS_BALL}


def test_filter_detections_logic() -> None:
    xyxy = np.array([
        [10, 10, 50, 120],      # spiller med id
        [60, 10, 100, 120],     # spiller uden bekræftet id (NaN)
        [110, 10, 150, 120],    # spiller under conf
        [200, 200, 210, 210],   # bold lav conf men >= ball_conf
        [300, 300, 312, 312],   # bold højere conf -> beholdes
        [400, 400, 500, 500],   # "bold" 100 px bred > 3 % af 1000 -> afvist
        [0, 0, 20, 20],         # anden COCO-klasse (bil) -> ignoreres
        [50, 50, 40, 60],       # ugyldig boks
    ], dtype=np.float32)
    conf = np.array([0.9, 0.5, 0.2, 0.2, 0.4, 0.95, 0.99, 0.9], dtype=np.float32)
    cls = np.array([0, 0, 0, 32, 32, 32, 2, 0], dtype=np.float32)
    ids = np.array([7, np.nan, 3, 11, 12, 13, 14, 15], dtype=np.float64)
    dets = filter_detections(xyxy, conf, cls, ids, frame_index=25, timestamp_s=1.0, frame_width=1000,
                             player_conf=0.25, ball_conf=0.15)
    assert all(isinstance(d, Detection) for d in dets)
    players = [d for d in dets if d.class_name == CLASS_PLAYER]
    balls = [d for d in dets if d.class_name == CLASS_BALL]
    assert [p.track_id for p in players] == [7, None]
    assert len(balls) == 1 and balls[0].confidence == pytest.approx(0.4) and balls[0].track_id is None
    assert all(d.frame_index == 25 and d.timestamp_s == 1.0 for d in dets)

    # Uden ids og uden bold-filter
    dets2 = filter_detections(xyxy, conf, cls, None, 0, 0.0, 1000, max_ball_width_frac=0, single_ball=False)
    assert all(d.track_id is None for d in dets2)
    assert sum(d.class_name == CLASS_BALL for d in dets2) == 3

    # Tomt input
    assert filter_detections(np.zeros((0, 4)), [], [], None, 0, 0.0, 100) == []


def test_load_missing_model_raises_danish_error(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError) as err:
        load_yolo_model(str(tmp_path / "findes_ikke" / "ingen_model.pt"), "cpu")
    assert "models/" in str(err.value)


def _real_frame() -> FrameSample:
    import cv2

    if CLIP_PATH.exists():
        cap = cv2.VideoCapture(str(CLIP_PATH))
        ok, img = cap.read()
        cap.release()
        if ok:
            return FrameSample(frame_index=0, timestamp_s=0.0, image=img)
    rng = np.random.default_rng(0)
    img = np.full((480, 640, 3), (40, 140, 40), dtype=np.uint8)
    img = np.clip(img.astype(int) + rng.integers(-10, 10, img.shape), 0, 255).astype(np.uint8)
    return FrameSample(frame_index=0, timestamp_s=0.0, image=img)


def _assert_valid(dets: list[Detection], frame: FrameSample) -> None:
    h, w = frame.image.shape[:2]
    assert isinstance(dets, list)
    assert sum(d.class_name == CLASS_BALL for d in dets) <= 1
    for d in dets:
        assert isinstance(d, Detection)
        assert d.class_name in (CLASS_PLAYER, CLASS_BALL)
        assert -1 <= d.x1 < d.x2 <= w + 1 and -1 <= d.y1 < d.y2 <= h + 1
        assert 0.0 <= d.confidence <= 1.0


@needs_model
def test_yolo_detector_smoke() -> None:
    from src.detection.yolo_detector import YoloDetector

    frame = _real_frame()
    det = YoloDetector(str(MODEL_PATH), device="cpu", imgsz=640)
    dets = det.detect(frame)
    _assert_valid(dets, frame)
    assert all(d.track_id is None for d in dets)


@needs_model
def test_player_tracker_smoke_and_reset() -> None:
    from src.tracking.player_tracker import PlayerTracker

    frame = _real_frame()
    tracker = PlayerTracker(str(MODEL_PATH), device="cpu", imgsz=640, track_buffer_s=2.0, sample_fps=5)
    assert tracker.track_buffer == 10
    out = []
    for i in range(3):
        f = FrameSample(frame_index=i, timestamp_s=i / 25, image=frame.image)
        dets = tracker.update(f)
        _assert_valid(dets, f)
        out.append(dets)
    assert all(d.track_id is None for d in out[-1] if d.class_name == CLASS_BALL)
    if CLIP_PATH.exists():
        assert any(d.track_id is not None for d in out[-1])
        first_ids = sorted(d.track_id for d in out[-1] if d.track_id is not None)
        tracker.reset()
        again = []
        for i in range(3):
            again = tracker.update(FrameSample(frame_index=i, timestamp_s=i / 25, image=frame.image))
        assert sorted(d.track_id for d in again if d.track_id is not None) == first_ids


def test_merge_tracked_and_raw() -> None:
    from src.tracking.player_tracker import merge_tracked_and_raw

    raw_xyxy = np.array([[10, 10, 50, 120], [60, 10, 100, 120], [300, 300, 310, 310]], dtype=np.float32)
    raw_conf = np.array([0.9, 0.6, 0.12])
    raw_cls = np.array([0, 0, 32])
    # trackeren har kun bekræftet den første spiller (let forskudt Kalman-boks)
    trk_xyxy = np.array([[11, 11, 51, 121]], dtype=np.float32)
    xyxy, conf, cls, ids = merge_tracked_and_raw(raw_xyxy, raw_conf, raw_cls, trk_xyxy, [0.9], [0], [4])
    dets = filter_detections(xyxy, conf, cls, ids, 0, 0.0, 1920, player_conf=0.25, ball_conf=0.1)
    players = [d for d in dets if d.class_name == CLASS_PLAYER]
    assert [p.track_id for p in players] == [4, None]
    balls = [d for d in dets if d.class_name == CLASS_BALL]
    assert len(balls) == 1 and balls[0].track_id is None
