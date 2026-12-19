import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from tbml.data import FINGERTIPS, apply_affine, crop_matrix
from tbml.pose import Box, Hand, box_from_points, find_presser, initial_boxes, key_positions, to_frame
from tbml.sessions import read_frames

ML = Path(__file__).resolve().parents[1]


def upright_hand(cx=300.0, cy=200.0, s=100.0) -> np.ndarray:
    """21 points of a hand pointing up (wrist at the bottom), conf 1."""
    pts = [(0.0, 0.5)]  # wrist
    for f, x in enumerate((-0.45, -0.2, 0.0, 0.2, 0.4)):
        for k in range(4):
            pts.append((x * (0.6 + 0.1 * k), 0.2 - 0.25 * k - (0.1 if f else 0)))
    a = np.array(pts) * s + [cx, cy]
    return np.concatenate([a, np.ones((21, 1))], 1)


def rotate(pts: np.ndarray, deg: float, c=(300.0, 200.0)) -> np.ndarray:
    a = math.radians(deg)
    out = pts.copy()
    d = pts[:, :2] - c
    out[:, 0] = c[0] + math.cos(a) * d[:, 0] - math.sin(a) * d[:, 1]
    out[:, 1] = c[1] + math.sin(a) * d[:, 0] + math.cos(a) * d[:, 1]
    return out


@pytest.mark.parametrize("angle", [0, 37, 90, 180, 270])
def test_crop_and_back_round_trip(angle):
    box = Box(320.0, 240.0, 150.0, angle)
    size = 192
    m = crop_matrix(np.array([box.cx, box.cy]), box.side, size, box.angle)
    p = np.array([[350.0, 210.0], [300.0, 260.0]])
    crop_px = apply_affine(p, m)
    uv = np.concatenate([(crop_px + 0.5) / size, np.ones((2, 1))], 1)
    back = to_frame(uv, box)[:, :2]
    assert np.allclose(back, p, atol=1e-6)


@pytest.mark.parametrize("deg", [0, 90, 180, -60])
def test_box_from_points_finds_hand_angle(deg):
    pts = rotate(upright_hand(), deg)
    box = box_from_points(pts, Box(300, 200, 100, 0), 0.15)
    assert box is not None
    diff = (box.angle - deg + 180) % 360 - 180
    assert abs(diff) < 1e-6
    assert abs(box.cx - pts[:, 0].mean()) < 60 and abs(box.cy - pts[:, 1].mean()) < 60


def hand(side: str, tips: dict[int, tuple[float, float]], conf=0.9) -> Hand:
    pts = np.zeros((21, 3))
    pts[:, 2] = conf
    for j, (x, y) in tips.items():
        pts[j, :2] = (x, y)
    return Hand(side, pts, Box(0, 0, 100, 0), conf)


def test_presser_uses_label_even_if_another_tip_is_nearer():
    h = hand("left", {4: (0, 0), 8: (10, 0), 12: (50, 0), 16: (80, 0), 20: (95, 0)})
    p = find_presser([h], [(9, 0)], "L_middle")
    assert p.finger == "L_middle" and p.joint == 12 and p.key == (9, 0)


def test_presser_nearest_clear_tip():
    h = hand("right", {4: (0, 0), 8: (100, 0), 12: (200, 0), 16: (300, 0), 20: (400, 0)})
    h.box.side = 400
    p = find_presser([h], [(205, 5)], None)
    assert p.finger == "R_middle" and p.joint == 12


def test_presser_ambiguous_when_two_tips_are_close():
    h = hand("right", {4: (0, 0), 8: (100, 0), 12: (110, 0), 16: (300, 0), 20: (400, 0)})
    h.box.side = 400
    assert find_presser([h], [(105, 0)], None).finger is None
    assert find_presser([h], [(105, 0)], None, ratio=None).finger in ("R_index", "R_middle")


def test_presser_too_far_from_key():
    h = hand("left", {j: (j * 10, 0) for j in FINGERTIPS})
    assert find_presser([h], [(5000, 5000)], None).finger is None


def test_initial_boxes_from_split_keyboard_map():
    # Two halves far apart; left half keys on the left of the frame.
    keys = [{"code": c, "x": 100 + 20 * i, "y": 300} for i, c in enumerate(["KeyA", "KeyS", "KeyD", "KeyF"])]
    keys += [{"code": c, "x": 900 + 20 * i, "y": 300} for i, c in enumerate(["KeyJ", "KeyK", "KeyL", "Semicolon"])]
    kmap = {"frame_size": [1280, 720], "keys": keys, "finger_overrides": {}}
    b = initial_boxes(kmap, 640, 360, raw_left_is_user_right=False)  # map made at 2x this size
    assert b["left"].cx < 160 and b["right"].cx > 440
    assert key_positions(kmap, "KeyF", 640, 360) == [(80.0, 150.0)]


def test_finger_override_moves_key_to_other_hand():
    keys = [{"code": c, "x": 100 + 20 * i, "y": 300} for i, c in enumerate(["KeyA", "KeyS", "KeyD", "KeyB"])]
    kmap = {"frame_size": [1280, 720], "keys": keys, "finger_overrides": {"KeyB": "R_index"}}
    b = initial_boxes(kmap, 1280, 720, False)
    assert b["left"].cx == pytest.approx((100 + 140) / 2)  # A, S, D only... B moved to the right hand


def test_read_frames_picks_frame_shown_at_time(tmp_path):
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), i * 25, np.uint8))
    w.release()
    got = read_frames(path, [0.0, 99.0, 100.0, 450.0, 5000.0])
    level = {t: int(round(f.mean() / 25)) for t, f in got.items()}
    assert level[0.0] == 0 and level[99.0] == 0 and level[100.0] == 1 and level[450.0] == 4
    assert level[5000.0] == 9  # past the end: last frame


@pytest.mark.skipif(not (ML / "runs/cpu_small/model.onnx").exists(), reason="needs an exported model")
def test_pose_runs_on_a_frame():
    from tbml.pose import OnnxPose, estimate_hand

    model = OnnxPose(str(ML / "runs/cpu_small/model.onnx"), threads=2)
    frame = np.full((360, 640, 3), 128, np.uint8)
    h = estimate_hand(model, frame, Box(200, 180, 200), "left")
    assert h.points.shape == (21, 3) and h.hand == "left"
    json.dumps(h.points.tolist())


def test_session_crops_are_upright_like_inference(tmp_path):
    """Session hands are cropped wrist-down / fingers-up whatever the camera angle, as tbml.pose does."""
    from tbml.data import HandCropDataset, upright_box

    hand = upright_hand(300, 200, 100)
    a = math.radians(150)  # camera sees the hand rotated 150 degrees (fingers pointing down-left)
    c = np.array([300.0, 200.0])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    kps = hand.copy()
    kps[:, :2] = (hand[:, :2] - c) @ rot.T + c
    cv2.imwrite(str(tmp_path / "f.jpg"), np.zeros((400, 600, 3), np.uint8))
    _, _, angle = upright_box(kps)
    assert angle == pytest.approx(150, abs=1)
    rec = {"image_path": str(tmp_path / "f.jpg"), "keypoints": kps.tolist(), "hand": "right", "source": "session"}
    pts = HandCropDataset([rec], input_size=128, train=False)[0][3].numpy()
    wrist, knuckle = pts[0], pts[9]
    assert knuckle[1] < wrist[1] and abs(knuckle[0] - wrist[0]) < 1.0
    # Public data keeps the camera's angle
    p2 = HandCropDataset([{**rec, "source": "freihand"}], input_size=128, train=False)[0][3].numpy()
    assert p2[9][1] > p2[0][1]  # still pointing down
