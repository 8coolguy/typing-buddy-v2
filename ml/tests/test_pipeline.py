import numpy as np
import pytest
import torch

from tbml.data import (
    HandCropDataset,
    apply_affine,
    crop_matrix,
    decode_heatmaps,
    encode_heatmaps,
    split_freihand,
)
from tbml.model import HeatmapNet, heatmap_loss


def test_heatmap_roundtrip_subpixel():
    rng = np.random.default_rng(0)
    kps = rng.uniform(10, 180, size=(21, 2)).astype(np.float32)
    hm = encode_heatmaps(kps, 192, 4, 2.0)
    coords, conf = decode_heatmaps(hm[None], 4)
    err = np.abs(coords[0] - kps)
    assert err.max() < 2.0 + 1e-6  # quarter-pixel decode: at most half a heatmap cell (stride 4)
    assert err.mean() < 1.0
    assert (conf > 0.5).all()


def test_crop_matrix_maps_center_and_scale():
    m = crop_matrix(np.array([300.0, 200.0]), side=100.0, out=192, angle_deg=30)
    c = apply_affine(np.array([[300.0, 200.0]]), m)[0]
    assert np.allclose(c, [95.5, 95.5])
    p = apply_affine(np.array([[350.0, 200.0]]), m)[0]
    assert np.isclose(np.linalg.norm(p - c), 96.0)  # 50 px * 192/100


def _synthetic_record(tmp_path, left=False):
    import cv2

    img = np.zeros((240, 320, 3), np.uint8)
    rng = np.random.default_rng(1)
    kps = np.c_[rng.uniform(100, 220, 21), rng.uniform(60, 180, 21), np.ones(21)]
    for x, y, _ in kps:
        cv2.circle(img, (int(round(x)), int(round(y))), 2, (255, 255, 255), -1)
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), img)
    return {"image_path": str(path), "hand": "left" if left else "right", "keypoints": kps.tolist()}


@pytest.mark.parametrize("train", [False, True])
def test_dataset_keypoints_follow_image(tmp_path, train):
    """Every transformed keypoint must land on a bright dot in the transformed crop."""
    rec = _synthetic_record(tmp_path)
    ds = HandCropDataset([rec], input_size=192, train=train)
    ds.aug.color_p = ds.aug.blur_p = ds.aug.noise_p = 0.0
    for _ in range(5):
        img, hm, w, kps, box, left = ds[0]
        gray = img.mean(0).numpy()
        for (x, y), vis in zip(kps.numpy(), w.numpy()):
            if vis:
                yi, xi = int(round(y)), int(round(x))
                patch = gray[max(yi - 2, 0):yi + 3, max(xi - 2, 0):xi + 3]
                assert patch.max() > 1.0, (x, y)  # normalised white >> background
        assert hm.shape == (21, 48, 48) and box > 1


def test_flip_swaps_hand(tmp_path):
    rec = _synthetic_record(tmp_path, left=False)
    ds = HandCropDataset([rec], train=True)
    ds.aug.flip_p = 1.0
    assert bool(ds[0][5]) is True


def test_freihand_split_by_pose():
    recs = [{"image_path": f"x/{i:08d}.jpg"} for i in range(0, 32560 * 4, 7)]
    train, val = split_freihand(recs)
    pose = lambda r: int(r["image_path"][2:10]) % 32560
    assert not ({pose(r) for r in train} & {pose(r) for r in val})


@pytest.mark.parametrize("backbone", ["mnv3_small", "mnv3_large"])
def test_model_shapes_and_loss(backbone):
    m = HeatmapNet(backbone, pretrained=False).eval()
    out = m(torch.randn(2, 3, 192, 192))
    assert out.shape == (2, 21, 48, 48)
    loss = heatmap_loss(out, torch.zeros_like(out), torch.ones(2, 21))
    assert torch.isfinite(loss)
