import numpy as np

from tbml.data import encode_heatmaps, decode_heatmaps
from tbml.postprocess import ChainParams, chain_assign, order_tips


def fanned_hand(cx=96.0, cy=170.0):
    """Open hand pointing up: fingers fan out from the wrist, joints evenly spaced."""
    kps = np.zeros((21, 2), np.float32)
    kps[0] = (cx, cy)
    for f, angle in enumerate(np.radians([-150, -115, -90, -65, -40])):  # thumb..pinky, left to right
        d = np.array([np.cos(angle), np.sin(angle)])
        for s in range(4):
            kps[1 + 4 * f + s] = kps[0] + d * (35 + 22 * s)
    return kps


def test_order_tips_fixes_swapped_neighbours():
    k = fanned_hand()
    bad = k.copy()
    bad[[8, 12]] = bad[[12, 8]]  # index <-> middle tips
    bad[[16, 20]] = bad[[20, 16]]  # ring <-> pinky tips
    fixed = order_tips(bad[None])[0]
    assert np.allclose(fixed, k)


def test_order_tips_keeps_correct_hand_and_mirror():
    k = fanned_hand()
    assert np.allclose(order_tips(k[None])[0], k)
    mirrored = k.copy()
    mirrored[:, 0] = 191 - mirrored[:, 0]  # other hand / other side: order direction flips
    assert np.allclose(order_tips(mirrored[None])[0], mirrored)


def test_chain_assign_fixes_swapped_heatmap_channels():
    k = fanned_hand()
    hm = encode_heatmaps(k, 192, 4, 2.0)
    hm[[8, 12]] = hm[[12, 8]]  # model put index tip on middle finger and vice versa
    raw, _ = decode_heatmaps(hm[None], 4)
    assert np.linalg.norm(raw[0, 8] - k[8]) > 10  # swapped before
    fixed = chain_assign(hm[None], raw, 4, ChainParams(beta=0.0, ratio=1.0))[0]
    assert np.abs(fixed[[4, 8, 12, 16, 20]] - k[[4, 8, 12, 16, 20]]).max() < 2.0


def test_chain_assign_recovers_duplicate_tip():
    """Index and middle heatmaps both peak on the middle tip; index's real tip is a weaker 2nd peak."""
    k = fanned_hand()
    hm = encode_heatmaps(k, 192, 4, 2.0)
    hm[8] = 0.5 * hm[8] + hm[12]  # index channel: strong on middle tip, weak on its own
    raw, _ = decode_heatmaps(hm[None], 4)
    assert np.linalg.norm(raw[0, 8] - k[12]) < 2  # duplicate before
    fixed = chain_assign(hm[None], raw, 4, ChainParams(beta=0.5, ratio=1.0))[0]
    assert np.linalg.norm(fixed[8] - k[8]) < 2 and np.linalg.norm(fixed[12] - k[12]) < 2
