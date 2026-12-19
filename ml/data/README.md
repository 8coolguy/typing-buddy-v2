# Hand keypoint training data

This folder holds the data for the Typing Buddy v2 hand/fingertip keypoint model. The model is a
compact PyTorch CNN that predicts 21 2D keypoints per hand and is exported to ONNX.

```
ml/data/
  README.md            <- this file (committed)
  samples/preview.png  <- sanity-check grid made by scripts/visualize.py (git-ignored)
  raw/<dataset>/       <- downloads, git-ignored
  processed/*.jsonl    <- common-format annotations, git-ignored (made by convert_to_common.py)
  sessions/            <- our own typing recordings, git-ignored (see "Our own data")
```

> **Licensing in one line:** every public dataset with human-verified hand keypoints that we
> found is **non-commercial / research-only**. Use them to learn and to prototype. Do not ship a
> model trained on them in a paid product. See [Licensing](#licensing).

## Quick start (reproduce everything)

```bash
cd ml
uv sync                                                   # Python 3.10, numpy/opencv/pillow/tqdm/requests
uv run python scripts/download_freihand.py --delete-archives   # 4.6 GB download, ~3.3 GB on disk
uv run python scripts/download_cmu_hands.py                     # 0.56 GB download, ~1.1 GB on disk
uv run python scripts/convert_to_common.py                      # -> data/processed/*.jsonl (~1 min)
uv run python scripts/visualize.py                              # -> data/samples/preview.png
```

The download scripts resume interrupted downloads and check the final size against the server's
`Content-Length`. They also compute SHA-256 hashes, write them to `raw/<dataset>/SHA256SUMS`, and
check them against the values we pinned on our first download. The publishers do not provide
checksums. Archives are extracted in Python with path-traversal and symlink checks. Nothing inside
an archive is ever executed. CMU's zip, for example, ships a `.ipynb` and an `.html`, and we
ignore both. To run the scripts in isolated mode, use `uv run python -I scripts/<name>.py`.

## Dataset comparison

All facts below were checked against the dataset pages on 2026-12-15, except where marked
*unverified*. "Keyboard relevance" asks how close the images are to our camera view: a webcam
looking down or forward at two hands resting on a keyboard.

| Dataset | Images / hands | Hands per image | Real / synthetic | Joints (format) | Keyboard relevance | Download | Access | License |
|---|---|---|---|---|---|---|---|---|
| **FreiHAND v2** | 130,240 train (32,560 poses x 4 background variants) + 3,960 eval, 224x224 | 1 (right only) | Real people. Train is shot on a green screen with composited backgrounds; eval has real backgrounds. | 21 3D joints (camera frame, metres) + intrinsics K + MANO. **Same order as ours.** | Low to medium. Close-up crops from many angles and many object grasps. No keyboard, no top-down typing poses. | 3.7 GB + 724 MB (eval with labels) | Direct download, no registration | **Research only, commercial use prohibited** |
| **CMU Panoptic Hand DB** ("hand_labels") | manual: 1,912 train + 846 test; synthetic: 14,261; Panoptic multiview: 14,817 | 1 per crop, left/right flag | manual: real (MPII + NZSL video); synth: synthetic; panoptic: real studio | 21 2D (x, y, vis), OpenPose order. **Same order as ours.** | Low to medium. In-the-wild photos with some desk and table scenes. | 589 MB / 662 MB / 7.7 GB | Direct download, no registration | **Non-commercial research only, no redistribution.** Images are also under MPII/NZSL terms. |
| **RHD** (Rendered Handpose) | 41,258 train + 2,728 test, 320x320 | 2 (42 kp) | Synthetic (rendered characters) | 21 per hand: uv + xyz + visibility + K. Order differs: fingers run tip to root (*unverified*, check its README). | Low. Random poses and backgrounds. | 7.1 GB | Direct download, no registration | **Research only, commercial use prohibited** |
| **InterHand2.6M** | 2.59 M frames at 5 fps (1.41 M single-hand, 1.18 M interacting); 12.47 M at 30 fps | 1 or 2 | Real, multi-camera studio | 3D + per-camera calibration, so it can be projected. Joint list is in `skeleton.txt` (*not checked*). | Medium. Many viewpoints, including from above. Studio lighting, no keyboard. | 80 GB (5 fps) / 365 GB (30 fps) | Google Drive and S3, no registration mentioned | **CC BY-NC 4.0** (LICENSE in the GitHub repo) |
| **HO-3D v3** | 103,462 images | 1 (right) + object | Real | MANO-based 3D + K, so it can be projected | Low. Hand-object grasping. | Not stated | OneDrive, no registration mentioned | **Academic research only, no commercial use, no redistribution** |
| **DexYCB** | Frame count not stated on the page | 1 + object | Real, multi-view | 3D hand pose (joint count not stated on the page) | Low. Grasping. | 119 GB (or 10 x ~12 GB) | Google Drive | **CC BY-NC 4.0** |
| **HaGRID v2** | 1,086,158 FullHD images; 1,308,352 hands with landmarks | 1 or 2 | Real, in-the-wild, mostly selfie-style | 21 landmarks per hand, normalised [0, 1]. **Auto-annotated by MediaPipe** (pseudo-labels, not human-checked). | Low to medium. Gestures facing the camera, not typing. Large variety of people, skin tones and lighting. | Annotations 719 MB; images 1.5 TB full, 128 GB at 512 px, or per-gesture zips (e.g. `no_gesture` 518 MB) | Direct download, no registration | **"Variant of CC BY-SA 4.0"** (attribution + share-alike, no non-commercial clause). The only commercially usable option here. |
| **COCO-WholeBody** | Hand boxes + 21 kp per hand inside 133-kp whole-body labels on COCO 2017 | Many people | Real, in-the-wild | 21 2D per hand (42 per person) | Low. Hands are often tiny. | Annotation JSONs (size not stated) + COCO images | Google Drive / OneDrive / Baidu | Annotations: **CC BY-NC 4.0**, research/non-commercial. Images: Flickr terms. |
| **OneHand10K** | ~10K images | 1 | Real | Keypoints + masks (count not stated) | Low | Not stated | **Email request** with an institutional address and acceptance of terms | **Research and non-commercial only** |
| **Ultralytics hand-keypoints** | 26,768 (18,776 train / 7,992 val) | 1+ | Real (11k Hands + two Kaggle gesture sets) | 21 (x, y, v), **same order as ours**, generated with MediaPipe | Medium. 11k Hands includes dorsal views from above. | 369 MB | Direct (GitHub release) | **CC BY-NC-SA 4.0** |
| **Aalto "How We Type"** (Feit et al., CHI 2016) | 30 participants transcribing sentences | 2 | Real typing on a real keyboard | No image keypoints. 52 mocap markers at 240 fps + key log with **finger used per keystroke** + reference hand video + eye tracking. | **Very high** (actual typing), but no 2D labels without camera calibration (*unverified*) | >300 GB (Zenodo 4034268) | Zenodo; ours returned 403 so we could not verify | *Unclear.* The project page says "open for anyone to use", the Aalto/Zenodo pages reportedly say non-commercial, and a national portal lists CC BY 4.0. **Verify before use.** |

Notes:

- **FreiHAND evaluation:** the main zip contains only the eval images. Labels come from
  `FreiHAND_pub_v2_eval.zip`. Our download script deletes mesh-only files we do not need
  (`training_verts.json`, `evaluation_verts.json`, `evaluation/verts_offset_map/`), which saves
  ~6.3 GB. Pass `--keep-dense` to keep them.
- **FreiHAND train variants:** the 4 variants share labels. Image id `i + 32560*k` uses the
  labels of pose `i`, with k = 0 `gs` (green screen), 1 `hom`, 2 `sample`, 3 `auto`. The `gs`
  images still show the green screen. **Split train/val by pose id `i`, not by image id**,
  otherwise the same pose leaks across splits.

## Recommendation

### (a) Starter set (downloaded now)

1. **FreiHAND v2: train + eval (labelled).** It has the most human-verified 21-joint labels
   available without registration, is small enough (3.3 GB on disk), and already uses our joint
   order. The 3D-to-2D projection with the provided K matches the images (see
   `samples/preview.png`).
2. **CMU hand DB, manual part.** It is tiny (2,758 hands) but real and in-the-wild, and it
   includes **left hands**, which FreiHAND lacks. Use it mostly as a second validation set that
   looks less like a studio.

Gaps to know about:
- FreiHAND is right-hand only. Train with horizontal-flip augmentation and swap the `hand`
  label when you flip.
- FreiHAND has no left/right visibility or occlusion flags.
- Neither dataset shows hands on a keyboard.

Ideas for training:
- Crop around the hand.
- Augment with rotation, scale, colour jitter, blur, and JPEG compression.
- Add synthetic keyboard backgrounds behind the green-screen `gs` images using
  `training/mask/`. This is a cheap way to get keyboard-like context.

### (b) Add later

- **Our own typing footage (most important).** It matches the real view, lighting, and keyboard,
  and it is the only data we can safely ship with. See below.
- **HaGRID v2 landmarks.** Use these for scale and diversity, and as the commercially usable
  public source. They are MediaPipe pseudo-labels, so treat them as noisy.
  `download_hagrid.py` fetches the annotations plus any gesture subsets you choose. The 128 GB
  512 px set is too large for now.
- **InterHand2.6M (5 fps, H subset).** Use it for top-down viewpoints and two-hand occlusion. It
  is large, so download selectively.
- **RHD** (`download_rhd.py`, 7.1 GB). Use it for synthetic two-hand diversity. Check its joint
  order before converting.
- **CMU synth / panoptic parts** (`download_cmu_hands.py --parts synth panoptic`).
- **How We Type.** Use it to check finger-to-key assignment priors (which finger hits which key
  for real typists), not for keypoint training. Confirm the license first.

## Licensing

| Dataset | Commercial use? |
|---|---|
| FreiHAND, RHD | **No.** "Research purposes only, commercial use prohibited." |
| CMU Panoptic hand DB | **No.** CMU license: "noncommercial internal research", no redistribution, and derivatives are owned by CMU. |
| InterHand2.6M, DexYCB, COCO-WholeBody annotations | **No** (CC BY-NC 4.0) |
| HO-3D, OneHand10K | **No** (academic / non-commercial only) |
| Ultralytics hand-keypoints | **No** (CC BY-NC-SA 4.0) |
| HaGRID v2 | **Allowed, with conditions.** Custom CC-BY-SA-4.0-derived license: attribution + share-alike. It is unsettled whether trained weights count as "Adapted Material". Its landmarks come from MediaPipe (Apache-2.0). |
| How We Type | **Unclear.** Sources conflict; verify on Zenodo. |
| Our own recordings | **Yes**, provided participants give informed consent covering this use. |

What this means for the product:

1. Treat every model trained on the starter set as a **research prototype**. That includes
   models fine-tuned from one. Do not ship it, and do not ship its ONNX.
2. A shippable model should be trained on **our own consented footage** plus, optionally,
   HaGRID, after someone has checked the share-alike obligations. Bootstrap labels on our own
   footage with a permissively licensed labeller (e.g. MediaPipe Hands, Apache-2.0) and correct
   a subset by hand.
3. Keep `data/raw/` out of git and never upload the raw data anywhere. CMU explicitly forbids
   redistribution.
4. `samples/preview.png` contains crops of FreiHAND and CMU images, so `.gitignore` excludes it.
   It is a local sanity check only. Do not commit or publish it.

*This is a summary, not legal advice. Read each license before relying on it.*

## Common format

`scripts/convert_to_common.py` writes `data/processed/<source>_<split>.jsonl`. Each line is one
hand in one image:

```json
{"image_path": "data/raw/freihand/training/rgb/00000000.jpg",
 "width": 224, "height": 224,
 "hand": "right",
 "keypoints": [[131.48, 93.51, 1], "... 21 entries ..."],
 "source": "freihand", "split": "train", "id": "freihand/train/00000000",
 "variant": "gs"}
```

- `image_path` is relative to `ml/`.
- `keypoints` are pixel coordinates `[x, y, v]`. The origin is the top-left pixel corner, x
  points right, y points down.
- `v = 1` means the joint is annotated and lies inside the image. `v = 0` means it is
  unannotated or outside the image. `v = 1` does **not** mean "unoccluded", because neither
  starter dataset labels self-occlusion.
- `hand` is the **anatomical** side: the person's own left or right hand, whatever the camera
  mirroring. A horizontal flip must swap it. Browser webcam previews are often mirrored, so the
  web app should record unmirrored frames, or store a flag saying they are mirrored.
- `split` is the source's own split. FreiHAND's eval becomes `val`; CMU's test stays `test`.
- Optional extra keys (e.g. `variant` for FreiHAND) may appear; consumers should ignore unknown
  keys.
- 3D datasets are projected with the provided intrinsics: `uv = (K @ xyz)[:2] / (K @ xyz)[2]`
  (`project()` in the converter).

### Joint order (21 joints, MediaPipe Hands / OpenPose order)

| idx | joint | idx | joint | idx | joint |
|---|---|---|---|---|---|
| 0 | wrist | 7 | index_dip | 14 | ring_pip |
| 1 | thumb_cmc | 8 | **index_tip** | 15 | ring_dip |
| 2 | thumb_mcp | 9 | middle_mcp | 16 | **ring_tip** |
| 3 | thumb_ip | 10 | middle_pip | 17 | pinky_mcp |
| 4 | **thumb_tip** | 11 | middle_dip | 18 | pinky_pip |
| 5 | index_mcp | 12 | **middle_tip** | 19 | pinky_dip |
| 6 | index_pip | 13 | ring_mcp | 20 | **pinky_tip** |

Skeleton edges: wrist to each finger's first joint (1, 5, 9, 13, 17), then along each finger.
Fingertips are 4, 8, 12, 16, 20 and the knuckles (MCPs) are 5, 9, 13, 17 (thumb: 2). For the
"did the expected finger move" check, use fingertip motion relative to that finger's MCP or the
wrist.

Datasets that use a different order are remapped in the converter. For RHD, `RHD_TO_COMMON` is
prepared but not yet verified against RHD's README.

### Current processed set (2026-12-15)

| file | samples | hands |
|---|---|---|
| `freihand_train.jsonl` | 130,240 (32,560 unique poses) | right |
| `freihand_val.jsonl` | 3,960 | right |
| `cmu_hands_manual_train.jsonl` | 1,912 | 940 L / 972 R |
| `cmu_hands_manual_test.jsonl` | 846 | 420 L / 426 R |

Disk use: `raw/freihand` 3.3 GB, `raw/cmu_hands` 1.1 GB (zip kept), `processed` 74 MB.

## Our own data (typing sessions from the web app)

The web app (`web/`) will export one **session** per recording: a `.webm` video plus a JSON
keystroke log. Plan:

1. **Layout:** `data/sessions/<session_id>/{video.webm, keystrokes.json, meta.json}`. This path
   is git-ignored because the videos show real people.
2. **What the JSON needs** (agree on this with the web app):
   - Per key event: `key`, `code`, `type` (down/up), and `t_ms` on the same clock as the video:
     video time in seconds = `t_ms / 1000`. Since schema v2, `t_ms = 0` is the capture time of the
     first frame captured after `MediaRecorder.start()`, which is the video's first frame (checked to
     within 1 ms with a frame-counter camera: `web/tests/sync`). Schema v1 measured from the
     recorder's `start` event instead, which made the video lag the key log by about 50-60 ms.
   - The expected finger and hand for each key under the chosen layout.
   - Session-level: camera resolution and fps, whether the preview or recording is mirrored,
     keyboard layout, camera placement (top-down / front), and a participant id.
3. **Frame extraction** (future `scripts/extract_session_frames.py`):
   - Decode the webm with OpenCV/ffmpeg.
   - Grab frames around each keydown (e.g. -100 ms to +50 ms) plus random frames between
     keystrokes.
   - WebM from MediaRecorder often has variable frame rate. Use per-frame timestamps, not
     `index / fps`.
4. **Labels:**
   - Pseudo-label frames with a teacher. Use MediaPipe Hands first, then our own model once it
     is good enough.
   - Write the results in the common JSONL format with `source: "typing_buddy"`.
   - Hand-correct a stratified subset, weighted towards fast keystrokes, pinky/ring keys,
     occluded thumbs, and low light.
   - The keystroke log gives a weak label for free: which finger should be moving at time t.
     Use it to evaluate the finger-motion check end to end, not only keypoint error.
5. **Splits:** split by **participant** and by recording setup, never by frame. Neighbouring
   frames are near-duplicates.
6. **Consent and privacy:**
   - Get written consent that covers training a commercial model.
   - Let participants delete their sessions.
   - Crop or blur faces at extraction time.
   - Store sessions only locally or in private storage.
