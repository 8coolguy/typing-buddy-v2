# ml/: fingertip landmark model

Data setup (downloads, licences, common JSONL format) is in [`data/README.md`](data/README.md).
This file covers training.

## Model

`tbml/model.py`: **HeatmapNet**
- ImageNet-pretrained MobileNetV3 backbone (`mnv3_small` or `mnv3_large`).
- An FPN-style decoder merges stride 32/16/8/4 features and outputs 21 Gaussian heatmaps at
  ¼ input resolution (48×48 for a 192×192 crop).
- Decoding is argmax plus a quarter-pixel shift (`tbml/data.py: decode_heatmaps`).
- The loss is per-joint MSE, masked by visibility and by whether the joint is inside the crop.

Input is a square crop around one hand. Training uses random scale, shift, ±45° rotation,
horizontal flip (left/right label swapped), colour and gamma (dim rooms), motion blur, and noise.

## Splits

| name | contents |
|---|---|
| `train` | FreiHAND train (95 % of poses) + CMU manual train |
| `val` | FreiHAND train, held-out 5 % of **poses** (never split by image: 4 backgrounds share a pose) |
| `test_frei` | FreiHAND evaluation set (unseen subjects) |
| `test_cmu` | CMU manual test (real photos, left and right hands) |

## Metrics

Fingertip identity (`tip_id_*`): each predicted tip is matched to its nearest *true*
fingertip. It counts as `correct` if that's its own finger, `swap` if it's another finger's
tip, and `far` if no tip is within 20 % of the hand size. Only hands with all 5 tips visible
are counted.

Errors are normalised by the keypoint box size (the hand's extent in the crop):
- `pck@0.1`: share of keypoints within 10 % of the hand size. `tip_*` uses the 5 fingertips only.
- `*_err_px`: mean error in crop pixels (192-px crops).

## Workflow

```bash
uv sync
uv run pytest                                            # pipeline unit tests

# 1. Pack crops into one file (big win on a spinning disk: ~18 -> 230 img/s for loading)
uv run python -m tbml.pack train --limit 16000
uv run python -m tbml.pack val test_frei --limit 1000
uv run python -m tbml.pack test_cmu

# 2. Train (uses packed files automatically when split + limit match)
uv run python -m tbml.train --name cpu_small --backbone mnv3_small \
    --train-limit 16000 --epochs 6 --workers 3 --threads 5

# 3. Evaluate on held-out sets, draw predictions (green = label, orange = prediction)
uv run python -m tbml.evaluate runs/cpu_small/best.pt --limit 1000 --vis
#    (--limit 1000 matches the packed test_frei; the full test_cmu pack serves any limit)

# 3b. Fingertip identity: plain argmax vs chain assignment vs finger ordering (tuned on val)
uv run python -m tbml.identity runs/cpu_small/best.pt

# 4. Export to ONNX, check parity, calibrate INT8, benchmark batch-1 CPU latency
uv run python -m tbml.export runs/cpu_small/best.pt --int8 --eval-limit 1000
```

Everything a run writes goes to `runs/<name>/` (git-ignored): `log.jsonl`, `best.pt`,
`last.pt`, `eval.json`, `pred_*.png`, `model.onnx`, `model.int8.onnx`, `export.json`.

## Your own typing sessions

The public datasets don't look like hands typing seen from above, so fine-tuning on your own sessions
matters most. `tbml.sessions` needs sessions recorded with a keyboard map (Keyboard tab); labels come
from the Label tool.

```bash
# The real score: on sessions with finger labels, does the model's fingertip nearest the pressed key
# belong to the labelled finger? Also how often the textbook finger was used, and how well presses
# with a non-textbook finger are flagged (precision / recall).
uv run python -m tbml.sessions eval data/sessions/<test ids> --model runs/colab_large/model.onnx

# Training labels from key presses (keep your test sessions out)
uv run python -m tbml.sessions autolabel data/sessions/* --model runs/colab_large/model.onnx \
    --name mine --exclude <test ids>

# Fine-tune: start from the GPU model, add the session labels (repeated 20x per epoch by default)
uv run python -m tbml.train --name ft --init runs/colab_large/best.pt --extra mine --epochs 3 --lr 2e-4
```

How a key press becomes a label. It never assumes the textbook finger, because people often use
another one:
1. A frame corrected in the Fingertips tab is used as is (weight 1).
2. Otherwise: the model's pose at the key-press frame, with the pressing fingertip moved onto the key.
   That's the finger from the Fingers tab if labelled (weight 1), else the model's fingertip nearest
   the key when it's clearly nearer than any other (weight 0.7). The hand's other confident points stay
   as pseudo-labels (weight 0.3); point weights scale the loss.
3. Presses with no clear pressing fingertip, unmapped keys and unusable frames are skipped.

Finding the hands without a detector (`tbml/pose.py`, same as `web/src/lib/handPose.ts`): start from a
box around the keys each hand types (at least 12 key widths), try 4 rotations (a top-down camera sees
fingers pointing any way), then re-crop upright (wrist -> middle knuckle) around the best result
twice. Frames are written to `data/sessions_frames/` (git-ignored, they show people).

The Colab notebook's section 8 runs all three steps on sessions uploaded to Drive.

### When the keyboard moves

Key positions are camera pixels from when the map was made, so a keyboard (or camera) that moved
makes them stale. Two ways this is handled:

- **Re-align by hand** (`web/src/lib/keyboardAlign.ts`, same maths in `tbml/align.py`): on the
  Keyboard page, *Re-align…*, then press a key and click where it is now. One key shifts the map; 2–3
  keys far apart also fit rotation and scale (least-squares, scale kept within 0.7–1.4). Tick *Split
  keyboard* and each half is fitted on its own (keys go to the half of the finger that presses them;
  thumb keys to the nearest half). In the Label tool, Shift+click where the current key really is does
  the same for one recording (saved in its labels.json); Alt+click moves just that key.
- **Automatic check** (`tbml/align.py`, run by `autolabel` and `eval`): at each press some fingertip is
  on the key, so the offset from the mapped key to the fingertips that most presses agree on is how far
  the keyboard slid (a vote, so the other fingers don't matter; a labelled finger counts 3x). Measured
  per half of a split map, in windows of `--window` presses (40) so a move mid-session shows up too.
  Under 0.35 keys: left alone (part of that is just where fingertips sit on a key). Larger and agreed
  on: the map is shifted. No agreement over 15+ presses: the map doesn't fit there and autolabel skips
  those presses. The report goes to `data/processed/sessions_<name>_mapcheck.json`; `--no-map-check`
  turns it off. `eval` never uses the finger labels for this (they are what's scored).

The automatic shift is only good to about 0.2 keys (it includes where fingertips sit on a key), so
re-aligning by hand still gives better labels; the check is the safety net for when you forget.
It also needs a decent model: with a weak one, too few presses agree and a correct map can be
reported as not fitting. Read the map check lines before trusting a run.

## On a GPU machine

**Google Colab (easiest):** open
[`colab_train.ipynb`](https://colab.research.google.com/github/8coolguy/typing-buddy-v2/blob/main/ml/colab_train.ipynb)
in Colab and run the cells top to bottom; the first cell explains the one-time setup (T4 runtime,
a read-only GitHub token in Colab Secrets). It caches the packed data and saves checkpoints to
Google Drive, so after a disconnect you rerun the notebook and training continues.

**Any other CUDA machine:** point torch at a CUDA wheel index in `pyproject.toml` (see the comment
there), then train on the full set: drop `--train-limit`, or pack a bigger limit. Use
`--backbone mnv3_large --batch 64 --epochs 40 --workers 8`. The device is picked automatically
(`--device cuda` to force it).

**Resuming:** `last.pt` holds the optimizer, schedule and step, and is saved after every epoch and
when `--max-minutes` stops a run. Rerun the same command with `--resume` to continue; keep
`--epochs`, `--batch` and `--train-limit` unchanged so the schedule lines up.

**Note:** pack files are pickles. Only load ones this project wrote.

## Results log

### 2026-12-17: `colab_large`, first GPU run (Colab T4)

Setup: `mnv3_large`, 192 px, full train set (~125.6k crops), 15 epochs, batch 64, 2 CPU workers.

| split | pck@0.1 | tip pck@0.1 | tip pck@0.2 | tip err (px @192) | tip id right / swap / far |
|---|---|---|---|---|---|
| val | – | 0.827 | – | 9.5 | 84.8 / 12.5 / 2.8 % |
| test_frei | 0.818 | 0.750 | 0.877 | 12.8 | 76.0 / 19.1 / 4.9 % |
| test_cmu | 0.563 | 0.533 | 0.713 | 22.6 | 56.4 / 28.7 / 14.8 % |

Against `cpu_small` on test_frei: tip pck@0.1 0.483 -> 0.750, tip error 26.4 -> 12.8 px, right
finger 48.9 -> 76.0 %. On CMU: 0.352 -> 0.533 and 37.7 -> 56.4 %. Chain assignment now tunes to
a no-op (1 peak per channel = plain argmax) and finger ordering costs 5-9 points, so neither
helps this model. Swaps (19 % FreiHAND, 29 % CMU) are still the main identity error.

### 2026-12-16: `cpu_small`, a CPU pipeline check (not a tuned model)

Machine: i7-4700MQ (Haswell, 4 cores, AVX2, **no VNNI**), 7 GB RAM, spinning disk, no GPU.
Setup: `mnv3_small`, 192 px input, 16k-crop train subset, 6 epochs, batch 32. Training took
73 min (~23 img/s).

| split | pck@0.1 | tip pck@0.1 | tip pck@0.2 | tip err (px @192) |
|---|---|---|---|---|
| val (FreiHAND held-out poses) | 0.628 | 0.503 | – | 23.4 |
| test_frei (unseen subjects, 1000) | 0.557 | 0.483 | 0.651 | 26.4 |
| test_cmu (real photos, 846) | 0.340 | 0.352 | 0.536 | 32.8 |

Val improved every epoch, so the model is still under-trained. More data and epochs on a
GPU is the obvious next step. CMU is far harder than FreiHAND (real scenes, occlusion, both
hands). Typical errors: fingertips swapped between neighbouring fingers, and self-occluded
hands.

Batch-1 latency on the same CPU (4 threads):

| runtime | p50 | p95 | tip pck@0.1 |
|---|---|---|---|
| PyTorch FP32 | 12.9 ms | 13.4 ms | 0.483 |
| ONNX Runtime FP32 | 5.0 ms | 11.6 ms | 0.483 (max abs diff vs PyTorch 1.4e-6) |
| ONNX Runtime INT8 (static QDQ) | 5.2 ms | 12.6 ms | **0.058, broken** |

**INT8 findings.** Post-training static quantisation destroys accuracy for this model, and it
isn't faster on this CPU anyway. What was tried (all on test_frei):
- MinMax, percentile and entropy calibration: tip pck@0.1 stays at 0.06–0.14.
- `reduce_range` and u8u8 to rule out u8s8 saturation on non-VNNI x86: no fix.
- Head kept in FP32; backbone-only or decoder-only INT8; mixed precision keeping the
  lowest-SQNR nodes in FP32: no fix.

A per-tensor SQNR pass (`onnxruntime.quantization.qdq_loss_debug`) shows the damage starts
at the very first layers:
- First conv output: 16 dB.
- First block's ReLU: 6.7 dB from quantising that tensor alone.
- Its squeeze-excite branch: 0 dB.

That's the known MobileNetV3 PTQ problem: per-channel activation ranges spread widely after
BN folding, so one 8-bit scale per tensor can't fit them all. Fixes to try when an edge target
needs INT8:
- Quantisation-aware training (QAT).
- Cross-layer equalisation.
- A quantisation-friendly backbone (ReLU, no squeeze-excite: MobileNetV2 or "minimalistic"
  MobileNetV3).

Also benchmark on hardware with fast int8 dot products (VNNI, ARM dotprod). On this
Haswell, FP32 ONNX Runtime is the right choice.

### 2026-12-16: fingertip identity on `cpu_small`

Can each fingertip be named, i.e. thumb/index/middle/ring/pinky? The model outputs one heatmap
per joint, so every tip comes with a name. How often is the name right?

| test_frei (1000) | right finger | swap | far | tip pck@0.1 |
|---|---|---|---|---|
| plain argmax | 48.9 % | 41.4 % | 9.7 % | 0.483 |
| `chain` (Hungarian on tip candidates vs each finger's joint chain) | 49.9 % | 36.5 % | 13.6 % | 0.468 |
| `order` (re-sort index..pinky by knuckle angle around wrist) | 47.0 % | 43.3 % | 9.7 % | 0.466 |
| `chain+order` | 47.5 % | 38.9 % | 13.6 % | 0.447 |

CMU shows the same pattern: argmax 37.7 % right, `chain` 39.1 %. Parameters were tuned on
val (`beta 0.5, ratio 1.1, 3 peaks/channel`). Results are in `runs/cpu_small/identity.json`.
Ordering doesn't help even on the ~64 % (FreiHAND) / 75 % (CMU) of hands whose true tips are
in knuckle order.

**Why the fixes barely help.** 77 % of swaps (on both test sets) are **duplicates**: two
fingers' heatmaps peak on the same tip, and the skipped finger gets no peak anywhere. Only
23 % are clean permutations that re-sorting could fix. Neighbouring true tips sit only
~0.15 of the hand size apart, about 4 heatmap cells at stride 4, so with sigma 2 the targets
overlap. So the fix belongs in the model and training, not in post-processing:
- Train longer and on more data (val was still improving).
- Finer output: stride 2, or a larger input, so adjacent tips are more cells apart. A smaller
  sigma for tips helps too.
- Online hard keypoint mining (weight the worst joints in each batch). Add a loss term that
  penalises two tip channels peaking on the same spot.
- On video: tracking from the previous frame (a duplicate rarely appears in every frame).

`chain` stays available (`tbml.postprocess.chain_assign`) as a small gain in swaps but isn't
on by default: it trades swaps for "far" errors.
