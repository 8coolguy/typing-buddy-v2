# Typing Buddy v2

A typing coach that watches your hands. v1 (OpenCV colour blobs) could tell which key was
pressed but not reliably which finger pressed it. v2 trains its own fingertip landmark model,
checks whether the *expected* finger moved around each keydown, and serves the model both
hosted (GPU) and on edge devices.

| Folder | What |
|---|---|
| `web/` | React + TypeScript + Vite typing app. Quotes, live WPM/accuracy, finger hints, and optional camera recording of each quote for the dataset. |
| `ml/` | Python (uv) data pipeline for the landmark model: dataset download scripts, conversion to a common 21-keypoint JSONL format, visualisation. See [`ml/data/README.md`](ml/data/README.md). |

## Run the web app

```bash
cd web
npm install
npm run dev
```

Typing: just start typing. `Esc` picks a new quote; `Enter` after finishing goes to the next one.

### Recording sessions for training/testing

1. Turn the camera on, tick **Record each quote**, set a participant ID and camera placement.
2. Each quote is recorded from the moment it appears until 0.5 s after the last key.
3. Download the session zip and unzip it into `ml/data/sessions/` (git-ignored). Each session has:
   - `video.webm` – raw (unmirrored) camera video
   - `keystrokes.json` – every keydown/keyup with `t_ms` on the video clock, the target
     character, expected finger, the finger that owns the pressed key, and correctness; plus
     per-frame timestamps from `requestVideoFrameCallback` for frame/key alignment
   - `meta.json` – camera settings, placement, participant, quote, result

Video never leaves the browser unless you download it. Get consent before recording anyone
else (see the consent notes in `ml/data/README.md`).

## Data for the landmark model

```bash
cd ml
uv sync
uv run python scripts/download_freihand.py
uv run python scripts/download_cmu_hands.py
uv run python scripts/convert_to_common.py --help
```

Licensing: the public hand-keypoint datasets used to bootstrap (FreiHAND, CMU Panoptic, …)
are **non-commercial**. Models trained on them are research prototypes. A shippable model
needs our own consented typing footage. Details are in `ml/data/README.md`.

## Quotes

`web/public/data/quotes.json` comes from [quotable-io/data](https://github.com/quotable-io/data)
(MIT per its package.json). Regenerate with `node web/scripts/fetch-quotes.mjs`.
Quotes containing non-ASCII characters are dropped, and curly quotes/dashes are converted to ASCII.
