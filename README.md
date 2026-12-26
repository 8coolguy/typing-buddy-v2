# Typing Buddy v2

A typing coach that watches your hands. v1 (OpenCV colour blobs) could tell which key was
pressed but not reliably which finger pressed it. v2 trains its own fingertip landmark model,
checks whether the *expected* finger moved around each keydown, and serves the model both
hosted (GPU) and on edge devices.

| Folder | What |
|---|---|
| `web/` | React + TypeScript + Vite typing app. Quotes, live WPM/accuracy, finger hints, and optional camera recording of each quote for the dataset. |
| `server/` | Accounts: sign up / sign in with Google or X (Hono + Better Auth + SQLite). See [`server/README.md`](server/README.md). |
| `ml/` | Python (uv) data pipeline for the landmark model: dataset download scripts, conversion to a common 21-keypoint JSONL format, visualisation. See [`ml/data/README.md`](ml/data/README.md). |

## Run the web app

```bash
cd web
npm install
npm run dev
```

For accounts, also run the server in another terminal (`cd server && npm run dev`, first-time setup
in [`server/README.md`](server/README.md)). Vite proxies `/api` to it. Without it the app still
works; the **Sign in** menu just says sign-in isn't available.

Typing: just start typing. `Esc` picks a new quote; `Enter` after finishing goes to the next one.

### Learn: the curriculum

The **Learn** tab (`#/learn`) teaches touch typing without letter-by-letter drills, in four stages:

1. **Common pairs**: the most frequent English bigrams (th he in er an, then re on at en nd, …), five per unit
2. **Common chunks**: trigrams and word pieces (the and ing, tion sion ent, con pro com per, …) and the 100 most common words
3. **Punctuation**: capitals, commas, apostrophes, ? and !, quotation marks, ; and :, hyphens, parentheses
4. **Real text**: short and long quotes

Stages 1 and 2 end with a review unit that mixes all their pairs or chunks. Drill words and sentences come from the quotes corpus, favouring common
words. Each unit shows its pairs with the fingers that type them and whether the motion alternates
hands, stays on one hand, or repeats one finger. Practice rounds are warm-ups; the **test** gives
accuracy, WPM and a **textbook score**: the share of key presses made with the textbook finger.
A test passes at 95% accuracy and an 80% textbook score (thresholds in `web/src/lib/curriculum.ts`,
`PASS`).

The textbook score needs the camera on, a fingertip model in `web/public/models/` and a keyboard map
(Keyboard tab). At each keydown the frame is grabbed and the model checks which fingertip is on the
pressed key (`web/src/lib/technique.ts`). Presses where it can't tell (hand not found, two fingers
equally close) don't count. If fewer than half the presses, or fewer than 10, are attributed, the
score is shown but doesn't decide the pass. Without the camera, tests pass on accuracy alone.

Signed in, every round is saved (server table `lesson_attempt`). The **Progress** view shows lessons
complete, best speed, and average speed, accuracy and textbook score over all tests (with the last 10
for comparison), test scores and speed over time, weak pairs and fingers, and recent tests. The Learn
sidebar shows the headline numbers.

`npm test` (in `web/`) checks every unit's drills: typeable, focus present, no repeated words.

### Mapping your keyboard (any layout, including split)

Open the **Keyboard** tab with the camera where you'll record. Press a key, then click its centre in
the picture; drag a dot to move it. Map the keys you type with on every part of the keyboard (both
halves of a split board, thumb keys). Tick "Add as another position" for a key that sends the same
code from two places (e.g. Space on both thumbs). Select a dot to change which finger should press it:
the Type page then expects that finger. The map is saved in the browser and into every session
recorded afterwards (`meta.json` `keyboard_map`); export it as `keyboard_map.json` to reuse. Remap
whenever the camera or keyboard moves: positions are in camera pixels.

Signed in, **Saved to your account** on the Keyboard tab keeps named setups (e.g. "Desk split board",
"Laptop"): save the current map, save changes back to the one you loaded, or load another on any
device. The working map stays in the browser; loading a saved setup replaces it.

### Recording sessions for training/testing

1. Turn the camera on, tick **Record each quote**, set a participant ID and camera placement.
2. Each quote is recorded from the moment it appears until 0.5 s after the last key.
3. Download the session zip and unzip it into `ml/data/sessions/` (git-ignored). Each session has:
   - `video.webm` – raw (unmirrored) camera video
   - `keystrokes.json` – every keydown/keyup with `t_ms` on the video clock (video time = `t_ms / 1000`,
     accurate to about 1 ms; see `web/tests/sync`), the target
     character, expected finger, the finger that owns the pressed key, and correctness; plus
     per-frame timestamps from `requestVideoFrameCallback` for frame/key alignment
   - `meta.json` – camera settings, placement, participant, quote, result

### Labelling which finger pressed each key

Open the **Label** tab (`#/label`) and drop a session zip. The video jumps to each key press.
Pick the finger with home-row shortcuts: left hand `a s d f v` (pinky→thumb), right hand
`n j k l ;` (thumb→pinky). `Enter` accepts the usual finger for that key, `x` marks "can't
tell", `space` replays the press in slow motion, and `←/→` step one frame. Labels autosave in
the browser. **Export labels.json** and put it next to `keystrokes.json` in the session folder:

```json
{ "schema_version": 1, "session_id": "...", "labeler": "p01", "updated_at": "...",
  "labels": [ { "event_index": 0, "t_ms": 757.4, "key": "x", "code": "KeyX",
                "finger": "L_index", "status": "labeled",
                "expected_finger": "R_middle", "key_finger": "L_ring" } ] }
```

`event_index` indexes `keystrokes.json` `events`. `status` is `labeled` or `ambiguous`
(`finger: null`). A zip that already contains `labels.json` resumes from it.

Video never leaves the browser unless you download it. Get consent before recording anyone
else (see the consent notes in `ml/data/README.md`).

### Correcting fingertips (training labels)

In the Label tool's **Fingertips** tab the model's 21 points per hand are drawn on each key-press
frame. Drag wrong points; right-click a point to mark it hidden or unsure. Press the finger key
(`a s d f v` / `n j k l ;`) for the finger that actually pressed, then `p` to put that fingertip on
the key (needs a keyboard map), `Enter` to save and move on, `u` for an unusable frame, `m` to re-run
the model. Corrections are saved in `labels.json` under `keypoints` (schema 2). `ml/README.md`
("Your own typing sessions") turns sessions into training labels and measures the real score.

## Try the model live

The **Model** tab (`#/model`) runs an exported fingertip model on your webcam in the browser
(onnxruntime-web, WASM, about 20-35 ms per frame on a laptop). Copy a model in first; models are
git-ignored because they are trained on non-commercial data:

```bash
cd web
npm run copy-model                                # ml/runs/cpu_small/model.onnx by default
npm run copy-model -- ../ml/runs/gpu_large/model.onnx
```

You can also load any `.onnx` from disk with **Load .onnx...** on the page. **Hands: Both** (the
default) gives each hand its own box on its side of the frame; **One** uses a single centred box.
Put each hand in its box: the model only sees the boxes (it has no hand detector yet). With
**Follow hands** on, each box re-centres on its hand every frame at 1.5x the hand's size, matching
how training crops were made, and stays in its own zone so both boxes can't lock onto one hand.
The crops run one at a time (batch 1): in onnxruntime-web a batch of 2 was about 2x slower.

The camera only works on `localhost` or https. To use it from another computer, either:
- run `npm run dev:https` as well (port 5174, self-signed certificate: accept the browser warning
  once) and open `https://<this machine's IP>:5174/`, or
- tunnel: `ssh -L 5173:localhost:5173 <this machine>`, then open `http://localhost:5173/#/model`.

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
