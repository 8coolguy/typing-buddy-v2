# Recording sync test

Checks that video time and key-press times in a recorded session line up. A fake camera plays a
video whose every frame shows its frame number as 12 black/white squares. The test types a quote
while recording, reads the frame number and capture time of every frame the page sees, then decodes
the recorded video and matches frames by number.

```bash
cd web && npm run dev                                   # in another terminal
cd ml
uv run python ../web/tests/sync/counter.py /tmp/c60.y4m 1500 60     # 25 s, 60 fps counter video
mkdir -p /tmp/sync && cd ../web/tests/sync && npm i --no-save playwright && npx playwright install chromium
node sync.mjs - /tmp/c60.y4m /tmp/sync
cd ../../../ml && uv run python ../web/tests/sync/analyze.py /tmp/sync
```

`offset` should be within about 1 ms of 0 (WebM timestamps have 1 ms resolution).

Results (2026-12-18, headless Chromium, fake camera): schema v1 timing was off by -52 to -58 ms
(video lagged the key log); with schema v2 the median offset is 0.5 ms at 60 fps and 30 fps, with
no dropped source frames.
