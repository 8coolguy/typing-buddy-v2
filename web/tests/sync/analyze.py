"""Compare frame counters in the recorded video with the page's capture times.
Usage (from ml/): uv run python ../web/tests/sync/analyze.py <dir with session.zip + probe.json>"""
import json, sys, zipfile, io, os, tempfile, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); from counter import read
d = sys.argv[1]
z = zipfile.ZipFile(f"{d}/session.zip"); names = z.namelist()
get = lambda suffix: z.read([n for n in names if n.endswith(suffix)][0])
ks, meta = json.loads(get("keystrokes.json")), json.loads(get("meta.json"))
tmp = tempfile.mktemp(suffix=".webm"); open(tmp, "wb").write(get("video.webm"))
cap = cv2.VideoCapture(tmp); vid = []
while True:
    ok, img = cap.read()
    if not ok: break
    vid.append((cap.get(cv2.CAP_PROP_POS_MSEC), read(img)))
pts = np.array([p for p, _ in vid]); cnt = np.array([c for _, c in vid])
probe = json.load(open(f"{d}/probe.json"))
downs = [e for e in ks["events"] if e["type"] == "down"]
start_perf = probe["keys"][0]["ts"] - downs[0]["t_ms"]
print("camera settings:", meta.get("camera", meta.get("camera_settings")))
print(f"video: {len(vid)} frames, {pts[-1]/1000:.2f}s, {len(vid)/(pts[-1]/1000):.1f} fps; median frame gap {np.median(np.diff(pts)):.1f} ms, max {np.diff(pts).max():.1f} ms")
dc = np.diff(cnt) % 4096
print(f"counter steps in video: {dict(zip(*np.unique(dc, return_counts=True)))}  (1 = no dropped source frame)")
lf = np.array([f["t_ms"] for f in ks["frames"]])
print(f"logged frames: {len(lf)}, median gap {np.median(np.diff(lf)):.1f} ms, max {np.diff(lf).max():.1f} ms")
# offset: same counter value, page capture time (relative to recorder start) vs video pts
offs = []
pmap = {}
for f in probe["frames"]:
    t = (f["captureTime"] if f["captureTime"] is not None else f["edt"]) - start_perf
    pmap.setdefault(f["c"], t)
for p, c in vid:
    if c in pmap: offs.append(pmap[c] - p)
offs = np.array(offs)
print(f"captureTime has value: {probe['frames'][5]['captureTime'] is not None}")
print(f"offset (event clock - video time) over {len(offs)} matched frames: median {np.median(offs):.1f} ms, p5 {np.percentile(offs,5):.1f}, p95 {np.percentile(offs,95):.1f}")
ikis = np.diff([e["t_ms"] for e in downs])
print(f"typed: {len(downs)} keydowns, median inter-key {np.median(ikis):.0f} ms")
