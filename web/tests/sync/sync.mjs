import { chromium } from "playwright";
import fs from "node:fs";
// Usage: node sync.mjs <unused> <counter.y4m> <out dir>   (dev server on http://localhost:5173, playwright installed)
const [, y4m, out] = process.argv.slice(2);
const browser = await chromium.launch({ args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${y4m}`] });
const ctx = await browser.newContext({ acceptDownloads: true, viewport: { width: 1400, height: 900 } });
const page = await ctx.newPage();
const errors = []; page.on("pageerror", (e) => errors.push(String(e)));
await page.goto("http://localhost:5173/#/");
await page.locator(".quote").waitFor();
const short = page.getByRole("button", { name: /short/i }); if (await short.count()) await short.first().click();
await page.getByRole("button", { name: "Turn camera on" }).click();
await page.waitForTimeout(1500);
await page.getByLabel(/Record each quote/).check();
await page.waitForTimeout(300);
await page.getByLabel(/auto-download/).check();
// Probe: read the frame counter of every presented frame, with its captureTime; and every keydown timeStamp.
await page.evaluate(() => {
  const v = document.querySelector("video");
  const c = document.createElement("canvas"); c.width = 480; c.height = 272;
  const g = c.getContext("2d", { willReadFrequently: true });
  window.__probe = { frames: [], keys: [] };
  const cb = (now, md) => {
    g.drawImage(v, 0, 0, 480, 272);
    let val = 0;
    for (let b = 0; b < 12; b++) { const p = g.getImageData(b * 40 + 15, 115, 10, 10).data; let s = 0; for (let i = 0; i < p.length; i += 4) s += p[i]; if (s / 100 > 128) val |= 1 << b; }
    window.__probe.frames.push({ c: val, captureTime: md.captureTime ?? null, edt: md.expectedDisplayTime, now, pf: md.presentedFrames });
    v.requestVideoFrameCallback(cb);
  };
  v.requestVideoFrameCallback(cb);
  window.addEventListener("keydown", (e) => window.__probe.keys.push({ key: e.key, ts: e.timeStamp }), true);
});
await page.waitForTimeout(1500);
await page.evaluate(() => document.activeElement?.blur());
const text = (await page.locator(".quote").textContent()).trim();
console.log("typing", text.length, "chars");
const t0 = Date.now();
for (const ch of text) {
  const k = ch === " " ? "Space" : ch;
  await page.keyboard.down(k); await page.waitForTimeout(70); await page.keyboard.up(k);
  await page.waitForTimeout(20 + Math.random() * 60);
}
console.log("typed in", Date.now() - t0, "ms");
const dl = page.waitForEvent("download", { timeout: 8000 }).catch(() => null);
await page.waitForTimeout(2500); await page.screenshot({ path: `${out}/end.png` }); console.log("stats:", await page.locator(".stats").textContent(), "sessions:", await page.locator(".sessions li").count());
const d = await dl; if (d) await d.saveAs(`${out}/session.zip`); else console.log("NO DOWNLOAD");
fs.writeFileSync(`${out}/probe.json`, JSON.stringify(await page.evaluate(() => window.__probe)));
console.log("errors:", errors); await browser.close();
