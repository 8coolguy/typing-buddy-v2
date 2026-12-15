// Downloads the Quotable dataset (MIT, https://github.com/quotable-io/data)
// and writes a trimmed copy to public/data/quotes.json for the typing app.
import { writeFile } from "node:fs/promises";

const SOURCE = "https://raw.githubusercontent.com/quotable-io/data/master/data/quotes.json";
const OUT = new URL("../public/data/quotes.json", import.meta.url);

const res = await fetch(SOURCE);
if (!res.ok) throw new Error(`Fetch failed: ${res.status} ${res.statusText}`);
const raw = await res.json();

const seen = new Set();
const quotes = [];
for (const q of raw) {
  // Normalise typographic characters so every quote is typeable on a plain keyboard.
  const text = String(q.content ?? "")
    .replace(/[‘’]/g, "'")
    .replace(/[“”]/g, '"')
    .replace(/[–—]/g, "-")
    .replace(/…/g, "...")
    .replace(/\s+/g, " ")
    .trim();
  if (!text || !/^[\x20-\x7E]+$/.test(text) || seen.has(text)) continue;
  seen.add(text);
  quotes.push({ id: q._id, text, author: q.author ?? "Unknown", tags: q.tags ?? [] });
}

await writeFile(OUT, JSON.stringify({ source: SOURCE, license: "MIT", count: quotes.length, quotes }));
console.log(`Wrote ${quotes.length} quotes (from ${raw.length}) to ${OUT.pathname}`);
