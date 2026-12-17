// Copy an exported ONNX model into public/ so the Model page can load it.
// Usage: npm run copy-model [-- path/to/model.onnx]   (default: the CPU test run)
import { copyFileSync, mkdirSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const src = resolve(process.argv[2] ?? resolve(here, "../../ml/runs/cpu_small/model.onnx"));
const dst = resolve(here, "../public/models/fingertips.onnx");
mkdirSync(dirname(dst), { recursive: true });
copyFileSync(src, dst);
console.log(`copied ${src} -> ${dst} (${(statSync(dst).size / 1e6).toFixed(1)} MB)`);
