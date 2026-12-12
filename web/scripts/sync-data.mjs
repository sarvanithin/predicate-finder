// Copy results JSON written by the Python scripts into web/data/results.
// On Vercel only the web/ folder is uploaded, so the committed copy is used.
import { copyFileSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const src = join(here, "..", "..", "results");
const dst = join(here, "..", "data", "results");
if (existsSync(src)) {
  mkdirSync(dst, { recursive: true });
  for (const f of readdirSync(src).filter((f) => f.endsWith(".json"))) {
    copyFileSync(join(src, f), join(dst, f));
    console.log(`synced ${f}`);
  }
} else {
  console.log("no ../results folder; using committed web/data/results");
}
