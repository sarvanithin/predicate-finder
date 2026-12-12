import { readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { Engine } from "./engine";
import type { RawIndex } from "./types";

let cached: Engine | null = null;

export function readIndex(path: string): RawIndex {
  return JSON.parse(gunzipSync(readFileSync(path)).toString("utf8")) as RawIndex;
}

/** Lazily build the engine once per server instance. */
export function getEngine(): Engine {
  if (!cached) cached = new Engine(readIndex(join(process.cwd(), "data", "index.json.gz")));
  return cached;
}
