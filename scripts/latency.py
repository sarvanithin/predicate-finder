"""Measure latency of the deployed /api/search endpoint. Writes results/latency.json.

  python scripts/latency.py https://predicate-finder.vercel.app --n 200
Queries are a fixed random sample of held-out test device names (data/cache/parity_queries.json).
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def get(url: str) -> tuple[float, dict]:
    t = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "predicate-finder-latency/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.load(resp)
    return (time.perf_counter() - t) * 1000, body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    queries = json.loads((ROOT / "data" / "cache" / "parity_queries.json").read_text())["queries"]
    sample = random.Random(args.seed).sample(queries, args.n)
    base = args.base_url.rstrip("/") + "/api/search?k=5&q="
    first_ms, _ = get(base + urllib.parse.quote("cold start probe"))
    client, server = [], []
    for q in sample:
        ms, body = get(base + urllib.parse.quote(q))
        client.append(ms)
        server.append(body["took_ms"])
    p = lambda xs, q: round(float(np.percentile(xs, q)), 1)  # noqa: E731
    out = {
        "url": args.base_url, "n": args.n,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "client_ms": {"p50": p(client, 50), "p95": p(client, 95)},
        "server_ms": {"p50": p(server, 50), "p95": p(server, 95)},
        "cold_start_ms": round(first_ms, 1),
        "note": "Sequential requests from one client; client_ms includes network round trip. "
                "cold_start_ms is the first request of the run and is only cold if the function was idle.",
    }
    (ROOT / "results" / "latency.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
