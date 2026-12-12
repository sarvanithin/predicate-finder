"""Download openFDA device classification and 510(k) bulk files into data/raw.

Source: https://open.fda.gov/data/downloads/ (public domain, CC0).
The manifest at https://api.fda.gov/download.json lists the current partitions.
"""
from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

MANIFEST_URL = "https://api.fda.gov/download.json"
ENDPOINTS = ("classification", "510k")
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def fetch(url: str, dest: Path) -> None:
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(MANIFEST_URL, timeout=60) as resp:
        manifest = json.load(resp)
    meta: dict[str, dict] = {"download_date": date.today().isoformat(), "endpoints": {}}
    for name in ENDPOINTS:
        info = manifest["results"]["device"][name]
        files = []
        for part in info["partitions"]:
            url = part["file"]
            zpath = RAW / url.rsplit("/", 1)[1]
            if not zpath.exists():
                fetch(url, zpath)
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():
                    if not member.endswith(".json") or "/" in member or ".." in member:
                        continue
                    target = RAW / f"{name}-{member}"
                    if not target.exists():
                        with zf.open(member) as src, open(target, "wb") as out:
                            out.write(src.read())
                    files.append(target.name)
        meta["endpoints"][name] = {
            "export_date": info.get("export_date"),
            "total_records": info.get("total_records"),
            "files": files,
        }
    (RAW / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
