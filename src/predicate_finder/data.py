"""Load openFDA bulk files into small typed records."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"

# openFDA field spec (https://open.fda.gov/fields/deviceclass.yaml) documents ids 1-4.
SUBMISSION_TYPES = {"1": "510(k)", "2": "PMA", "3": "Contact FDA", "4": "510(k) exempt"}
# Review panels (advisory committees), 21 CFR parts 862-892 plus medical genetics.
PANEL_NAMES = {
    "AN": "Anesthesiology", "CV": "Cardiovascular", "CH": "Clinical Chemistry", "DE": "Dental",
    "EN": "Ear, Nose and Throat", "GU": "Gastroenterology and Urology", "HO": "General Hospital",
    "HE": "Hematology", "IM": "Immunology", "MI": "Microbiology", "NE": "Neurology",
    "OB": "Obstetrics and Gynecology", "OP": "Ophthalmic", "OR": "Orthopedic", "PA": "Pathology",
    "PM": "Physical Medicine", "RA": "Radiology", "SU": "General and Plastic Surgery",
    "TX": "Clinical Toxicology", "MG": "Medical Genetics",
}
CLASS_LABELS = {"1": "Class I", "2": "Class II", "3": "Class III", "U": "Unclassified",
                "N": "Not classified", "F": "HDE"}


@dataclass(frozen=True)
class Clearance:
    k_number: str
    decision_date: str  # YYYY-MM-DD
    decision_code: str
    device_name: str
    applicant: str
    product_code: str
    clearance_type: str


@dataclass(frozen=True)
class ProductCode:
    product_code: str
    device_name: str
    definition: str
    device_class: str
    regulation_number: str
    review_panel: str
    medical_specialty: str
    submission_type_id: str
    implant: bool
    life_sustaining: bool
    third_party: bool


def _iso(date: str) -> str:
    date = date.strip()
    if len(date) == 8 and date.isdigit():
        return f"{date[:4]}-{date[4:6]}-{date[6:]}"
    return date


def _raw_file(prefix: str) -> Path:
    files = sorted(RAW.glob(f"{prefix}-*.json"))
    if not files:
        raise FileNotFoundError(f"no {prefix} files in {RAW}; run scripts/download.py")
    return files[0]


def load_clearances(use_cache: bool = True) -> list[Clearance]:
    cache = CACHE / "clearances.jsonl"
    if use_cache and cache.exists():
        with open(cache) as fh:
            return [Clearance(**json.loads(line)) for line in fh]
    rows: list[Clearance] = []
    for path in sorted(RAW.glob("510k-*.json")):
        for r in json.loads(path.read_text())["results"]:
            code = (r.get("product_code") or "").strip().upper()
            k = (r.get("k_number") or "").strip().upper()
            name = " ".join((r.get("device_name") or "").split())
            date = _iso(r.get("decision_date") or "")
            if not (code and k and name and date):
                continue
            rows.append(Clearance(
                k_number=k, decision_date=date,
                decision_code=(r.get("decision_code") or "").strip(),
                device_name=name,
                applicant=" ".join((r.get("applicant") or "").split()),
                product_code=code,
                clearance_type=(r.get("clearance_type") or "").strip(),
            ))
    rows.sort(key=lambda c: (c.decision_date, c.k_number))
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as fh:
        for c in rows:
            fh.write(json.dumps(asdict(c)) + "\n")
    return rows


def load_product_codes() -> dict[str, ProductCode]:
    data = json.loads(_raw_file("classification").read_text())["results"]
    out: dict[str, ProductCode] = {}
    for r in data:
        code = (r.get("product_code") or "").strip().upper()
        if not code:
            continue
        out[code] = ProductCode(
            product_code=code,
            device_name=" ".join((r.get("device_name") or "").split()),
            definition=" ".join((r.get("definition") or "").split()),
            device_class=(r.get("device_class") or "").strip().upper(),
            regulation_number=(r.get("regulation_number") or "").strip(),
            review_panel=(r.get("review_panel") or "").strip(),
            medical_specialty=(r.get("medical_specialty_description") or "").strip(),
            submission_type_id=(r.get("submission_type_id") or "").strip(),
            implant=r.get("implant_flag") == "Y",
            life_sustaining=r.get("life_sustain_support_flag") == "Y",
            third_party=r.get("third_party_flag") == "Y",
        )
    return out


def split_by_date(rows: list[Clearance], cutoff: str) -> tuple[list[Clearance], list[Clearance]]:
    """Records decided strictly before cutoff, and on/after cutoff."""
    return ([r for r in rows if r.decision_date < cutoff],
            [r for r in rows if r.decision_date >= cutoff])
