import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CLASSIFICATION = [
    {"product_code": "DQO", "device_name": "Catheter, Intravascular, Diagnostic",
     "definition": "", "device_class": "2", "regulation_number": "870.1200",
     "review_panel": "CV", "medical_specialty_description": "Cardiovascular",
     "submission_type_id": "1", "implant_flag": "N", "life_sustain_support_flag": "N",
     "third_party_flag": "Y"},
    {"product_code": "NBW", "device_name": "System, Test, Blood Glucose, Over The Counter",
     "definition": "For measuring glucose in capillary blood", "device_class": "2",
     "regulation_number": "862.1345", "review_panel": "CH",
     "medical_specialty_description": "Clinical Chemistry", "submission_type_id": "1",
     "implant_flag": "N", "life_sustain_support_flag": "N", "third_party_flag": "N"},
    {"product_code": "QAS", "device_name": "Radiological Computer-Assisted Triage Software",
     "definition": "", "device_class": "2", "regulation_number": "892.2080",
     "review_panel": "RA", "medical_specialty_description": "Radiology",
     "submission_type_id": "1", "implant_flag": "N", "life_sustain_support_flag": "N",
     "third_party_flag": "N"},
    {"product_code": "LWS", "device_name": "Defibrillator, Implantable",
     "definition": "", "device_class": "3", "regulation_number": "870.3610",
     "review_panel": "CV", "medical_specialty_description": "Cardiovascular",
     "submission_type_id": "2", "implant_flag": "Y", "life_sustain_support_flag": "Y",
     "third_party_flag": "N"},
]

CLEARANCES = [
    ("K190001", "20190105", "SESE", "Angiographic Catheter", "Acme Medical", "DQO"),
    ("K190002", "20190601", "SESE", "Diagnostic Catheter 5F", "Beta Inc", "DQO"),
    ("K200003", "20200210", "SESE", "GlucoCheck Blood Glucose Monitoring System", "Gamma LLC", "NBW"),
    ("K210004", "20210301", "SESE", "Blood Glucose Test Strips", "Gamma LLC", "NBW"),
    ("DEN990001", "20180213", "DENG", "TriageView", "Delta AI", "QAS"),
    ("K220005", "20220405", "SESE", "Stroke Triage Software", "Delta AI", "QAS"),
    ("K240006", "20240110", "SESE", "Blood Glucose Meter", "Epsilon", "NBW"),
    ("K230007", "", "SESE", "Missing date", "Zeta", "DQO"),
]


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    import predicate_finder.data as data

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "classification-x.json").write_text(json.dumps({"results": CLASSIFICATION}))
    rows = [{"k_number": k, "decision_date": d, "decision_code": dc, "device_name": n,
             "applicant": a, "product_code": c, "clearance_type": "Traditional"}
            for k, d, dc, n, a, c in CLEARANCES]
    (raw / "510k-x.json").write_text(json.dumps({"results": rows}))
    (raw / "manifest.json").write_text(json.dumps({
        "download_date": "2026-12-12",
        "endpoints": {"510k": {"export_date": "2026-12-07"}, "classification": {}}}))
    monkeypatch.setattr(data, "RAW", raw)
    monkeypatch.setattr(data, "CACHE", tmp_path / "cache")
    return raw
