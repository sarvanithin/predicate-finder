import type { RawIndex } from "@/lib/types";

export const FIXTURE: RawIndex = {
  version: 1,
  source: { export_date: "2026-12-07", download_date: "2026-12-12", cutoff: null, n_records: 7, n_codes: 4, max_decision_date: "2023-05-01" },
  params: { k1: 1.2, b: 0.75, knn_k: 50, alpha: 8, class_strong: 0, class_weak: 0.5, class_threshold: 0.5, class_k: 50, prior_eps: 1e-6 },
  codes: [
    { c: "DQO", n: 3, dn: null, name: "Catheter, Intravascular, Diagnostic", def: "", cls: "2", reg: "870.1200", panel: "CV", spec: "Cardiovascular", sub: "1", imp: 0, ls: 0, tp: 1 },
    { c: "LWS", n: 0, dn: null, name: "Defibrillator, Implantable", def: "", cls: "3", reg: "870.3610", panel: "CV", spec: "Cardiovascular", sub: "2", imp: 1, ls: 1, tp: 0 },
    { c: "NBW", n: 2, dn: null, name: "System, Test, Blood Glucose, Over The Counter", def: "For measuring glucose in capillary blood", cls: "2", reg: "862.1345", panel: "CH", spec: "Clinical Chemistry", sub: "1", imp: 0, ls: 0, tp: 0 },
    { c: "QAS", n: 2, dn: ["DEN990001", "2018-02-13", "Delta AI"], name: "Radiological Computer-Assisted Triage Software", def: "", cls: "2", reg: "892.2080", panel: "RA", spec: "Radiology", sub: "1", imp: 0, ls: 0, tp: 0 },
  ],
  applicants: ["Delta AI", "Acme Medical", "Beta Inc", "Gamma LLC"],
  records: {
    k: ["DEN990001", "K190001", "K190002", "K190003", "K200003", "K210004", "K220005"],
    d: [20180213, 20190105, 20190601, 20190701, 20200210, 20210301, 20220405],
    name: ["TriageView", "Angiographic Catheter", "Diagnostic Catheter 5F", "angiographic catheter", "GlucoCheck Blood Glucose Monitoring System", "Blood Glucose Test Strips", "Stroke Triage Software"],
    app: [0, 1, 2, 2, 3, 3, 0],
    code: [3, 0, 0, 0, 2, 2, 3],
    dc: ["DENG", "SESE", "SESE", "SESE", "SESE", "SESE", "SESE"],
  },
};
