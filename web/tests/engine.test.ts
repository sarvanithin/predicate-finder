import { describe, expect, it } from "vitest";
import { Engine, pathwayFor, recordUrl } from "@/lib/engine";
import { FIXTURE } from "./fixture";

const engine = new Engine(FIXTURE);

describe("Engine", () => {
  it("groups records by normalized name", () => {
    expect(engine.groupCount).toBe(6); // two spellings of "angiographic catheter" merge
  });

  it("ranks the code of the most similar cleared devices first", () => {
    const { results, weak } = engine.search("angiographic catheter for coronary imaging", 3);
    expect(results[0].product_code).toBe("DQO");
    expect(results[0].score).toBe(1);
    expect(weak).toBe(false);
    expect(results[0].regulation_url).toBe("https://www.ecfr.gov/current/title-21/section-870.1200");
  });

  it("returns predicates that trace to records, most similar then most recent", () => {
    const r = engine.search("angiographic catheter", 1).results[0];
    expect(r.predicates.map((p) => p.k_number)).toEqual(["K190003", "K190001", "K190002"]);
    expect(r.predicates[0]).toMatchObject({
      applicant: "Beta Inc",
      decision_date: "2019-07-01",
      basis: "similar_name",
      url: "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID=K190003",
    });
    expect(r.predicates[2].basis).toBe("similar_name");
  });

  it("falls back to recent clearances under a code found only by classification match", () => {
    const { results } = engine.search("blood glucose over the counter", 5);
    const nbw = results.find((r) => r.product_code === "NBW")!;
    expect(nbw.predicates.length).toBe(2);
  });

  it("flags weak matches and returns nothing for unknown words", () => {
    const none = engine.search("zzzz qqqq", 5);
    expect(none.results).toEqual([]);
    expect(none.weak).toBe(true);
    expect(engine.search("triage widget sprocket gizmo", 5).weak).toBe(true);
  });

  it("pads with frequent codes only when asked (eval parity mode)", () => {
    expect(engine.rank("zzzz", 3, true).ranked.map((r) => FIXTURE.codes[r.code].c)).toEqual(["DQO", "NBW", "QAS"]);
    expect(engine.rank("zzzz", 3).ranked).toEqual([]);
  });
});

describe("classification-name matches", () => {
  it("lists codes whose classification names match the query words", () => {
    const { classMatches } = engine.search("implantable defibrillator", 5);
    expect(classMatches[0]).toMatchObject({ product_code: "LWS", pathway: "PMA", device_class_label: "Class III", score: 1 });
  });
  it("only fuses classification scores into the ranking when the neighbour overlap is weak", () => {
    // strong overlap with a cleared name: class weight 0, so LWS (no clearances) cannot appear
    expect(engine.rank("angiographic catheter", 5).ranked.map((r) => FIXTURE.codes[r.code].c)).not.toContain("LWS");
    // no cleared name shares these words: class weight 0.5 brings in the classification match
    expect(engine.rank("implantable defibrillator", 5).ranked.map((r) => FIXTURE.codes[r.code].c)).toContain("LWS");
  });
});

describe("pathway", () => {
  it("derives labels from the classification record", () => {
    expect(pathwayFor(FIXTURE.codes[0]).label).toBe("510(k)");
    expect(pathwayFor(FIXTURE.codes[1]).label).toBe("PMA");
    expect(pathwayFor({ c: "X", n: 0, dn: null, sub: "4", cls: "1" }).label).toBe("510(k) exempt");
    expect(pathwayFor({ c: "X", n: 0, dn: null, sub: "6", cls: "F" }).label).toBe("HDE");
    expect(pathwayFor({ c: "X", n: 0, dn: null, sub: "7", cls: "2" }).label).toBe("Not stated");
  });
  it("links the De Novo grant that created a code", () => {
    const p = pathwayFor(FIXTURE.codes[3]);
    expect(p.de_novo?.number).toBe("DEN990001");
    expect(p.de_novo?.url).toBe(recordUrl("DEN990001"));
    expect(recordUrl("DEN990001")).toContain("denovo.cfm?ID=DEN990001");
  });
});
