import { describe, expect, it } from "vitest";
import { Engine } from "@/lib/engine";
import { handleSearch } from "@/lib/handler";
import { validateSearch } from "@/lib/validate";
import { FIXTURE } from "./fixture";

const engine = new Engine(FIXTURE);

describe("validateSearch", () => {
  it("rejects bad input", () => {
    expect(validateSearch(undefined, undefined).ok).toBe(false);
    expect(validateSearch(42, undefined).ok).toBe(false);
    expect(validateSearch(" a ", undefined).ok).toBe(false);
    expect(validateSearch("x".repeat(501), undefined).ok).toBe(false);
    expect(validateSearch("catheter", "0").ok).toBe(false);
    expect(validateSearch("catheter", "11").ok).toBe(false);
    expect(validateSearch("catheter", "3.5").ok).toBe(false);
    expect(validateSearch("catheter", 2.5).ok).toBe(false);
  });
  it("normalizes whitespace and defaults k", () => {
    expect(validateSearch("  blood \n glucose ", undefined)).toEqual({ ok: true, value: { q: "blood glucose", k: 5 } });
    expect(validateSearch("catheter", "7")).toEqual({ ok: true, value: { q: "catheter", k: 7 } });
    expect(validateSearch("catheter", 3)).toEqual({ ok: true, value: { q: "catheter", k: 3 } });
  });
});

describe("handleSearch", () => {
  it("returns 400 with a message for invalid input", () => {
    const r = handleSearch(engine, "", undefined);
    expect(r.status).toBe(400);
    expect(r.body).toHaveProperty("error");
  });
  it("returns results, index provenance and the disclaimer", () => {
    const r = handleSearch(engine, "stroke triage software", "2");
    expect(r.status).toBe(200);
    if (!("results" in r.body)) throw new Error("expected results");
    expect(r.body.results.length).toBeLessThanOrEqual(2);
    expect(r.body.results[0].product_code).toBe("QAS");
    expect(r.body.results[0].pathway.de_novo?.number).toBe("DEN990001");
    expect(r.body.disclaimer).toMatch(/^Not regulatory advice/);
    expect(r.body.index.export_date).toBe("2026-12-07");
    expect(r.body.tokens).toEqual(["stroke", "triage", "software"]);
    expect(r.body.classification_matches[0].product_code).toBe("QAS");
  });
});
