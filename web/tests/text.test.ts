import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { normalize, stem, tokenize } from "@/lib/text";

const fixture = JSON.parse(
  readFileSync(join(__dirname, "..", "..", "tests", "fixtures", "tokens.json"), "utf8"),
) as { text: string; normalized: string; tokens: string[] }[];

describe("tokenizer parity with Python", () => {
  it.each(fixture)("$text", ({ text, normalized, tokens }) => {
    expect(normalize(text)).toBe(normalized);
    expect(tokenize(text)).toEqual(tokens);
  });
  it("stems plurals but not ss/us/is endings", () => {
    expect(stem("assemblies")).toBe("assembly");
    expect(stem("catheters")).toBe("catheter");
    expect(stem("glass")).toBe("glass");
    expect(stem("analysis")).toBe("analysis");
  });
});
