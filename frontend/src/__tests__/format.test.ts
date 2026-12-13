import { bytes, num, pct, seconds } from "@/utils/format";
import { VERDICTS, binaryTone } from "@/lib/verdicts";

describe("format helpers", () => {
  it("formats probabilities and sizes", () => {
    expect(pct(0.6589, 1)).toBe("65.9%");
    expect(num(0.691, 3)).toBe("0.691");
    expect(pct(null)).toBe("n/a");
    expect(bytes(1536)).toBe("1.5 KB");
    expect(seconds(4)).toBe("4.00 s");
  });
});

describe("verdict vocabulary", () => {
  it("has the nine verdicts of the text module in its order", () => {
    expect(VERDICTS.map((v) => v.key)).toEqual([
      "SUPPORTED", "MOSTLY_SUPPORTED", "PARTIALLY_TRUE", "MISLEADING", "CONTRADICTED",
      "OUTDATED", "DISPUTED", "UNVERIFIABLE", "OPINION_PREDICTION",
    ]);
    const unverifiable = VERDICTS.find((v) => v.key === "UNVERIFIABLE")!;
    expect(unverifiable.meaning).toMatch(/does not mean the claim is false/);
  });
  it("maps binary labels to tones", () => {
    expect(binaryTone("FAKE")).toBe("bad");
    expect(binaryTone("MANIPULATED")).toBe("bad");
    expect(binaryTone("REAL")).toBe("good");
  });
});
