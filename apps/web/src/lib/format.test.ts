import { describe, expect, it } from "vitest";
import { clamp, csvCell, fmtCI, fmtNum, fmtPct, fmtSigned, shortHash, shortVersion } from "./format";

describe("format helpers", () => {
  it("renders missing and non-finite numbers safely", () => {
    expect(fmtNum(null)).toBe("—");
    expect(fmtNum(undefined)).toBe("—");
    expect(fmtNum(Number.NaN)).toBe("—");
    expect(fmtNum(Number.POSITIVE_INFINITY)).toBe("∞");
    expect(fmtNum(Number.NEGATIVE_INFINITY)).toBe("−∞");
    expect(fmtSigned(null)).toBe("—");
    expect(fmtPct(null)).toBe("—");
  });

  it("formats signed values, percentages and confidence intervals", () => {
    expect(fmtSigned(0.25)).toBe("+0.25");
    expect(fmtSigned(-0.25)).toBe("-0.25");
    expect(fmtSigned(0)).toBe("0.00");
    expect(fmtPct(0.1234, 1)).toBe("12.3%");
    expect(fmtCI({ mean: 0.5, ci_low: 0.4, ci_high: 0.6 })).toBe("0.50 [0.40, 0.60]");
    expect(fmtCI({ mean: 0.5, ci_low: 0.4, ci_high: 0.6 }, "pct", 1)).toBe("50.0% [40.0%, 60.0%]");
    expect(fmtCI(null)).toBe("—");
  });

  it("shortens hashes and keeps dataset versions intact", () => {
    expect(shortHash(null)).toBe("none");
    expect(shortHash("sha256:0123456789abcdef")).toBe("0123456789ab…");
    expect(shortHash("abc", 12)).toBe("abc");
    expect(shortVersion("fixture-crispr-pilot@20260101T000000Z-abcdef")).toBe(
      "fixture-crispr-pilot@20260101T000000Z-abcdef",
    );
    expect(shortVersion(null)).toBe("none");
  });

  it("clamps and quotes CSV cells", () => {
    expect(clamp(2, 0, 1)).toBe(1);
    expect(clamp(-1, 0, 1)).toBe(0);
    expect(csvCell(null)).toBe("");
    expect(csvCell(0.5)).toBe("0.5");
    expect(csvCell("a,b")).toBe('"a,b"');
    expect(csvCell('say "hi"')).toBe('"say ""hi"""');
    expect(csvCell("line\nbreak")).toBe('"line\nbreak"');
  });
});
