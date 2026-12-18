import { describe, expect, it } from "vitest";
import { BundleDecodeError, decodeBundle, requireVector } from "./bundle";

/** Build a bundle: [uint32 LE header_len][JSON header][float32 LE payload]. */
function makeBundle(
  header: unknown,
  floats: number[],
  opts: { extraBytes?: number } = {},
): ArrayBuffer {
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const payload = new ArrayBuffer(floats.length * 4 + (opts.extraBytes ?? 0));
  new Float32Array(payload, 0, floats.length).set(floats);
  const out = new ArrayBuffer(4 + headerBytes.length + payload.byteLength);
  const view = new DataView(out);
  view.setUint32(0, headerBytes.length, true);
  new Uint8Array(out, 4, headerBytes.length).set(headerBytes);
  new Uint8Array(out, 4 + headerBytes.length).set(new Uint8Array(payload));
  return out;
}

describe("decodeBundle (mirrors services/ml/virtualcell_ml/codec.py)", () => {
  it("round-trips header + float32 vectors addressed by offset/length", () => {
    const header = {
      payload_bytes: 24,
      vectors: [
        { name: "predicted_mean", dtype: "float32", offset: 0, length: 3, label: "predicted", description: "ensemble mean" },
        { name: "predicted_sd_calibrated", dtype: "float32", offset: 3, length: 3, label: "predicted", description: "calibrated SD" },
      ],
    };
    const buffer = makeBundle(header, [1.5, -2.25, 0, 0.1, 0.2, 0.3]);
    const decoded = decodeBundle(buffer);
    expect(decoded.header.vectors).toHaveLength(2);
    expect(Array.from(decoded.arrays.predicted_mean)).toEqual([1.5, -2.25, 0]);
    expect(decoded.arrays.predicted_sd_calibrated[2]).toBeCloseTo(0.3, 6);
    expect(requireVector(decoded.arrays, "predicted_mean")).toHaveLength(3);
  });

  it("rejects malformed bundles with BundleDecodeError", () => {
    expect(() => decodeBundle(new ArrayBuffer(2))).toThrow(BundleDecodeError);
    expect(() => decodeBundle(makeBundle({ payload_bytes: 8, vectors: [] }, [1]))).toThrow(
      /payload size/,
    );
    expect(() =>
      decodeBundle(makeBundle({ vectors: [{ name: "bad", dtype: "float32", offset: 0, length: 5 }] }, [1])),
    ).toThrow(/out of payload bounds/);
    expect(() =>
      decodeBundle(makeBundle({ vectors: [{ name: "bad", dtype: "float64", offset: 0, length: 1 }] }, [1])),
    ).toThrow(/unsupported vector dtype/);
    expect(() => requireVector({}, "missing")).toThrow(BundleDecodeError);
  });

  it("throws BundleDecodeError when the header length exceeds the buffer", () => {
    const buffer = new ArrayBuffer(8);
    new DataView(buffer).setUint32(0, 1000, true);
    expect(() => decodeBundle(buffer)).toThrow(/exceeds bundle size/);
  });
});
