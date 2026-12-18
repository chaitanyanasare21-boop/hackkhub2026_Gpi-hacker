import type { VectorDescriptor } from "@vcell/contracts";

/**
 * Decoder for the VirtualCell3D binary bundle format (mirrors
 * services/ml/virtualcell_ml/codec.py):
 *
 *   [uint32 little-endian header_len][JSON header (utf-8)][float32 little-endian payload]
 *
 * Every numeric vector is addressed through the header's `vectors[].offset` (in float
 * elements) and `length`, so new vectors can be added server-side without breaking the
 * client. Payload bytes are copied into an aligned buffer before creating the Float32Array.
 */

export class BundleDecodeError extends Error {}

export interface DecodedBundle<H> {
  header: H;
  arrays: Record<string, Float32Array>;
}

type BundleHeaderShape = {
  vectors?: VectorDescriptor[];
  payload_bytes?: number;
};

export function decodeBundle<H extends BundleHeaderShape = BundleHeaderShape>(
  buffer: ArrayBuffer,
): DecodedBundle<H> {
  if (buffer.byteLength < 4) {
    throw new BundleDecodeError("bundle too short for uint32 header length prefix");
  }
  const view = new DataView(buffer);
  const headerLen = view.getUint32(0, true);
  const headerEnd = 4 + headerLen;
  if (headerEnd > buffer.byteLength) {
    throw new BundleDecodeError(`header length ${headerLen} exceeds bundle size ${buffer.byteLength}`);
  }
  let header: H;
  try {
    const text = new TextDecoder("utf-8").decode(new Uint8Array(buffer, 4, headerLen));
    header = JSON.parse(text) as H;
  } catch (err) {
    throw new BundleDecodeError(`invalid JSON header: ${String(err)}`);
  }
  const payloadLen = buffer.byteLength - headerEnd;
  if (header.payload_bytes !== undefined && payloadLen !== header.payload_bytes) {
    throw new BundleDecodeError(
      `payload size ${payloadLen} does not match header.payload_bytes ${header.payload_bytes}`,
    );
  }
  const payload = new Uint8Array(buffer, headerEnd, payloadLen);
  const usable = payloadLen - (payloadLen % 4);
  const aligned = new ArrayBuffer(usable);
  new Uint8Array(aligned).set(payload.subarray(0, usable));
  const floats = new Float32Array(aligned);

  const arrays: Record<string, Float32Array> = {};
  for (const desc of header.vectors ?? []) {
    if (desc.dtype !== "float32") {
      throw new BundleDecodeError(`unsupported vector dtype ${String(desc.dtype)}`);
    }
    const offset = desc.offset | 0;
    const length = desc.length | 0;
    if (offset < 0 || length < 0 || offset + length > floats.length) {
      throw new BundleDecodeError(`vector ${desc.name} out of payload bounds`);
    }
    arrays[desc.name] = floats.subarray(offset, offset + length);
  }
  return { header, arrays };
}

export function requireVector(arrays: Record<string, Float32Array>, name: string): Float32Array {
  const arr = arrays[name];
  if (!arr) {
    throw new BundleDecodeError(`required vector ${name} missing from bundle`);
  }
  return arr;
}
