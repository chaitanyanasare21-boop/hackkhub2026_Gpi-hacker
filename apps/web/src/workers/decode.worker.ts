/// <reference lib="webworker" />
import { decodeBundle } from "../lib/bundle";

/**
 * Binary bundle decode Web Worker.
 * Receives an ArrayBuffer (transferred, zero copy from fetch), decodes the JSON header
 * and float32 vector views, and transfers the aligned payload back to the main thread.
 */

interface DecodeRequest {
  id: number;
  buffer: ArrayBuffer;
}

interface DecodeSuccess {
  id: number;
  header: unknown;
  arrays: Record<string, Float32Array>;
}

interface DecodeFailure {
  id: number;
  error: string;
}

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<DecodeRequest>) => void) | null;
  postMessage: (message: DecodeSuccess | DecodeFailure, transfer?: Transferable[]) => void;
};

scope.onmessage = (event: MessageEvent<DecodeRequest>) => {
  const { id, buffer } = event.data;
  try {
    const { header, arrays } = decodeBundle(buffer);
    const names = Object.keys(arrays);
    const backing = names.length > 0 ? (arrays[names[0]].buffer as ArrayBuffer) : null;
    const transfers: Transferable[] = backing ? [backing] : [];
    scope.postMessage({ id, header, arrays }, transfers);
  } catch (err) {
    scope.postMessage({ id, error: err instanceof Error ? err.message : String(err) });
  }
};
