import type { VectorDescriptor } from "@vcell/contracts";
import { decodeBundle, type DecodedBundle } from "./bundle";

/**
 * Client for the bundle decode Web Worker. Falls back to synchronous decoding on the
 * main thread when workers are unavailable (e.g. jsdom unit tests).
 */

type Pending = {
  resolve: (bundle: DecodedBundle<unknown>) => void;
  reject: (err: Error) => void;
};

let worker: Worker | null = null;
let workerFailed = false;
let nextId = 1;
const pending = new Map<number, Pending>();

function failAll(err: Error): void {
  for (const [, p] of pending) {
    p.reject(err);
  }
  pending.clear();
}

function getWorker(): Worker | null {
  if (workerFailed || typeof Worker === "undefined") {
    return null;
  }
  if (!worker) {
    try {
      worker = new Worker(new URL("../workers/decode.worker.ts", import.meta.url), {
        type: "module",
        name: "vcell-decode",
      });
      worker.onmessage = (event: MessageEvent) => {
        const data = event.data as
          | { id: number; header: unknown; arrays: Record<string, Float32Array> }
          | { id: number; error: string };
        const entry = pending.get(data.id);
        if (!entry) return;
        pending.delete(data.id);
        if ("error" in data) {
          entry.reject(new Error(data.error));
        } else {
          entry.resolve({ header: data.header, arrays: data.arrays });
        }
      };
      worker.onerror = (event) => {
        workerFailed = true;
        failAll(new Error(event.message || "decode worker failed"));
        worker?.terminate();
        worker = null;
      };
    } catch {
      workerFailed = true;
      return null;
    }
  }
  return worker;
}

export function decodeInWorker<
  H extends { vectors?: VectorDescriptor[]; payload_bytes?: number } = Record<string, unknown>,
>(buffer: ArrayBuffer): Promise<DecodedBundle<H>> {
  const w = getWorker();
  if (!w) {
    return Promise.resolve(decodeBundle<H>(buffer));
  }
  const id = nextId++;
  return new Promise<DecodedBundle<H>>((resolve, reject) => {
    pending.set(id, {
      resolve: resolve as (bundle: DecodedBundle<unknown>) => void,
      reject,
    });
    w.postMessage({ id, buffer }, [buffer]);
  });
}
