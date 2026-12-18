#!/usr/bin/env node
/**
 * Automated frame-time benchmark driver (T6.5).
 *
 * Loads /benchmark.html (25,000 synthetic gene nodes rendered through the production scene path)
 * in headless Chromium via Playwright, waits for window.__VCELL_BENCH__.done, prints the JSON
 * result and asserts p95 frame time <= 16.7 ms.
 *
 * Usage (from apps/web, after `pnpm build`):
 *   node scripts/perf-benchmark.mjs
 *   node scripts/perf-benchmark.mjs --nodes=25000 --frames=600 --url=http://127.0.0.1:4173/benchmark.html
 *
 * Environment:
 *   VCELL_BENCH_URL        full URL to benchmark.html (default http://127.0.0.1:4173/benchmark.html)
 *   VCELL_BENCH_NO_SERVER  set to 1 to require an already-running preview server
 *   VCELL_BENCH_ENFORCE    set to 0 to report without failing the exit code on p95 > 16.7 ms
 *   VCELL_BENCH_NODES      node count (default 25000)
 *   VCELL_BENCH_FRAMES     measured frames after warmup (default 600)
 */

import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const __filename = fileURLToPath(import.meta.url);
const webRoot = path.resolve(path.dirname(__filename), "..");

function argValue(name) {
  const prefix = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : undefined;
}

const nodes = Number(argValue("nodes") ?? process.env.VCELL_BENCH_NODES ?? "25000") || 25000;
const frames = Number(argValue("frames") ?? process.env.VCELL_BENCH_FRAMES ?? "600") || 600;
const baseUrl = argValue("url") ?? process.env.VCELL_BENCH_URL ?? "http://127.0.0.1:4173/benchmark.html";
const enforce = process.env.VCELL_BENCH_ENFORCE !== "0";
const noServer = process.env.VCELL_BENCH_NO_SERVER === "1";

const url = new URL(baseUrl);
url.searchParams.set("nodes", String(nodes));
url.searchParams.set("frames", String(frames));
const targetUrl = url.toString();
const port = url.port || (url.protocol === "https:" ? "443" : "80");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function serverUp(target) {
  try {
    const res = await fetch(target, { method: "GET" });
    return res.ok;
  } catch {
    return false;
  }
}

async function waitForServer(target, timeoutMs) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (await serverUp(target)) return true;
    await sleep(400);
  }
  return false;
}

function startPreviewServer() {
  const pnpm = process.platform === "win32" ? "pnpm.cmd" : "pnpm";
  const args = ["exec", "vite", "preview", "--port", port, "--strictPort"];
  console.log(`[perf] starting preview server: ${pnpm} ${args.join(" ")} (cwd ${webRoot})`);
  const child = spawn(pnpm, args, {
    cwd: webRoot,
    stdio: "ignore",
    shell: process.platform === "win32",
    env: { ...process.env },
  });
  child.on("error", (err) => {
    console.error(`[perf] failed to start preview server: ${err.message}`);
  });
  return child;
}

async function main() {
  let server = null;
  let serverStarted = false;
  const alreadyUp = await serverUp(targetUrl);
  if (!alreadyUp) {
    if (noServer) {
      throw new Error(
        `No server reachable at ${targetUrl} and VCELL_BENCH_NO_SERVER=1. Start \`pnpm exec vite preview --port ${port}\` (after \`pnpm build\`) and re-run.`,
      );
    }
    server = startPreviewServer();
    serverStarted = true;
    const ok = await waitForServer(targetUrl, 60_000);
    if (!ok) {
      throw new Error(
        `Preview server did not become ready at ${targetUrl}. Did you run \`pnpm build\` first? Build output (dist/) must exist for vite preview.`,
      );
    }
  }

  const browser = await chromium.launch({
    headless: true,
    args: [
      "--use-gl=angle",
      "--enable-webgl",
      "--ignore-gpu-blocklist",
      "--enable-unsafe-swiftshader",
      "--disable-dev-shm-usage",
    ],
  });

  let result;
  try {
    const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 });
    page.on("pageerror", (err) => console.error(`[perf] pageerror: ${err.message}`));
    page.on("console", (msg) => {
      if (msg.type() === "error") console.error(`[perf] console.error: ${msg.text()}`);
    });
    await page.goto(targetUrl, { waitUntil: "load", timeout: 90_000 });
    await page.waitForFunction(
      () => Boolean(window.__VCELL_BENCH__ && window.__VCELL_BENCH__.done === true),
      undefined,
      { timeout: 240_000 },
    );
    result = await page.evaluate(() => window.__VCELL_BENCH__);
  } finally {
    await browser.close();
    if (serverStarted && server) {
      try {
        if (process.platform === "win32" && server.pid) {
          spawn("taskkill", ["/pid", String(server.pid), "/T", "/F"], { stdio: "ignore" });
        } else {
          server.kill("SIGTERM");
        }
      } catch {
        // best-effort cleanup
      }
    }
  }

  console.log(JSON.stringify(result, null, 2));

  const p95 = Number(result?.p95);
  const nodesOk = result?.nodes === nodes;
  const p95Ok = Number.isFinite(p95) && p95 <= 16.7;
  console.log(
    `[perf] nodes=${result?.nodes} frames=${result?.frames} p50=${Number(result?.p50).toFixed(2)}ms p95=${p95.toFixed(2)}ms p99=${Number(result?.p99).toFixed(2)}ms threshold=16.7ms -> ${p95Ok ? "PASS" : "FAIL"}`,
  );
  if (!nodesOk) {
    console.error(`[perf] expected ${nodes} nodes, benchmark reported ${result?.nodes}`);
  }
  if (!p95Ok && enforce) {
    console.error(
      "[perf] p95 frame time exceeds 16.7 ms. On headless software GL (SwiftShader) this is hardware-limited; re-run on a GPU-backed browser to confirm the target.",
    );
    process.exitCode = 1;
  } else if (!p95Ok) {
    console.warn("[perf] p95 > 16.7 ms (VCELL_BENCH_ENFORCE=0: not failing the run).");
  }
}

main().catch((err) => {
  console.error(`[perf] benchmark failed: ${err instanceof Error ? err.stack ?? err.message : String(err)}`);
  process.exitCode = 1;
});
