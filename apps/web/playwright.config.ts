import { defineConfig } from "@playwright/test";

const baseURL = process.env.VCELL_E2E_BASE_URL ?? "http://127.0.0.1:4173";

export default defineConfig({
  testDir: "./e2e",
  snapshotDir: "./e2e/goldens",
  snapshotPathTemplate: "{snapshotDir}/{arg}{ext}",
  timeout: 90_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  retries: process.env.CI ? 1 : 0,
  reporter: [["list"]],
  use: {
    baseURL,
    viewport: { width: 1600, height: 1000 },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    launchOptions: {
      args: ["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
    },
  },
  webServer: process.env.VCELL_E2E_NO_SERVER
    ? undefined
    : {
        // Requires the API (uvicorn) to be running on :8000 with fixture artifacts.
        // Bind IPv4 loopback explicitly: on Linux runners "localhost" resolves to ::1 first,
        // which never answers the 127.0.0.1 health check below.
        command: "pnpm exec vite preview --host 127.0.0.1 --port 4173 --strictPort",
        url: baseURL,
        reuseExistingServer: !process.env.CI,
        timeout: 120_000,
      },
});
