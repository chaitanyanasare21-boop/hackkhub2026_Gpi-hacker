import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // Only colocated unit tests; e2e/*.spec.ts are Playwright specs run via `test:e2e`.
    include: ["src/**/*.test.{ts,tsx}"],
    environment: "node",
  },
});
