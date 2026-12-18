import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

const apiProxyTarget = process.env.VITE_API_PROXY_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  worker: { format: "es" },
  resolve: {
    alias: {
      "@": resolve(__dirname, "src"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: apiProxyTarget, changeOrigin: true, ws: true },
      "/healthz": { target: apiProxyTarget, changeOrigin: true },
      "/outputs-site": { target: apiProxyTarget, changeOrigin: true },
      "/outputs-files": { target: apiProxyTarget, changeOrigin: true },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": { target: apiProxyTarget, changeOrigin: true, ws: true },
      "/healthz": { target: apiProxyTarget, changeOrigin: true },
      "/outputs-site": { target: apiProxyTarget, changeOrigin: true },
      "/outputs-files": { target: apiProxyTarget, changeOrigin: true },
    },
  },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 2500,
    rollupOptions: {
      input: {
        main: resolve(__dirname, "index.html"),
        benchmark: resolve(__dirname, "benchmark.html"),
      },
    },
  },
});
