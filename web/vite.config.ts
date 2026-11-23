import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API serves its endpoints at the root; the UI lives under /ui/ so its routes never collide
// with them. In development the Vite server forwards API requests to `narrative-drift serve`.
const apiTarget = process.env.NARRATIVE_DRIFT_API_URL ?? "http://127.0.0.1:8000";
const apiPaths = ["/system", "/runs", "/shifts", "/articles", "/docs", "/openapi.json"];

export default defineConfig({
  base: "/ui/",
  plugins: [react()],
  server: {
    proxy: Object.fromEntries(apiPaths.map((path) => [path, apiTarget])),
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
  },
});
