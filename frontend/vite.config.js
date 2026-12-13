import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run build` writes into the Python package, where `gaitcoach serve` finds it.
// `npm run dev` serves the app with hot reload and forwards API calls to a running `gaitcoach serve`.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/gaitcoach/webui/app", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": "http://127.0.0.1:8642", "/jobs": "http://127.0.0.1:8642" } },
  test: { include: ["src/**/*.test.js"] },
});
