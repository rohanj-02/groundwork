import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run build` writes into the Python package, where `gaitcoach serve` finds it.
// `npm run dev` serves the app with hot reload and forwards API calls to a running `gaitcoach serve`.
// changeOrigin stays false so the page's own Host reaches the server with its Origin: the server accepts a POST
// only when the two match (a request from another site does not), and Vite's string shorthand would rewrite Host.
const API = { target: "http://127.0.0.1:8642", changeOrigin: false };
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/gaitcoach/webui/app", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": API, "/jobs": API } },
  test: { include: ["src/**/*.test.js"] },
});
