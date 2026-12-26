import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// index.html takes its title and descriptions from src/copy.json, where all of the page's wording is: {{meta.title}}
const copy = JSON.parse(readFileSync(new URL("./src/copy.json", import.meta.url), "utf8"));
const escape = (s) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
const wording = {
  name: "wording",
  transformIndexHtml: { order: "pre", handler: (html) => html.replace(/\{\{meta\.(\w+)\}\}/g, (_, k) => escape(copy.meta[k])) },
};

// The page is served from a sub-path (/groundwork/), so every link in the build is relative.
// It imports the app's own components from ../frontend/src; dedupe makes those use this folder's react and three.
export default defineConfig({
  base: "./",
  plugins: [react(), wording],
  resolve: { dedupe: ["react", "react-dom", "three"] },
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { fs: { allow: [".."] } },
});
