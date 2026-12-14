import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The built app is served by FastAPI from app/static/ui (see app/main.py), so
// `python main.py serve` needs no Node at all. `npm run dev` proxies the API
// to a running backend on :8000 for live editing.
export default defineConfig({
  plugins: [react()],
  base: "/static/ui/",
  build: { outDir: "../app/static/ui", emptyOutDir: true },
  server: {
    proxy: {
      "/api": "http://localhost:8000",
      "/static": "http://localhost:8000",
    },
  },
});
