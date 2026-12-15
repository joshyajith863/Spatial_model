import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The built app is served by FastAPI from app/static/ui (see app/main.py), so
// `python main.py serve` needs no Node at all. `npm run dev` proxies the API
// to a running backend on :8000 for live editing.
const BACKEND = process.env.BACKEND_URL || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  base: "/static/ui/",
  build: { outDir: "../app/static/ui", emptyOutDir: true },
  server: {
    proxy: {
      // 127.0.0.1, not localhost: Node resolves localhost to IPv6 (::1) first,
      // and uvicorn listens on IPv4 only, so the proxy got ECONNREFUSED.
      "/api": BACKEND,
      "/docs": BACKEND,
      "/openapi.json": BACKEND,
      // Backend static files (3D viewer, calibrate page), but not /static/ui/:
      // that is this dev server's own app.
      "^/static/(?!ui/)": BACKEND,
    },
  },
});
