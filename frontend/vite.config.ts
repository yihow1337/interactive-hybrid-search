import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// During development the Vite server (port 5173) forwards /api to the FastAPI back end;
// `npm run build` writes frontend/dist, which FastAPI serves itself.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  build: { chunkSizeWarningLimit: 1600 },
});
