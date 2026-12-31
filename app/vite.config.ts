import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { telemetryPlugin } from "./server/telemetryPlugin";

export default defineConfig({
  plugins: [react(), telemetryPlugin()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/ws": {
        target: "ws://127.0.0.1:8080",
        ws: true,
        changeOrigin: true,
      },
      "/health": {
        target: "http://127.0.0.1:8080",
        changeOrigin: true,
      },
    },
  },
});
