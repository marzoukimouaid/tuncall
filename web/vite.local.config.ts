// Local preview against the Compose API on :8080 (critique/screenshots only).
import { mergeConfig } from "vite";
import base from "./vite.config";

const api = { target: "http://127.0.0.1:8080", changeOrigin: true };
export default mergeConfig(base, {
  server: { port: 5199, proxy: { "/calls": api, "/health": api, "/analytics": api, "/config": api } },
});
