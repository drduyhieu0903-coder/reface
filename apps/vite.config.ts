import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import { tanstackRouter } from "@tanstack/router-plugin/vite";
import { fileURLToPath, URL } from "node:url";
import { mockApi } from "./scripts/mock-api-plugin";
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const proxy = {
    target: env.API_PROXY_TARGET || "http://localhost:8000",
    changeOrigin: true,
    ws: true,
  };
  return {
    // The router plugin must come before the React plugin.
    plugins: [
      tanstackRouter({ target: "react", autoCodeSplitting: true }),
      react(),
      // `npm run dev:ui` (mode "mock"): in-memory fake API, no backend needed.
      ...(mode === "mock" ? [mockApi()] : []),
    ],
    resolve: {
      alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
    },
    build: {
      rollupOptions: {
        input: {
          index: fileURLToPath(new URL("./index.html", import.meta.url)),
          about: fileURLToPath(new URL("./about/index.html", import.meta.url)),
        },
      },
    },
    server: { proxy: { "/api": proxy, "/health": proxy } },
    test: {
      environment: "jsdom",
      setupFiles: ["./tests/setup.ts"],
      include: ["tests/unit/**/*.test.{ts,tsx}"],
      exclude: ["tests/e2e/**", "node_modules/**"],
    },
  };
});
