import { describe, expect, it } from "vitest";
import { appPath, getAppBasepath } from "@/shared/lib/basepath";

describe("runtime basepath helper", () => {
  it("detects root vs /app subpath cleanly", () => {
    expect(getAppBasepath("/")).toBe("/");
    expect(getAppBasepath("/studio")).toBe("/");
    expect(getAppBasepath("/application")).toBe("/");
    expect(getAppBasepath("/app")).toBe("/app");
    expect(getAppBasepath("/app/")).toBe("/app");
    expect(getAppBasepath("/app/studio/123")).toBe("/app");
    expect(getAppBasepath("/app/view")).toBe("/app");
  });

  it("prefixes relative app routes only under /app without double-prefixing", () => {
    expect(appPath("/api/auth/me", "/studio")).toBe("/api/auth/me");
    expect(appPath("/brand/reco-monogram.webp", "/")).toBe("/brand/reco-monogram.webp");

    expect(appPath("/api/auth/me", "/app")).toBe("/app/api/auth/me");
    expect(appPath("/api/auth/me", "/app/studio/123")).toBe("/app/api/auth/me");
    expect(appPath("/view", "/app/studio/123")).toBe("/app/view");
    expect(appPath("/about", "/app/login")).toBe("/app/about");
    expect(appPath("/brand/reco-monogram.webp", "/app/")).toBe("/app/brand/reco-monogram.webp");
    expect(appPath("/app/api/auth/me", "/app/studio")).toBe("/app/api/auth/me");
    expect(appPath("/app", "/app/studio")).toBe("/app");
    expect(appPath("tunnel.json", "/app/studio")).toBe("/app/tunnel.json");
  });
});
