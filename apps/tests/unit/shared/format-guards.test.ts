import { describe, expect, it } from "vitest";
import { date, engineLabel, progressPercent, projectName } from "@/shared/lib/utils";

describe("bad-data guards", () => {
  it("clamps progress so a 0-100 value cannot render as 4500%", () => {
    expect(progressPercent(0.45)).toBe(45);
    expect(progressPercent(45)).toBe(100);
    expect(progressPercent(-1)).toBe(0);
    expect(progressPercent(Number.NaN)).toBe(0);
    expect(progressPercent(undefined)).toBe(0);
  });
  it("never prints undefined in the engine label", () => {
    expect(engineLabel({ engine: "cpu", preset: "balanced" })).toBe("CPU · BALANCED");
    expect(engineLabel({})).toBe("CPU");
    expect(engineLabel(undefined)).toBe("CPU");
  });
  it("renders a dash instead of Invalid time value", () => {
    expect(date(undefined)).toBe("—");
    expect(date("not-a-date")).toBe("—");
    expect(projectName({ id: "abcdef123456", project_name: null, created_at: undefined as unknown as string })).toBe("Bản quét ABCDEF12");
  });
});
