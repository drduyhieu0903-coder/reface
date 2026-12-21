import { describe, it, expect } from "vitest";
import { measurePoints } from "@/features/viewer3d/measurements";
describe("manual mesh geometry measurements", () => {
  it("does not invent a measurement without two points", () => {
    expect(measurePoints([{ x: 0, y: 0, z: 0 }]).directMm).toBeNull();
  });
  it("preserves source model units for direct versus traced length", () => {
    const result = measurePoints([
      { x: 0, y: 0, z: 0 },
      { x: 3, y: 0, z: 0 },
      { x: 3, y: 4, z: 0 },
    ]);
    expect(result.directMm).toBe(5);
    expect(result.polylineMm).toBe(7);
    expect(result.areaMm2).toBe(6);
  });
  it("is translation and plane invariant for an ordered planar polygon", () => {
    expect(
      measurePoints([
        { x: 10, y: 4, z: 5 },
        { x: 10, y: 8, z: 5 },
        { x: 10, y: 8, z: 8 },
        { x: 10, y: 4, z: 8 },
      ]).areaMm2,
    ).toBe(12);
  });
  it("computes projected concave polygon area without absolute fan overcounting", () => {
    expect(
      measurePoints([
        { x: 0, y: 0, z: 0 },
        { x: 4, y: 0, z: 0 },
        { x: 2, y: 1, z: 0 },
        { x: 4, y: 4, z: 0 },
        { x: 0, y: 4, z: 0 },
      ]).areaMm2,
    ).toBe(12);
  });
});
