import { describe, expect, it } from "vitest";
import {
  buildArchSpline,
  buildCephalometricImage,
  buildOrthogonalImage,
  buildPanoramicImage,
  buildTmjImage,
  buildTransverseImages,
  computeThreeSlotStyle,
  detectDentalArchCurve,
  sampleTrilinear,
  sanitizeVolumeCorners,
  type FovMmXyz,
  type VolumeShapeYzx,
} from "@/features/studio/dicom-rendering";

function makeSyntheticVolume(): { vol: Int16Array; shape: VolumeShapeYzx; fovMm: FovMmXyz } {
  const shape: VolumeShapeYzx = [24, 32, 32];
  const fovMm: FovMmXyz = [128, 96, 128];
  const [nY, nZ, nX] = shape;
  const vol = new Int16Array(nY * nZ * nX);
  vol.fill(-1000);

  for (let y = 0; y < nY; y++) {
    for (let z = 0; z < nZ; z++) {
      for (let x = 0; x < nX; x++) {
        const dx = x - nX / 2;
        const dz = z - nZ / 2;
        const dy = y - nY / 2;
        const r = Math.hypot(dx, dz);
        const idx = (y * nZ + z) * nX + x;
        // Soft tissue cylinder
        if (r < 12 && Math.abs(dy) < 9) vol[idx] = 50;
        // Cortical skull ring
        if (r >= 8 && r <= 10.5 && Math.abs(dy) < 8) vol[idx] = 1100;
        // Anterior dental horseshoe arch (enamel > 1200 HU)
        if (z > nZ * 0.45 && r >= 6.5 && r <= 9 && y >= 8 && y <= 14) vol[idx] = 1850;
      }
    }
  }
  return { vol, shape, fovMm };
}

describe("dicom-rendering multi-mode engine", () => {
  it("sanitizes legacy corner sentinel values (3071) to air (-1024)", () => {
    const shape: VolumeShapeYzx = [8, 8, 8];
    const vol = new Int16Array(8 * 8 * 8).fill(100);
    // Mark all 8 corners with 3071 sentinel
    for (const y of [0, 4, 7]) {
      for (const z of [0, 7]) {
        for (const x of [0, 7]) {
          vol[(y * 8 + z) * 8 + x] = 3071;
        }
      }
    }
    const cleaned = sanitizeVolumeCorners(vol, shape);
    expect(cleaned[0]).toBe(-1024);
    expect(cleaned[(4 * 8 + 7) * 8 + 7]).toBe(-1024);
    expect(cleaned[(3 * 8 + 3) * 8 + 3]).toBe(100);
  });

  it("interpolates HU values smoothly with sampleTrilinear", () => {
    const shape: VolumeShapeYzx = [4, 4, 4];
    const vol = new Int16Array(64).fill(0);
    vol[(1 * 4 + 1) * 4 + 1] = 1000;
    vol[(1 * 4 + 1) * 4 + 2] = 2000;
    expect(sampleTrilinear(vol, shape, 1, 1, 1.5)).toBeCloseTo(1500, 1);
    expect(sampleTrilinear(vol, shape, -1, 1, 1)).toBe(-1024);
  });

  it("builds orthogonal MPR slices with accurate mm/pixel spacing", () => {
    const { vol, shape, fovMm } = makeSyntheticVolume();
    const axial = buildOrthogonalImage(vol, shape, fovMm, "axial", 0.5, 0.5, 0.5, 500, 2000, false, 3, false, "sharpen");
    expect(axial.width).toBe(32);
    expect(axial.height).toBe(32);
    expect(axial.mmPerPxX).toBeCloseTo(4, 1);
    expect(axial.rgba.length).toBe(32 * 32 * 4);

    const sag = buildOrthogonalImage(vol, shape, fovMm, "sagittal", 0.5, 0.5, 0.5, 500, 2000, true, 2, true, "contrast");
    expect(sag.width).toBe(32);
    expect(sag.height).toBe(24);
  });

  it("auto-detects dental arch curve and renders Panoramic OPG & Transverse cross-sections", () => {
    const { vol, shape, fovMm } = makeSyntheticVolume();
    const pts = detectDentalArchCurve(vol, shape, 0.45);
    expect(pts.length).toBe(7);
    const spline = buildArchSpline(pts, fovMm, 64);
    expect(spline.points.length).toBe(64);
    expect(spline.totalArcMm).toBeGreaterThan(20);

    const pano = buildPanoramicImage(vol, shape, fovMm, spline, 20, false, 500, 2000, false, "normal");
    expect(pano.width).toBe(64);
    expect(pano.height).toBe(24);
    expect(pano.rgba.some((v, idx) => idx % 4 === 0 && v > 150)).toBe(true);

    const cross = buildTransverseImages(vol, shape, fovMm, spline, 0.5, [-5, -3, -1, 1, 3, 5], 500, 2000, false, "normal");
    expect(cross).toHaveLength(6);
    expect(cross[0].image.width).toBe(96);
    expect(cross[0].image.height).toBe(128);
  });

  it("renders Cephalometric projections (lateral, lateral_r, frontal) and TMJ oblique views", () => {
    const { vol, shape, fovMm } = makeSyntheticVolume();
    for (const orient of ["lateral", "lateral_r", "frontal"] as const) {
      for (const mode of ["radiograph", "mip", "soft"] as const) {
        const ceph = buildCephalometricImage(vol, shape, fovMm, orient, mode, 5, 500, 2000, false, "normal");
        expect(ceph.width).toBe(32);
        expect(ceph.height).toBe(24);
        expect(ceph.rgba.length).toBe(32 * 24 * 4);
      }
    }
    const tmj = buildTmjImage(vol, shape, fovMm, "right", "sagittal", 22, 0, 0.6, 500, 2000, false, "normal");
    expect(tmj.width).toBe(128);
    expect(tmj.height).toBe(128);
  });

  it("computes non-reloading CSS slot geometry across all layout modes", () => {
    expect(computeThreeSlotStyle(false, "2x2")).toEqual({});
    expect(computeThreeSlotStyle(true, "2x2").width).toBe("calc(50% - 9px)");
    expect(computeThreeSlotStyle(true, "3d_slices").width).toBe("calc(66% - 9px)");
    expect(computeThreeSlotStyle(true, "row").width).toBe("calc(25% - 8px)");
    expect(computeThreeSlotStyle(true, "3d").width).toBe("100%");
    expect(computeThreeSlotStyle(true, "panoramic").visibility).toBe("hidden");
    expect(computeThreeSlotStyle(true, "ceph").visibility).toBe("hidden");
    expect(computeThreeSlotStyle(true, "tmj").visibility).toBe("hidden");
    expect(computeThreeSlotStyle(true, "transverse").visibility).toBe("hidden");
    expect(computeThreeSlotStyle(true, "2x2", 44, 58, false).visibility).toBe("hidden");
    expect(computeThreeSlotStyle(true, "3d", 44, 58, false).visibility).toBe("hidden");
    expect(computeThreeSlotStyle(true, "2x2", 44, 0, true).height).toBe("calc((calc(100% - 44px - 0px) - 18px) / 2)");
  });
});
