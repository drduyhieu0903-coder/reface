/**
 * Pure numerical resampling & multi-mode diagnostic rendering engine for CBCT / CT DICOM volumes.
 *
 * Volume layout: Int16Array in C-order with shape [nY, nZ, nX]
 *   Y = Superior (0 Inferior -> nY-1 Superior)
 *   Z = Anterior (0 Posterior -> nZ-1 Anterior)
 *   X = Patient Left (0 Right -> nX-1 Left)
 */

import type { CSSProperties } from "react";
import type { DicomCephMode, DicomCephOrient, DicomFilterMode, DicomViewMode } from "@/features/collab";

export type VolumeShapeYzx = [number, number, number];
export type FovMmXyz = [number, number, number];

export type DiagnosticImage = {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  mmPerPxX: number;
  mmPerPxY: number;
};

export type ArchSplinePoint = {
  fx: number;
  fz: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  arcMm: number;
};

export type ArchSpline = {
  points: ArchSplinePoint[];
  totalArcMm: number;
};

export const DEFAULT_ARCH_CURVE: [number, number][] = [
  [0.24, 0.25],
  [0.27, 0.45],
  [0.34, 0.64],
  [0.50, 0.76],
  [0.66, 0.64],
  [0.73, 0.45],
  [0.76, 0.25],
];

export const MULTI_VIEW_MODES: readonly DicomViewMode[] = ["2x2", "3d_slices", "row"];

export function isThreeVisibleMode(mode: DicomViewMode): boolean {
  return mode === "2x2" || mode === "3d_slices" || mode === "row" || mode === "3d";
}

/** Compute exact CSS slot rectangle for keeping the 3D Studio iframe mounted without reloading. */
export function computeThreeSlotStyle(
  active: boolean,
  viewMode: DicomViewMode,
  topOffsetPx = 44,
  bottomOffsetPx = 58,
  useMeshStudio = true,
): CSSProperties {
  if (!active) return {};
  if (!useMeshStudio) {
    return {
      position: "absolute",
      inset: 0,
      width: "100%",
      height: "100%",
      visibility: "hidden",
      pointerEvents: "none",
      zIndex: 0,
    };
  }
  const usableH = `calc(100% - ${topOffsetPx}px - ${bottomOffsetPx}px)`;
  if (viewMode === "2x2") {
    return {
      position: "absolute",
      top: topOffsetPx + 6,
      left: 6,
      width: "calc(50% - 9px)",
      height: `calc((${usableH} - 18px) / 2)`,
      borderRadius: "10px",
      zIndex: 15,
    };
  }
  if (viewMode === "3d_slices") {
    return {
      position: "absolute",
      top: topOffsetPx + 6,
      left: 6,
      width: "calc(66% - 9px)",
      height: `calc(${usableH} - 12px)`,
      borderRadius: "10px",
      zIndex: 15,
    };
  }
  if (viewMode === "row") {
    return {
      position: "absolute",
      top: topOffsetPx + 6,
      left: 6,
      width: "calc(25% - 8px)",
      height: `calc(${usableH} - 12px)`,
      borderRadius: "10px",
      zIndex: 15,
    };
  }
  if (viewMode === "3d") {
    return {
      position: "absolute",
      top: topOffsetPx,
      left: 0,
      width: "100%",
      height: usableH,
      borderRadius: 0,
      zIndex: 15,
    };
  }
  // Full 2D diagnostic modes (Axial, Coronal, Sagittal, Panoramic, Ceph, TMJ, Transverse):
  // keep the WebGL iframe alive underneath with zero reload cost when returning to 2x2 / 3D.
  return {
    position: "absolute",
    inset: 0,
    width: "100%",
    height: "100%",
    visibility: "hidden",
    pointerEvents: "none",
    zIndex: 0,
  };
}

/** Replace out-of-FOV cylinder sentinel padding (e.g. legacy int16 32767 clamped to 3071) with air (-1024). */
export function sanitizeVolumeCorners(vol: Int16Array, shape: VolumeShapeYzx): Int16Array {
  const [nY, nZ, nX] = shape;
  if (nY < 2 || nZ < 2 || nX < 2) return vol;
  const yMid = nY >> 1;
  const zStride = nX;
  const yStride = nZ * nX;
  const cornerVals = [
    vol[0],
    vol[nX - 1],
    vol[(nZ - 1) * zStride],
    vol[(nZ - 1) * zStride + (nX - 1)],
    vol[yMid * yStride],
    vol[yMid * yStride + nX - 1],
    vol[yMid * yStride + (nZ - 1) * zStride],
    vol[yMid * yStride + (nZ - 1) * zStride + (nX - 1)],
  ];
  const highCount = cornerVals.filter((v) => v >= 3060).length;
  if (highCount < 6) return vol;
  const cleaned = new Int16Array(vol);
  for (let i = 0; i < cleaned.length; i++) {
    if (cleaned[i] >= 3068) cleaned[i] = -1024;
  }
  return cleaned;
}

export function sampleTrilinear(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  y: number,
  z: number,
  x: number,
): number {
  const [nY, nZ, nX] = shape;
  if (y < 0 || y > nY - 1 || z < 0 || z > nZ - 1 || x < 0 || x > nX - 1) return -1024;
  const y0 = y | 0;
  const z0 = z | 0;
  const x0 = x | 0;
  const y1 = y0 < nY - 1 ? y0 + 1 : y0;
  const z1 = z0 < nZ - 1 ? z0 + 1 : z0;
  const x1 = x0 < nX - 1 ? x0 + 1 : x0;
  const ty = y - y0;
  const tz = z - z0;
  const tx = x - x0;

  const yStride = nZ * nX;
  const o00 = y0 * yStride + z0 * nX;
  const o01 = y0 * yStride + z1 * nX;
  const o10 = y1 * yStride + z0 * nX;
  const o11 = y1 * yStride + z1 * nX;

  const c00 = vol[o00 + x0] + (vol[o00 + x1] - vol[o00 + x0]) * tx;
  const c01 = vol[o01 + x0] + (vol[o01 + x1] - vol[o01 + x0]) * tx;
  const c10 = vol[o10 + x0] + (vol[o10 + x1] - vol[o10 + x0]) * tx;
  const c11 = vol[o11 + x0] + (vol[o11 + x1] - vol[o11 + x0]) * tx;

  const c0 = c00 + (c01 - c00) * tz;
  const c1 = c10 + (c11 - c10) * tz;
  return c0 + (c1 - c0) * ty;
}

export function applyGrayFilter(
  gray: Uint8ClampedArray,
  w: number,
  h: number,
  mode: DicomFilterMode,
): Uint8ClampedArray {
  if (mode === "normal" || w < 3 || h < 3) return gray;
  const out = new Uint8ClampedArray(gray.length);
  if (mode === "contrast") {
    for (let i = 0; i < gray.length; i++) {
      const n = gray[i] / 255;
      // Smooth S-curve enhancing midtone trabecular/root contrast
      const s = n < 0.5 ? 2 * n * n : 1 - Math.pow(-2 * n + 2, 2) / 2;
      out[i] = Math.round(Math.max(0, Math.min(255, (0.3 * n + 0.7 * s) * 255)));
    }
    return out;
  }
  // sharpen (3x3 unsharp mask)
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (y === 0 || y === h - 1 || x === 0 || x === w - 1) {
        out[idx] = gray[idx];
        continue;
      }
      const v =
        gray[idx] * 1.8 -
        0.2 * (gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w]);
      out[idx] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  return out;
}

function grayToRgba(gray: Uint8ClampedArray): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(gray.length * 4);
  for (let i = 0; i < gray.length; i++) {
    const g = gray[i];
    const o = i * 4;
    rgba[o] = g;
    rgba[o + 1] = g;
    rgba[o + 2] = g;
    rgba[o + 3] = 255;
  }
  return rgba;
}

function mapHuToGray(hu: number, lo: number, invWw: number, invert: boolean): number {
  let g = (hu - lo) * invWw;
  if (g < 0) g = 0;
  else if (g > 255) g = 255;
  return invert ? 255 - g : g;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Auto-detect 7-point dental arch spline control points [fx, fz] on the axial dental level. */
export function detectDentalArchCurve(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  hintAxialFrac?: number,
): [number, number][] {
  const [nY, nZ, nX] = shape;
  if (nY < 8 || nZ < 8 || nX < 8) return DEFAULT_ARCH_CURVE.map((p) => [p[0], p[1]]);

  const yStart = Math.max(0, Math.floor((hintAxialFrac !== undefined ? Math.max(0.2, hintAxialFrac - 0.14) : 0.28) * nY));
  const yEnd = Math.min(nY - 1, Math.ceil((hintAxialFrac !== undefined ? Math.min(0.68, hintAxialFrac + 0.14) : 0.58) * nY));
  const yStride = nZ * nX;

  let bestY = Math.round((yStart + yEnd) * 0.5);
  let bestScore = -1;
  for (let y = yStart; y <= yEnd; y++) {
    let score = 0;
    const yOff = y * yStride;
    for (let z = Math.floor(nZ * 0.3); z < Math.floor(nZ * 0.88); z += 2) {
      const rOff = yOff + z * nX;
      for (let x = Math.floor(nX * 0.16); x < Math.floor(nX * 0.84); x += 2) {
        if (vol[rOff + x] >= 850) score++;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestY = y;
    }
  }

  if (bestScore < 18) return DEFAULT_ARCH_CURVE.map((p) => [p[0], p[1]]);

  // Scan 7 angular sectors from Right posterior (-125 deg) through Anterior (0 deg, +Z) to Left posterior (+125 deg)
  const cx = nX * 0.5;
  const cz = nZ * 0.42;
  const maxR = Math.min(nX, nZ) * 0.42;
  const minR = Math.min(nX, nZ) * 0.12;
  const anglesDeg = [-122, -88, -46, 0, 46, 88, 122];
  const detected: [number, number][] = [];
  let hits = 0;

  for (let i = 0; i < anglesDeg.length; i++) {
    const rad = (anglesDeg[i] * Math.PI) / 180;
    const dx = Math.sin(rad);
    const dz = Math.cos(rad);
    let sumR = 0;
    let sumW = 0;
    for (let r = minR; r <= maxR; r += 1.0) {
      const sx = cx + dx * r;
      const sz = cz + dz * r;
      const hu = sampleTrilinear(vol, shape, bestY, sz, sx);
      if (hu >= 650) {
        const w = Math.min(hu - 600, 1800);
        sumR += r * w;
        sumW += w;
      }
    }
    if (sumW > 1200) {
      const mr = sumR / sumW;
      detected.push([
        Math.max(0.08, Math.min(0.92, (cx + dx * mr) / Math.max(1, nX - 1))),
        Math.max(0.08, Math.min(0.92, (cz + dz * mr) / Math.max(1, nZ - 1))),
      ]);
      hits++;
    } else {
      detected.push([DEFAULT_ARCH_CURVE[i][0], DEFAULT_ARCH_CURVE[i][1]]);
    }
  }

  if (hits < 4) return DEFAULT_ARCH_CURVE.map((p) => [p[0], p[1]]);
  // Gentle 3-tap smoothing to prevent jagged arch kinks
  return detected.map((pt, idx) => {
    if (idx === 0 || idx === detected.length - 1) return pt;
    const prev = detected[idx - 1];
    const next = detected[idx + 1];
    return [
      Number((0.25 * prev[0] + 0.5 * pt[0] + 0.25 * next[0]).toFixed(4)),
      Number((0.25 * prev[1] + 0.5 * pt[1] + 0.25 * next[1]).toFixed(4)),
    ];
  });
}

function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/** Uniform arc-length Catmull-Rom dental arch spline with outward normal in mm space. */
export function buildArchSpline(
  controlPts: [number, number][],
  fovMm: FovMmXyz,
  numSamples = 240,
): ArchSpline {
  const pts = controlPts.length >= 3 ? controlPts : DEFAULT_ARCH_CURVE;
  const dense: [number, number][] = [];
  const subPerSeg = 24;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    for (let s = 0; s < subPerSeg; s++) {
      const t = s / subPerSeg;
      dense.push([
        clamp01(catmullRom(p0[0], p1[0], p2[0], p3[0], t)),
        clamp01(catmullRom(p0[1], p1[1], p2[1], p3[1], t)),
      ]);
    }
  }
  dense.push([clamp01(pts[pts.length - 1][0]), clamp01(pts[pts.length - 1][1])]);

  const fovX = Math.max(1e-3, fovMm[0]);
  const fovZ = Math.max(1e-3, fovMm[2]);
  const cumMm: number[] = [0];
  for (let i = 1; i < dense.length; i++) {
    const dx = (dense[i][0] - dense[i - 1][0]) * fovX;
    const dz = (dense[i][1] - dense[i - 1][1]) * fovZ;
    cumMm.push(cumMm[i - 1] + Math.hypot(dx, dz));
  }
  const totalArcMm = Math.max(1, cumMm[cumMm.length - 1]);

  const uniform: { fx: number; fz: number; arcMm: number }[] = [];
  let cursor = 0;
  for (let i = 0; i < numSamples; i++) {
    const target = (i / Math.max(1, numSamples - 1)) * totalArcMm;
    while (cursor < cumMm.length - 2 && cumMm[cursor + 1] < target) cursor++;
    const segLen = Math.max(1e-6, cumMm[cursor + 1] - cumMm[cursor]);
    const alpha = Math.max(0, Math.min(1, (target - cumMm[cursor]) / segLen));
    uniform.push({
      fx: dense[cursor][0] + (dense[cursor + 1][0] - dense[cursor][0]) * alpha,
      fz: dense[cursor][1] + (dense[cursor + 1][1] - dense[cursor][1]) * alpha,
      arcMm: target,
    });
  }

  const out: ArchSplinePoint[] = uniform.map((p, idx) => {
    const prev = uniform[Math.max(0, idx - 1)];
    const next = uniform[Math.min(uniform.length - 1, idx + 1)];
    let tx = (next.fx - prev.fx) * fovX;
    let tz = (next.fz - prev.fz) * fovZ;
    const len = Math.hypot(tx, tz) || 1;
    tx /= len;
    tz /= len;
    // Outward (buccal) normal for Right->Anterior->Left curve: (-tz, tx)
    const nx = -tz;
    const nz = tx;
    return { fx: p.fx, fz: p.fz, tx, tz, nx, nz, arcMm: p.arcMm };
  });

  return { points: out, totalArcMm };
}

export function buildOrthogonalImage(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  fovMm: FovMmXyz,
  plane: "axial" | "coronal" | "sagittal",
  axialFrac: number,
  coronalFrac: number,
  sagittalFrac: number,
  wl: number,
  ww: number,
  useMip: boolean,
  slabHalf: number,
  invert: boolean,
  filter: DicomFilterMode = "normal",
): DiagnosticImage {
  const [nY, nZ, nX] = shape;
  const ix = Math.round(clamp01(sagittalFrac) * (nX - 1));
  const iy = Math.round(clamp01(axialFrac) * (nY - 1));
  const iz = Math.round(clamp01(coronalFrac) * (nZ - 1));
  const lo = wl - ww * 0.5;
  const invWw = 255.0 / Math.max(1, ww);
  const zStride = nX;
  const yStride = nZ * nX;

  let width = 1;
  let height = 1;
  let mmPerPxX = 1;
  let mmPerPxY = 1;
  let gray: Uint8ClampedArray;

  if (plane === "axial") {
    width = nX;
    height = nZ;
    mmPerPxX = fovMm[0] / Math.max(1, nX);
    mmPerPxY = fovMm[2] / Math.max(1, nZ);
    gray = new Uint8ClampedArray(width * height);
    const y0 = useMip ? Math.max(0, iy - slabHalf) : iy;
    const y1 = useMip ? Math.min(nY - 1, iy + slabHalf) : iy;
    for (let py = 0; py < height; py++) {
      const zIdx = nZ - 1 - py;
      const row = py * width;
      for (let xIdx = 0; xIdx < width; xIdx++) {
        let val = -1024;
        if (y0 === y1) {
          val = vol[y0 * yStride + zIdx * zStride + xIdx];
        } else {
          for (let y = y0; y <= y1; y++) {
            const v = vol[y * yStride + zIdx * zStride + xIdx];
            if (v > val) val = v;
          }
        }
        gray[row + xIdx] = mapHuToGray(val, lo, invWw, invert);
      }
    }
  } else if (plane === "coronal") {
    width = nX;
    height = nY;
    mmPerPxX = fovMm[0] / Math.max(1, nX);
    mmPerPxY = fovMm[1] / Math.max(1, nY);
    gray = new Uint8ClampedArray(width * height);
    const z0 = useMip ? Math.max(0, iz - slabHalf) : iz;
    const z1 = useMip ? Math.min(nZ - 1, iz + slabHalf) : iz;
    for (let py = 0; py < height; py++) {
      const yIdx = nY - 1 - py;
      const yOff = yIdx * yStride;
      const row = py * width;
      for (let xIdx = 0; xIdx < width; xIdx++) {
        let val = -1024;
        if (z0 === z1) {
          val = vol[yOff + z0 * zStride + xIdx];
        } else {
          for (let z = z0; z <= z1; z++) {
            const v = vol[yOff + z * zStride + xIdx];
            if (v > val) val = v;
          }
        }
        gray[row + xIdx] = mapHuToGray(val, lo, invWw, invert);
      }
    }
  } else {
    width = nZ;
    height = nY;
    mmPerPxX = fovMm[2] / Math.max(1, nZ);
    mmPerPxY = fovMm[1] / Math.max(1, nY);
    gray = new Uint8ClampedArray(width * height);
    const x0 = useMip ? Math.max(0, ix - slabHalf) : ix;
    const x1 = useMip ? Math.min(nX - 1, ix + slabHalf) : ix;
    for (let py = 0; py < height; py++) {
      const yIdx = nY - 1 - py;
      const yOff = yIdx * yStride;
      const row = py * width;
      for (let pxX = 0; pxX < width; pxX++) {
        const zIdx = nZ - 1 - pxX;
        const baseOff = yOff + zIdx * zStride;
        let val = -1024;
        if (x0 === x1) {
          val = vol[baseOff + x0];
        } else {
          for (let x = x0; x <= x1; x++) {
            const v = vol[baseOff + x];
            if (v > val) val = v;
          }
        }
        gray[row + pxX] = mapHuToGray(val, lo, invWw, invert);
      }
    }
  }

  const filtered = applyGrayFilter(gray, width, height, filter);
  return { width, height, rgba: grayToRgba(filtered), mmPerPxX, mmPerPxY };
}

/** Curved Dental Panoramic (OPG) reconstruction along an arch spline. */
export function buildPanoramicImage(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  fovMm: FovMmXyz,
  spline: ArchSpline,
  thicknessMm: number,
  useMip: boolean,
  wl: number,
  ww: number,
  invert: boolean,
  filter: DicomFilterMode = "normal",
): DiagnosticImage {
  const [nY, nZ, nX] = shape;
  const width = spline.points.length;
  const height = nY;
  const halfMm = Math.max(0.5, thicknessMm * 0.5);
  const stepMm = Math.max(0.65, Math.min(fovMm[0] / Math.max(1, nX), fovMm[2] / Math.max(1, nZ)));
  const nSteps = Math.max(1, Math.round((halfMm * 2) / stepMm));
  const lo = wl - ww * 0.5;
  const invWw = 255.0 / Math.max(1, ww);
  const gray = new Uint8ClampedArray(width * height);

  // Precompute sample coordinates along buccal-lingual normal for every column
  const sampleCoords: { xs: Float32Array; zs: Float32Array }[] = spline.points.map((pt) => {
    const xs = new Float32Array(nSteps);
    const zs = new Float32Array(nSteps);
    for (let s = 0; s < nSteps; s++) {
      const d = nSteps === 1 ? 0 : -halfMm + (s / (nSteps - 1)) * (halfMm * 2);
      const fx = pt.fx + (pt.nx * d) / Math.max(1e-3, fovMm[0]);
      const fz = pt.fz + (pt.nz * d) / Math.max(1e-3, fovMm[2]);
      xs[s] = fx * (nX - 1);
      zs[s] = fz * (nZ - 1);
    }
    return { xs, zs };
  });

  // For radiographic ray-sum mode, compute adaptive dynamic range so teeth/roots pop sharply
  const rawBuf = useMip ? null : new Float32Array(width * height);
  let minSum = Infinity;
  let maxSum = -Infinity;

  for (let py = 0; py < height; py++) {
    const yIdx = nY - 1 - py;
    const row = py * width;
    for (let px = 0; px < width; px++) {
      const { xs, zs } = sampleCoords[px];
      if (useMip) {
        let maxHu = -1024;
        for (let s = 0; s < nSteps; s++) {
          const hu = sampleTrilinear(vol, shape, yIdx, zs[s], xs[s]);
          if (hu > maxHu) maxHu = hu;
        }
        gray[row + px] = mapHuToGray(maxHu, lo, invWw, invert);
      } else {
        let sum = 0;
        for (let s = 0; s < nSteps; s++) {
          const hu = sampleTrilinear(vol, shape, yIdx, zs[s], xs[s]);
          sum += Math.max(0, hu + 750);
        }
        const avg = sum / nSteps;
        rawBuf![row + px] = avg;
        if (avg < minSum) minSum = avg;
        if (avg > maxSum) maxSum = avg;
      }
    }
  }

  if (!useMip && rawBuf) {
    const range = Math.max(1, maxSum - minSum);
    // Honor WL/WW slightly while keeping crisp diagnostic radiograph contrast
    const bias = Math.max(-0.35, Math.min(0.35, (500 - wl) / 3000));
    const gain = Math.max(0.55, Math.min(2.4, 2000 / Math.max(250, ww)));
    for (let i = 0; i < rawBuf.length; i++) {
      let norm = ((rawBuf[i] - minSum) / range) * gain + bias;
      norm = Math.max(0, Math.min(1, norm));
      const g = Math.round(norm * 255);
      gray[i] = invert ? 255 - g : g;
    }
  }

  const filtered = applyGrayFilter(gray, width, height, filter);
  return {
    width,
    height,
    rgba: grayToRgba(filtered),
    mmPerPxX: spline.totalArcMm / Math.max(1, width),
    mmPerPxY: fovMm[1] / Math.max(1, height),
  };
}

/** Parallel-ray 1:1 Cephalometric CBCT projection (Lateral, Lateral R, Lateral L, Frontal PA). */
export function buildCephalometricImage(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  fovMm: FovMmXyz,
  orient: DicomCephOrient,
  cephMode: DicomCephMode,
  tiltDeg: number,
  wl: number,
  ww: number,
  invert: boolean,
  filter: DicomFilterMode = "normal",
): DiagnosticImage {
  const [nY, nZ, nX] = shape;
  const isFrontal = orient === "frontal";
  const width = isFrontal ? nX : nZ;
  const height = nY;
  const mmPerPxX = (isFrontal ? fovMm[0] : fovMm[2]) / Math.max(1, width);
  const mmPerPxY = fovMm[1] / Math.max(1, height);

  const lo = wl - ww * 0.5;
  const invWw = 255.0 / Math.max(1, ww);
  const rad = (tiltDeg * Math.PI) / 180;
  const cosT = Math.cos(rad);
  const sinT = Math.sin(rad);
  const cx = (width - 1) * 0.5;
  const cy = (height - 1) * 0.5;

  let dStart = 0;
  let dEnd = isFrontal ? nZ - 1 : nX - 1;
  if (orient === "lateral_r") dEnd = Math.max(1, Math.floor(nX * 0.52));
  if (orient === "lateral_l") dStart = Math.min(nX - 2, Math.floor(nX * 0.48));

  const gray = new Uint8ClampedArray(width * height);
  const rawBuf = cephMode === "mip" ? null : new Float32Array(width * height);
  let maxVal = 1e-4;
  const rayStep = Math.max(1, Math.floor((dEnd - dStart) / 96));

  for (let py = 0; py < height; py++) {
    const dy = py - cy;
    const row = py * width;
    for (let px = 0; px < width; px++) {
      const dx = px - cx;
      const rx = cx + dx * cosT - dy * sinT;
      const ry = cy + dx * sinT + dy * cosT;
      const yIdx = nY - 1 - ry;
      if (yIdx < 0 || yIdx > nY - 1 || rx < 0 || rx > width - 1) {
        if (rawBuf) rawBuf[row + px] = 0;
        else gray[row + px] = invert ? 255 : 0;
        continue;
      }
      if (cephMode === "mip") {
        let maxHu = -1024;
        for (let d = dStart; d <= dEnd; d += rayStep) {
          const hu = isFrontal
            ? sampleTrilinear(vol, shape, yIdx, d, rx)
            : sampleTrilinear(vol, shape, yIdx, rx, d);
          if (hu > maxHu) maxHu = hu;
        }
        gray[row + px] = mapHuToGray(maxHu, lo, invWw, invert);
      } else {
        let boneSum = 0;
        let softSum = 0;
        let count = 0;
        for (let d = dStart; d <= dEnd; d += rayStep) {
          const hu = isFrontal
            ? sampleTrilinear(vol, shape, yIdx, d, rx)
            : sampleTrilinear(vol, shape, yIdx, rx, d);
          if (hu > 120) boneSum += Math.min(2500, hu - 80);
          else if (hu > -420) softSum += (hu + 420) * 0.45;
          count++;
        }
        const boneAvg = count > 0 ? boneSum / count : 0;
        const softAvg = count > 0 ? softSum / count : 0;
        const val = cephMode === "soft" ? boneAvg + softAvg * 1.15 : boneAvg + softAvg * 0.18;
        rawBuf![row + px] = val;
        if (val > maxVal) maxVal = val;
      }
    }
  }

  if (cephMode !== "mip" && rawBuf) {
    const gamma = cephMode === "soft" ? 0.62 : 0.72;
    const gain = Math.max(0.5, Math.min(2.6, 2000 / Math.max(250, ww)));
    const bias = Math.max(-0.25, Math.min(0.25, (500 - wl) / 3200));
    for (let i = 0; i < rawBuf.length; i++) {
      let norm = Math.pow(Math.max(0, rawBuf[i] / maxVal), gamma) * gain + bias;
      norm = Math.max(0, Math.min(1, norm));
      const g = Math.round(norm * 255);
      gray[i] = invert ? 255 - g : g;
    }
  }

  const filtered = applyGrayFilter(gray, width, height, filter);
  return { width, height, rgba: grayToRgba(filtered), mmPerPxX, mmPerPxY };
}

/** Oblique condylar TMJ sagittal / coronal cross-section (64 mm x 64 mm). */
export function buildTmjImage(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  fovMm: FovMmXyz,
  side: "right" | "left",
  kind: "sagittal" | "coronal",
  angleDeg: number,
  offsetFrac: number,
  axialFrac: number,
  wl: number,
  ww: number,
  invert: boolean,
  filter: DicomFilterMode = "normal",
): DiagnosticImage {
  const [nY, nZ, nX] = shape;
  const size = 128;
  const fovPatchMm = 64.0;
  const mmPerPx = fovPatchMm / size;
  const lo = wl - ww * 0.5;
  const invWw = 255.0 / Math.max(1, ww);

  // Typical condylar center in normalized volume coordinates
  const sign = side === "right" ? 1 : -1;
  const cxMm = ((side === "right" ? 0.24 : 0.76) - 0.5) * fovMm[0];
  const czMm = (0.36 + offsetFrac * 0.14 - 0.5) * fovMm[2];
  const cyMm = (clamp01(axialFrac) - 0.5) * fovMm[1];

  const rad = (angleDeg * sign * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  // Horizontal basis vector (hx, hz)
  const hx = kind === "coronal" ? cosA : -sinA;
  const hz = kind === "coronal" ? sinA : cosA;

  const gray = new Uint8ClampedArray(size * size);
  for (let py = 0; py < size; py++) {
    const dyMm = (0.5 - py / (size - 1)) * fovPatchMm;
    const yIdx = ((cyMm + dyMm) / Math.max(1e-3, fovMm[1]) + 0.5) * (nY - 1);
    const row = py * size;
    for (let px = 0; px < size; px++) {
      const dhMm = (px / (size - 1) - 0.5) * fovPatchMm;
      const xIdx = ((cxMm + hx * dhMm) / Math.max(1e-3, fovMm[0]) + 0.5) * (nX - 1);
      const zIdx = ((czMm + hz * dhMm) / Math.max(1e-3, fovMm[2]) + 0.5) * (nZ - 1);
      const hu = sampleTrilinear(vol, shape, yIdx, zIdx, xIdx);
      gray[row + px] = mapHuToGray(hu, lo, invWw, invert);
    }
  }

  const filtered = applyGrayFilter(gray, size, size, filter);
  return { width: size, height: size, rgba: grayToRgba(filtered), mmPerPxX: mmPerPx, mmPerPxY: mmPerPx };
}

/** Serial perpendicular dental/implant cross-sections around a position along the arch spline. */
export function buildTransverseImages(
  vol: Int16Array,
  shape: VolumeShapeYzx,
  fovMm: FovMmXyz,
  spline: ArchSpline,
  posFrac: number,
  offsetsMm: readonly number[],
  wl: number,
  ww: number,
  invert: boolean,
  filter: DicomFilterMode = "normal",
): { offsetMm: number; image: DiagnosticImage }[] {
  const [nY, nZ, nX] = shape;
  const width = 96;
  const height = 128;
  const patchW = 48.0;
  const patchH = Math.min(80.0, Math.max(48.0, fovMm[1] * 0.55));
  const lo = wl - ww * 0.5;
  const invWw = 255.0 / Math.max(1, ww);
  const centerArc = clamp01(posFrac) * spline.totalArcMm;
  const centerY = 0.44; // mid-dental vertical window

  const findPointAtArc = (arcMm: number): ArchSplinePoint => {
    const clamped = Math.max(0, Math.min(spline.totalArcMm, arcMm));
    let best = spline.points[0];
    let bestD = Infinity;
    for (let i = 0; i < spline.points.length; i++) {
      const d = Math.abs(spline.points[i].arcMm - clamped);
      if (d < bestD) {
        bestD = d;
        best = spline.points[i];
      }
    }
    return best;
  };

  return offsetsMm.map((offsetMm) => {
    const pt = findPointAtArc(centerArc + offsetMm);
    const gray = new Uint8ClampedArray(width * height);
    for (let py = 0; py < height; py++) {
      const dyMm = (0.5 - py / (height - 1)) * patchH;
      const yIdx = (centerY + dyMm / Math.max(1e-3, fovMm[1])) * (nY - 1);
      const row = py * width;
      for (let px = 0; px < width; px++) {
        // Left = Lingual (-normal), Right = Buccal (+normal)
        const dMm = (px / (width - 1) - 0.5) * patchW;
        const xIdx = (pt.fx + (pt.nx * dMm) / Math.max(1e-3, fovMm[0])) * (nX - 1);
        const zIdx = (pt.fz + (pt.nz * dMm) / Math.max(1e-3, fovMm[2])) * (nZ - 1);
        const hu = sampleTrilinear(vol, shape, yIdx, zIdx, xIdx);
        gray[row + px] = mapHuToGray(hu, lo, invWw, invert);
      }
    }
    const filtered = applyGrayFilter(gray, width, height, filter);
    return {
      offsetMm,
      image: {
        width,
        height,
        rgba: grayToRgba(filtered),
        mmPerPxX: patchW / width,
        mmPerPxY: patchH / height,
      },
    };
  });
}
