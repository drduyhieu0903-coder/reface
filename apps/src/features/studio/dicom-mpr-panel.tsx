import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Maximize2,
  Minimize2,
  Pin,
  Radio,
  ScanLine,
  Scissors,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { type DicomClipAxis, type DicomSyncState, resolveRuntimeWsOrigin } from "@/features/collab";
import { request } from "@/shared/api/client";
import { appPath } from "@/shared/lib/basepath";
import { useLocale } from "@/shared/i18n/locale";

export type DicomBoundsMm = {
  min: [number, number, number];
  max: [number, number, number];
};

export type DicomMeta = {
  has_volume: boolean;
  format?: string;
  shape_yzx?: [number, number, number];
  spacing_mm?: [number, number, number];
  original_shape_zyx?: [number, number, number];
  original_spacing_mm?: [number, number, number];
  fov_mm?: [number, number, number];
  bounds_mm?: DicomBoundsMm;
  mesh_bounds_mm?: DicomBoundsMm;
  hu_range?: [number, number];
  hu_calibration?: string;
  modality?: string;
  series_description?: string;
  slice_count?: number;
  preset?: string;
  iso_hu?: number;
  airway?: { volume_cm3: number; min_area_mm2: number } | null;
  volume_bytes_gz?: number;
};

export type DicomSliceMessage = {
  bounds: DicomBoundsMm;
  axial: number;
  coronal: number;
  sagittal: number;
  clip_axis: DicomClipAxis;
  clip_flip: boolean;
  show_planes: boolean;
};

type WindowPreset = {
  id: string;
  labelEn: string;
  labelVi: string;
  wl: number;
  ww: number;
};

const WINDOW_PRESETS: WindowPreset[] = [
  { id: "bone", labelEn: "Bone", labelVi: "Xương", wl: 500, ww: 2000 },
  { id: "dental", labelEn: "Dental", labelVi: "Răng / Tủy", wl: 900, ww: 2800 },
  { id: "soft", labelEn: "Soft", labelVi: "Mô mềm", wl: 50, ww: 400 },
  { id: "airway", labelEn: "Airway", labelVi: "Đường thở", wl: -500, ww: 1400 },
  { id: "brain", labelEn: "Brain", labelVi: "Nhu mô", wl: 40, ww: 120 },
];

const DEFAULT_STATE: DicomSyncState = {
  axial: 0.5,
  coronal: 0.5,
  sagittal: 0.5,
  wl: 500,
  ww: 2000,
  preset: "bone",
  clip_axis: "none",
  clip_flip: false,
  show_planes: false,
  mip: false,
};

type PlaneKind = "axial" | "coronal" | "sagittal" | "panoramic";

async function fetchPublicDicomResource(
  token: string,
  endpoint: "dicom-meta" | "dicom-volume",
  modelId: string | undefined,
  signal: AbortSignal,
): Promise<Response> {
  const qs = modelId ? `?model_id=${encodeURIComponent(modelId)}` : "";
  const canonical = `/api/v1/public/canvas/${endpoint}${qs}`;
  try {
    const wsOrigin = await resolveRuntimeWsOrigin();
    const httpOrigin = wsOrigin ? wsOrigin.replace(/^wss:/i, "https:") : null;
    if (httpOrigin) {
      const directRes = await fetch(`${httpOrigin}${canonical}`, {
        method: "GET",
        signal,
        credentials: "omit",
        cache: "no-store",
        referrerPolicy: "no-referrer",
        headers: { Authorization: `Bearer ${token}` },
      });
      if (directRes.ok) return directRes;
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
  }
  return fetch(appPath(canonical), {
    method: "GET",
    signal,
    credentials: "omit",
    cache: "no-store",
    referrerPolicy: "no-referrer",
    headers: { Authorization: `Bearer ${token}` },
  });
}

async function decodeVolumeBuffer(buf: ArrayBuffer): Promise<Int16Array> {
  const u8 = new Uint8Array(buf);
  if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b && typeof DecompressionStream !== "undefined") {
    const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"));
    const decompressed = await new Response(stream).arrayBuffer();
    return new Int16Array(decompressed);
  }
  return new Int16Array(buf);
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.5));
}

function sliceCoordMm(bounds: DicomBoundsMm | undefined, axis: 0 | 1 | 2, frac: number): number {
  if (!bounds) return 0;
  return bounds.min[axis] + frac * (bounds.max[axis] - bounds.min[axis]);
}

function drawSliceCanvas(
  canvas: HTMLCanvasElement | null,
  vol: Int16Array,
  shape: [number, number, number],
  plane: PlaneKind,
  state: DicomSyncState,
  invert: boolean,
  slabHalf: number,
): void {
  if (!canvas) return;
  const [nY, nZ, nX] = shape;
  const ix = Math.round(clamp01(state.sagittal) * (nX - 1));
  const iy = Math.round(clamp01(state.axial) * (nY - 1));
  const iz = Math.round(clamp01(state.coronal) * (nZ - 1));

  let width = 1;
  let height = 1;
  let crossX = -1;
  let crossY = -1;
  let crossColorV = "#f59e0b";
  let crossColorH = "#06b6d4";

  if (plane === "axial") {
    width = nX;
    height = nZ;
    crossX = ix;
    crossY = nZ - 1 - iz;
    crossColorV = "#f59e0b"; // sagittal
    crossColorH = "#06b6d4"; // coronal
  } else if (plane === "coronal") {
    width = nX;
    height = nY;
    crossX = ix;
    crossY = nY - 1 - iy;
    crossColorV = "#f59e0b"; // sagittal
    crossColorH = "#10b981"; // axial
  } else if (plane === "sagittal") {
    width = nZ;
    height = nY;
    crossX = nZ - 1 - iz;
    crossY = nY - 1 - iy;
    crossColorV = "#06b6d4"; // coronal
    crossColorH = "#10b981"; // axial
  } else {
    // Panoramic AP-projection MIP (full jaw/skull X-ray view)
    width = nX;
    height = nY;
    crossX = ix;
    crossY = nY - 1 - iy;
    crossColorV = "#f59e0b";
    crossColorH = "#10b981";
  }

  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const img = ctx.createImageData(width, height);
  const px = img.data;
  const lo = state.wl - state.ww * 0.5;
  const invWw = 255.0 / Math.max(1, state.ww);
  const useMip = state.mip || plane === "panoramic";
  const zStride = nX;
  const yStride = nZ * nX;

  const toGray = (hu: number) => {
    let g = (hu - lo) * invWw;
    if (g < 0) g = 0;
    else if (g > 255) g = 255;
    return invert ? 255 - g : g;
  };

  if (plane === "axial") {
    const y0 = useMip ? Math.max(0, iy - slabHalf) : iy;
    const y1 = useMip ? Math.min(nY - 1, iy + slabHalf) : iy;
    for (let py = 0; py < height; py++) {
      const zIdx = nZ - 1 - py;
      const rowOff = py * width * 4;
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
        const g = toGray(val);
        const o = rowOff + xIdx * 4;
        px[o] = g;
        px[o + 1] = g;
        px[o + 2] = g;
        px[o + 3] = 255;
      }
    }
  } else if (plane === "coronal") {
    const z0 = useMip ? Math.max(0, iz - slabHalf) : iz;
    const z1 = useMip ? Math.min(nZ - 1, iz + slabHalf) : iz;
    for (let py = 0; py < height; py++) {
      const yIdx = nY - 1 - py;
      const yOff = yIdx * yStride;
      const rowOff = py * width * 4;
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
        const g = toGray(val);
        const o = rowOff + xIdx * 4;
        px[o] = g;
        px[o + 1] = g;
        px[o + 2] = g;
        px[o + 3] = 255;
      }
    }
  } else if (plane === "sagittal") {
    const x0 = useMip ? Math.max(0, ix - slabHalf) : ix;
    const x1 = useMip ? Math.min(nX - 1, ix + slabHalf) : ix;
    for (let py = 0; py < height; py++) {
      const yIdx = nY - 1 - py;
      const yOff = yIdx * yStride;
      const rowOff = py * width * 4;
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
        const g = toGray(val);
        const o = rowOff + pxX * 4;
        px[o] = g;
        px[o + 1] = g;
        px[o + 2] = g;
        px[o + 3] = 255;
      }
    }
  } else {
    // Full AP Panoramic / Cephalometric MIP
    for (let py = 0; py < height; py++) {
      const yIdx = nY - 1 - py;
      const yOff = yIdx * yStride;
      const rowOff = py * width * 4;
      for (let xIdx = 0; xIdx < width; xIdx++) {
        let maxHu = -1024;
        for (let z = 0; z < nZ; z++) {
          const v = vol[yOff + z * zStride + xIdx];
          if (v > maxHu) maxHu = v;
        }
        const g = toGray(maxHu);
        const o = rowOff + xIdx * 4;
        px[o] = g;
        px[o + 1] = g;
        px[o + 2] = g;
        px[o + 3] = 255;
      }
    }
  }

  ctx.putImageData(img, 0, 0);

  // Subtle orthogonal crosshairs
  ctx.lineWidth = 1;
  ctx.strokeStyle = crossColorV;
  ctx.globalAlpha = 0.72;
  ctx.beginPath();
  ctx.moveTo(crossX + 0.5, 0);
  ctx.lineTo(crossX + 0.5, height);
  ctx.stroke();

  ctx.strokeStyle = crossColorH;
  ctx.beginPath();
  ctx.moveTo(0, crossY + 0.5);
  ctx.lineTo(width, crossY + 0.5);
  ctx.stroke();
  ctx.globalAlpha = 1;
}

export function DicomMprPanel({
  jobId,
  publicToken,
  activeModelId,
  enabled = true,
  canSync,
  followRemote,
  remoteState,
  onBroadcastState,
  onSliceChange,
  onPinToPlan,
}: {
  jobId: string;
  publicToken?: string;
  activeModelId?: string;
  enabled?: boolean;
  canSync: boolean;
  followRemote: boolean;
  remoteState: DicomSyncState | null;
  onBroadcastState?: (state: DicomSyncState) => void;
  onSliceChange?: (payload: DicomSliceMessage | null) => void;
  onPinToPlan?: (summaryText: string) => void;
}) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [invert, setInvert] = useState(false);
  const [state, setState] = useState<DicomSyncState>(DEFAULT_STATE);
  const [hoverInfo, setHoverInfo] = useState<{ plane: PlaneKind; hu: number; x: number; y: number; z: number } | null>(null);
  const draggingRef = useRef<PlaneKind | null>(null);
  const broadcastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const axialRef = useRef<HTMLCanvasElement | null>(null);
  const coronalRef = useRef<HTMLCanvasElement | null>(null);
  const sagittalRef = useRef<HTMLCanvasElement | null>(null);
  const panoRef = useRef<HTMLCanvasElement | null>(null);

  const metaQuery = useQuery<DicomMeta>({
    queryKey: ["dicom-meta", publicToken ? `pub:${publicToken}` : "auth", activeModelId || jobId],
    enabled,
    staleTime: Infinity,
    gcTime: 10 * 60_000,
    retry: 1,
    queryFn: async ({ signal }) => {
      if (publicToken) {
        const res = await fetchPublicDicomResource(publicToken, "dicom-meta", activeModelId, signal);
        if (!res.ok) return { has_volume: false };
        return (await res.json()) as DicomMeta;
      }
      const res = await request(`/api/v1/canvases/${encodeURIComponent(activeModelId || jobId)}/dicom-meta`, { signal });
      return (await res.json()) as DicomMeta;
    },
  });

  const meta = metaQuery.data;
  const hasVolume = Boolean(meta?.has_volume && meta?.shape_yzx && meta?.bounds_mm);

  const volumeQuery = useQuery<Int16Array>({
    queryKey: ["dicom-volume", publicToken ? `pub:${publicToken}` : "auth", activeModelId || jobId],
    enabled: hasVolume && (open || Boolean(remoteState?.show_planes) || (remoteState?.clip_axis ?? "none") !== "none"),
    staleTime: Infinity,
    gcTime: 10 * 60_000,
    retry: 1,
    queryFn: async ({ signal }) => {
      if (publicToken) {
        const res = await fetchPublicDicomResource(publicToken, "dicom-volume", activeModelId, signal);
        if (!res.ok) throw new Error(t("Failed to load DICOM volume.", "Không thể tải thể tích DICOM."));
        return decodeVolumeBuffer(await res.arrayBuffer());
      }
      const res = await request(`/api/v1/canvases/${encodeURIComponent(activeModelId || jobId)}/dicom-volume`, { signal });
      return decodeVolumeBuffer(await res.arrayBuffer());
    },
  });

  // Reset local state when switching to a different model.
  useEffect(() => {
    setState(DEFAULT_STATE);
    setHoverInfo(null);
    return () => {
      onSliceChange?.(null);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModelId, jobId]);

  // Apply incoming remote sync state when following host/editor.
  useEffect(() => {
    if (!remoteState || !followRemote) return;
    setState((prev) => {
      if (
        prev.axial === remoteState.axial &&
        prev.coronal === remoteState.coronal &&
        prev.sagittal === remoteState.sagittal &&
        prev.wl === remoteState.wl &&
        prev.ww === remoteState.ww &&
        prev.preset === remoteState.preset &&
        prev.clip_axis === remoteState.clip_axis &&
        prev.clip_flip === remoteState.clip_flip &&
        prev.show_planes === remoteState.show_planes &&
        prev.mip === remoteState.mip
      ) {
        return prev;
      }
      return { ...remoteState };
    });
  }, [remoteState, followRemote]);

  // Push 3D slice planes / GPU clipping plane to studio.html iframe.
  useEffect(() => {
    if (!hasVolume || !meta?.bounds_mm) {
      onSliceChange?.(null);
      return;
    }
    onSliceChange?.({
      bounds: meta.bounds_mm,
      axial: state.axial,
      coronal: state.coronal,
      sagittal: state.sagittal,
      clip_axis: state.clip_axis,
      clip_flip: state.clip_flip,
      show_planes: state.show_planes,
    });
  }, [hasVolume, meta?.bounds_mm, state.axial, state.coronal, state.sagittal, state.clip_axis, state.clip_flip, state.show_planes, onSliceChange]);

  // Draw canvases whenever volume, state, invert, or layout updates.
  const volume = volumeQuery.data;
  const shape = meta?.shape_yzx;
  useEffect(() => {
    if (!open || !volume || !shape) return;
    drawSliceCanvas(axialRef.current, volume, shape, "axial", state, invert, 5);
    drawSliceCanvas(coronalRef.current, volume, shape, "coronal", state, invert, 5);
    drawSliceCanvas(sagittalRef.current, volume, shape, "sagittal", state, invert, 5);
    if (expanded) {
      drawSliceCanvas(panoRef.current, volume, shape, "panoramic", state, invert, 5);
    }
  }, [open, expanded, volume, shape, state, invert]);

  useEffect(() => () => {
    if (broadcastTimerRef.current) clearTimeout(broadcastTimerRef.current);
  }, []);

  const commitState = useCallback((updater: (prev: DicomSyncState) => DicomSyncState, broadcast = true) => {
    setState((prev) => {
      const next = updater(prev);
      if (broadcast && canSync && onBroadcastState) {
        if (broadcastTimerRef.current) clearTimeout(broadcastTimerRef.current);
        broadcastTimerRef.current = setTimeout(() => {
          onBroadcastState(next);
        }, 45);
      }
      return next;
    });
  }, [canSync, onBroadcastState]);

  const updateFromPointer = useCallback((plane: PlaneKind, clientX: number, clientY: number, el: HTMLCanvasElement, emitHover: boolean) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const fx = clamp01((clientX - rect.left) / rect.width);
    const fy = clamp01((clientY - rect.top) / rect.height);

    if (emitHover && volume && shape && meta?.bounds_mm) {
      const [nY, nZ, nX] = shape;
      let ix = Math.round(clamp01(state.sagittal) * (nX - 1));
      let iy = Math.round(clamp01(state.axial) * (nY - 1));
      let iz = Math.round(clamp01(state.coronal) * (nZ - 1));
      if (plane === "axial") {
        ix = Math.round(fx * (nX - 1));
        iz = Math.round((1 - fy) * (nZ - 1));
      } else if (plane === "coronal" || plane === "panoramic") {
        ix = Math.round(fx * (nX - 1));
        iy = Math.round((1 - fy) * (nY - 1));
      } else {
        iz = Math.round((1 - fx) * (nZ - 1));
        iy = Math.round((1 - fy) * (nY - 1));
      }
      const hu = volume[(iy * nZ + iz) * nX + ix] ?? -1024;
      setHoverInfo({
        plane,
        hu,
        x: sliceCoordMm(meta.bounds_mm, 0, ix / Math.max(1, nX - 1)),
        y: sliceCoordMm(meta.bounds_mm, 1, iy / Math.max(1, nY - 1)),
        z: sliceCoordMm(meta.bounds_mm, 2, iz / Math.max(1, nZ - 1)),
      });
    }

    if (draggingRef.current !== plane) return;
    commitState((prev) => {
      if (plane === "axial") return { ...prev, sagittal: fx, coronal: 1 - fy };
      if (plane === "coronal" || plane === "panoramic") return { ...prev, sagittal: fx, axial: 1 - fy };
      return { ...prev, coronal: 1 - fx, axial: 1 - fy };
    });
  }, [commitState, meta?.bounds_mm, shape, state.axial, state.coronal, state.sagittal, volume]);

  const handleWheel = useCallback((plane: PlaneKind, deltaY: number) => {
    if (!shape) return;
    const [nY, nZ, nX] = shape;
    const step = deltaY > 0 ? 1 : -1;
    commitState((prev) => {
      if (plane === "axial") {
        const next = Math.max(0, Math.min(nY - 1, Math.round(prev.axial * (nY - 1)) + step));
        return { ...prev, axial: next / Math.max(1, nY - 1) };
      }
      if (plane === "coronal" || plane === "panoramic") {
        const next = Math.max(0, Math.min(nZ - 1, Math.round(prev.coronal * (nZ - 1)) + step));
        return { ...prev, coronal: next / Math.max(1, nZ - 1) };
      }
      const next = Math.max(0, Math.min(nX - 1, Math.round(prev.sagittal * (nX - 1)) + step));
      return { ...prev, sagittal: next / Math.max(1, nX - 1) };
    });
  }, [commitState, shape]);

  const axialMm = useMemo(() => sliceCoordMm(meta?.bounds_mm, 1, state.axial), [meta?.bounds_mm, state.axial]);
  const coronalMm = useMemo(() => sliceCoordMm(meta?.bounds_mm, 2, state.coronal), [meta?.bounds_mm, state.coronal]);
  const sagittalMm = useMemo(() => sliceCoordMm(meta?.bounds_mm, 0, state.sagittal), [meta?.bounds_mm, state.sagittal]);

  if (!hasVolume || !meta) return null;

  const pinSlice = () => {
    if (!onPinToPlan) return;
    const summary = `[DICOM MPR · Axial ${axialMm >= 0 ? "+" : ""}${axialMm.toFixed(1)}mm · Cor ${coronalMm >= 0 ? "+" : ""}${coronalMm.toFixed(1)}mm · Sag ${sagittalMm >= 0 ? "+" : ""}${sagittalMm.toFixed(1)}mm · WL ${Math.round(state.wl)}/WW ${Math.round(state.ww)}${state.clip_axis !== "none" ? ` · Cut:${state.clip_axis}` : ""}]`;
    onPinToPlan(summary);
  };

  const renderViewport = (
    plane: PlaneKind,
    title: string,
    accentCls: string,
    refObj: React.MutableRefObject<HTMLCanvasElement | null>,
    coordText: string,
    labels: { top: string; bottom: string; left: string; right: string },
    sliderVal: number,
    onSliderChange: (v: number) => void,
  ) => (
    <div
      className="relative flex flex-col overflow-hidden rounded-lg border border-slate-700/80 bg-black"
      onWheel={(e) => {
        e.preventDefault();
        handleWheel(plane, e.deltaY);
      }}
    >
      <div className="flex items-center justify-between gap-1 bg-slate-900/95 px-2 py-1 text-[10px] font-semibold">
        <span className={accentCls}>{title}</span>
        <span className="font-mono text-slate-300">{coordText}</span>
      </div>
      <div className="relative flex aspect-square min-h-[120px] items-center justify-center bg-black">
        <canvas
          ref={refObj}
          onPointerDown={(e) => {
            draggingRef.current = plane;
            e.currentTarget.setPointerCapture(e.pointerId);
            updateFromPointer(plane, e.clientX, e.clientY, e.currentTarget, true);
          }}
          onPointerMove={(e) => updateFromPointer(plane, e.clientX, e.clientY, e.currentTarget, true)}
          onPointerUp={() => { draggingRef.current = null; }}
          onPointerCancel={() => { draggingRef.current = null; }}
          onPointerLeave={() => {
            draggingRef.current = null;
            setHoverInfo((prev) => (prev?.plane === plane ? null : prev));
          }}
          className="h-full w-full cursor-crosshair object-contain select-none"
          style={{ imageRendering: "auto", touchAction: "none" }}
        />
        <span className="pointer-events-none absolute top-1 left-1/2 -translate-x-1/2 text-[9px] font-bold text-slate-400/80">{labels.top}</span>
        <span className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 text-[9px] font-bold text-slate-400/80">{labels.bottom}</span>
        <span className="pointer-events-none absolute top-1/2 left-1 -translate-y-1/2 text-[9px] font-bold text-slate-400/80">{labels.left}</span>
        <span className="pointer-events-none absolute top-1/2 right-1 -translate-y-1/2 text-[9px] font-bold text-slate-400/80">{labels.right}</span>
      </div>
      {plane !== "panoramic" && (
        <div className="bg-slate-900/95 px-2 py-1">
          <input
            type="range"
            min={0}
            max={1}
            step={0.005}
            value={sliderVal}
            aria-label={title}
            onChange={(e) => onSliderChange(Number(e.target.value))}
            className="h-1 w-full cursor-pointer accent-cyan-400"
          />
        </div>
      )}
    </div>
  );

  return (
    <>
      {/* Floating launcher pill positioned clear of left toolbar, right nav pad, and bottom meet dock */}
      {!open && (
        <div
          className="pointer-events-none absolute inset-x-0 z-30 flex justify-center px-3"
          style={{ top: publicToken ? "calc(3.6rem + env(safe-area-inset-top, 0px))" : "0.75rem" }}
        >
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="pointer-events-auto inline-flex items-center gap-2 rounded-full border border-cyan-400/50 bg-slate-950/90 px-3 py-1.5 text-xs font-semibold text-cyan-100 shadow-lg backdrop-blur transition hover:border-cyan-300 hover:bg-slate-900"
          >
            <ScanLine size={14} className="text-cyan-300" aria-hidden="true" />
            <span>{t(`CT MPR · ${meta.slice_count ?? ""} slices`, `CT MPR · ${meta.slice_count ?? ""} lát cắt`)}</span>
            {meta.airway && (
              <span className="rounded-full bg-sky-500/25 px-2 py-0.5 text-[10px] font-bold text-sky-200">
                {t(`Airway ${meta.airway.volume_cm3} cm³`, `Đường thở ${meta.airway.volume_cm3} cm³`)}
              </span>
            )}
          </button>
        </div>
      )}

      {/* Dockable / Expandable MPR Console */}
      {open && (
        <section
          aria-label={t("DICOM MPR Diagnostic Console", "Bảng đọc phim DICOM MPR")}
          className={
            expanded
              ? "absolute inset-2 z-40 flex flex-col overflow-hidden rounded-2xl border border-cyan-400/40 bg-slate-950/96 text-slate-100 shadow-2xl backdrop-blur-md sm:inset-4"
              : "absolute top-12 right-2 bottom-20 z-40 flex w-[min(360px,calc(100%-1rem))] flex-col overflow-hidden rounded-2xl border border-cyan-400/40 bg-slate-950/95 text-slate-100 shadow-2xl backdrop-blur-md sm:right-3"
          }
        >
          {/* Header */}
          <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/90 px-3 py-2">
            <div className="flex min-w-0 items-center gap-2">
              <ScanLine size={15} className="shrink-0 text-cyan-300" aria-hidden="true" />
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <strong className="truncate text-xs font-bold text-white">
                    {t("DICOM MPR", "DICOM MPR")} · {meta.modality || "CT"}
                  </strong>
                  <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-200">
                    {meta.slice_count ?? 0} {t("slices", "lát")}
                  </span>
                </div>
                {meta.airway && (
                  <p className="truncate text-[10px] text-sky-300">
                    {t(
                      `Airway ${meta.airway.volume_cm3} cm³ · Min CSA ${meta.airway.min_area_mm2} mm²`,
                      `Đường thở ${meta.airway.volume_cm3} cm³ · Tiết diện nhỏ nhất ${meta.airway.min_area_mm2} mm²`,
                    )}
                  </p>
                )}
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onClick={() => setExpanded((v) => !v)}
                className="rounded-lg p-1.5 text-slate-300 hover:bg-slate-800 hover:text-white"
                title={expanded ? t("Dock side panel", "Thu gọn sang cạnh") : t("Expand 4-Up grid", "Mở rộng 4 ô")}
                aria-label={expanded ? t("Dock side panel", "Thu gọn sang cạnh") : t("Expand 4-Up grid", "Mở rộng 4 ô")}
              >
                {expanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              </button>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded-lg p-1.5 text-slate-300 hover:bg-slate-800 hover:text-white"
                aria-label={t("Close MPR panel", "Đóng bảng MPR")}
              >
                <X size={14} />
              </button>
            </div>
          </div>

          {/* Window / Level Presets & Sliders */}
          <div className="shrink-0 space-y-2 border-b border-slate-800 bg-slate-900/60 px-3 py-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-1">
              {WINDOW_PRESETS.map((p) => {
                const active = Math.abs(state.wl - p.wl) < 5 && Math.abs(state.ww - p.ww) < 5;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => commitState((prev) => ({ ...prev, wl: p.wl, ww: p.ww, preset: p.id }))}
                    className={`rounded-md px-2 py-0.5 text-[10px] font-semibold transition ${
                      active
                        ? "bg-cyan-500 text-slate-950"
                        : "border border-slate-700 bg-slate-800/80 text-slate-200 hover:border-cyan-400/60"
                    }`}
                  >
                    {t(p.labelEn, p.labelVi)}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => commitState((prev) => ({ ...prev, mip: !prev.mip }))}
                className={`rounded-md px-2 py-0.5 text-[10px] font-semibold transition ${
                  state.mip ? "bg-amber-500 text-slate-950" : "border border-slate-700 bg-slate-800/80 text-slate-200"
                }`}
              >
                MIP
              </button>
              <button
                type="button"
                onClick={() => setInvert((v) => !v)}
                className={`rounded-md px-2 py-0.5 text-[10px] font-semibold transition ${
                  invert ? "bg-slate-100 text-slate-950" : "border border-slate-700 bg-slate-800/80 text-slate-200"
                }`}
              >
                {t("Invert", "Đảo màu")}
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-0.5">
                <span className="flex justify-between text-[10px] text-slate-400">
                  <span>WL</span>
                  <strong className="font-mono text-slate-200">{Math.round(state.wl)}</strong>
                </span>
                <input
                  type="range"
                  min={-1000}
                  max={2500}
                  step={10}
                  value={state.wl}
                  onChange={(e) => commitState((prev) => ({ ...prev, wl: Number(e.target.value), preset: "custom" }))}
                  className="h-1 cursor-pointer accent-cyan-400"
                />
              </label>
              <label className="flex flex-col gap-0.5">
                <span className="flex justify-between text-[10px] text-slate-400">
                  <span>WW</span>
                  <strong className="font-mono text-slate-200">{Math.round(state.ww)}</strong>
                </span>
                <input
                  type="range"
                  min={50}
                  max={4000}
                  step={10}
                  value={state.ww}
                  onChange={(e) => commitState((prev) => ({ ...prev, ww: Number(e.target.value), preset: "custom" }))}
                  className="h-1 cursor-pointer accent-cyan-400"
                />
              </label>
            </div>
          </div>

          {/* MPR Viewports */}
          <div className="min-h-0 flex-1 overflow-y-auto p-2.5">
            {volumeQuery.isPending ? (
              <div className="flex h-full min-h-[180px] flex-col items-center justify-center gap-2 text-xs text-cyan-200">
                <SlidersHorizontal size={20} className="animate-pulse text-cyan-400" />
                <span>
                  {t(
                    `Loading CT volume (${meta.volume_bytes_gz ? (meta.volume_bytes_gz / 1024 / 1024).toFixed(1) + " MB" : "…"})`,
                    `Đang tải dữ liệu lát cắt CT (${meta.volume_bytes_gz ? (meta.volume_bytes_gz / 1024 / 1024).toFixed(1) + " MB" : "…"})`,
                  )}
                </span>
              </div>
            ) : volumeQuery.isError ? (
              <div className="rounded-lg border border-red-500/40 bg-red-950/50 p-3 text-xs text-red-200">
                {t("Unable to load DICOM volume.", "Không thể tải dữ liệu lát cắt DICOM.")}
                <button
                  type="button"
                  onClick={() => void volumeQuery.refetch()}
                  className="ml-2 underline"
                >
                  {t("Retry", "Thử lại")}
                </button>
              </div>
            ) : (
              <div className={expanded ? "grid grid-cols-1 gap-2 sm:grid-cols-2" : "grid grid-cols-1 gap-2"}>
                {renderViewport(
                  "axial",
                  t("AXIAL", "AXIAL (NGANG)"),
                  "text-emerald-300",
                  axialRef,
                  `${axialMm >= 0 ? "+" : ""}${axialMm.toFixed(1)} mm`,
                  { top: "A", bottom: "P", left: "R", right: "L" },
                  state.axial,
                  (v) => commitState((prev) => ({ ...prev, axial: v })),
                )}
                {renderViewport(
                  "coronal",
                  t("CORONAL", "CORONAL (TRÁN)"),
                  "text-cyan-300",
                  coronalRef,
                  `${coronalMm >= 0 ? "+" : ""}${coronalMm.toFixed(1)} mm`,
                  { top: "S", bottom: "I", left: "R", right: "L" },
                  state.coronal,
                  (v) => commitState((prev) => ({ ...prev, coronal: v })),
                )}
                {renderViewport(
                  "sagittal",
                  t("SAGITTAL", "SAGITTAL (ĐỨNG DỌC)"),
                  "text-amber-300",
                  sagittalRef,
                  `${sagittalMm >= 0 ? "+" : ""}${sagittalMm.toFixed(1)} mm`,
                  { top: "S", bottom: "I", left: "A", right: "P" },
                  state.sagittal,
                  (v) => commitState((prev) => ({ ...prev, sagittal: v })),
                )}
                {expanded && renderViewport(
                  "panoramic",
                  t("PANORAMIC / AP MIP", "TOÀN CẢNH / MIP"),
                  "text-violet-300",
                  panoRef,
                  t("Full AP", "Toàn bộ AP"),
                  { top: "S", bottom: "I", left: "R", right: "L" },
                  state.coronal,
                  () => {},
                )}
              </div>
            )}
          </div>

          {/* Footer: HU Readout + 3D Planes / Cut + Sync + Pin to Plan */}
          <div className="shrink-0 space-y-2 border-t border-slate-800 bg-slate-900/95 px-3 py-2 text-[10px]">
            <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-slate-300">
              {hoverInfo ? (
                <span>
                  <strong className="text-cyan-300">{hoverInfo.hu} HU</strong> · X {hoverInfo.x.toFixed(1)} · Y {hoverInfo.y.toFixed(1)} · Z {hoverInfo.z.toFixed(1)} mm
                </span>
              ) : (
                <span className="text-slate-400">
                  {t("Scroll or drag crosshairs · Hover for HU", "Cuộn chuột hoặc kéo chữ thập · Rê chuột xem HU")}
                </span>
              )}
              {meta.hu_calibration === "estimated_cbct" && (
                <span className="text-amber-300" title={t("Device exported uncalibrated gray levels; scaled to bone/air HU.", "Thiết bị xuất mức xám chưa có RescaleIntercept chuẩn; đã tự quy đổi HU xương/khí.")}>
                  {t("Est. HU", "HU ước tính")}
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => commitState((prev) => ({ ...prev, show_planes: !prev.show_planes }))}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-semibold transition ${
                  state.show_planes ? "bg-emerald-500 text-slate-950" : "border border-slate-700 bg-slate-800 text-slate-200"
                }`}
              >
                <ScanLine size={11} /> {t("3D Planes", "Mặt phẳng 3D")}
              </button>

              <div className="inline-flex items-center gap-0.5 rounded-md border border-slate-700 bg-slate-800 p-0.5">
                <Scissors size={11} className="mx-1 text-slate-400" aria-hidden="true" />
                {(["none", "axial", "coronal", "sagittal"] as DicomClipAxis[]).map((ax) => (
                  <button
                    key={ax}
                    type="button"
                    onClick={() => commitState((prev) => ({ ...prev, clip_axis: ax }))}
                    className={`rounded px-1.5 py-0.5 font-semibold transition ${
                      state.clip_axis === ax ? "bg-rose-500 text-white" : "text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    {ax === "none" ? t("Off", "Tắt") : ax[0].toUpperCase()}
                  </button>
                ))}
                {state.clip_axis !== "none" && (
                  <button
                    type="button"
                    onClick={() => commitState((prev) => ({ ...prev, clip_flip: !prev.clip_flip }))}
                    className="rounded bg-slate-700 px-1.5 py-0.5 font-semibold text-white hover:bg-slate-600"
                    title={t("Flip cut side", "Đảo chiều cắt")}
                  >
                    ⇄
                  </button>
                )}
              </div>

              {canSync && onBroadcastState && (
                <button
                  type="button"
                  onClick={() => onBroadcastState(state)}
                  className="inline-flex items-center gap-1 rounded-md border border-cyan-400/50 bg-cyan-500/15 px-2 py-1 font-semibold text-cyan-200 hover:bg-cyan-500/25"
                >
                  <Radio size={11} /> {t("Sync", "Đồng bộ")}
                </button>
              )}

              {onPinToPlan && (
                <button
                  type="button"
                  onClick={pinSlice}
                  className="ml-auto inline-flex items-center gap-1 rounded-md bg-violet-600 px-2 py-1 font-semibold text-white hover:bg-violet-500"
                >
                  <Pin size={11} /> {t("Pin to Plan", "Ghim vào kế hoạch")}
                </button>
              )}
            </div>
          </div>
        </section>
      )}
    </>
  );
}
