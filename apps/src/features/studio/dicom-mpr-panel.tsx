import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Crosshair,
  Maximize2,
  Minimize2,
  Pin,
  Radio,
  RotateCcw,
  Ruler,
  ScanLine,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  type DicomCephMode,
  type DicomCephOrient,
  type DicomClipAxis,
  type DicomFilterMode,
  type DicomRender3dMode,
  type DicomSyncState,
  type DicomViewMode,
  resolveRuntimeWsOrigin,
} from "@/features/collab";
import { DicomVolume3D } from "@/features/studio/dicom-volume-3d";
import {
  DEFAULT_ARCH_CURVE,
  buildArchSpline,
  buildCephalometricImage,
  buildOrthogonalImage,
  buildPanoramicImage,
  buildTmjImage,
  buildTransverseImages,
  computeThreeSlotStyle,
  detectDentalArchCurve,
  sanitizeVolumeCorners,
  type DiagnosticImage,
  type FovMmXyz,
  type VolumeShapeYzx,
} from "@/features/studio/dicom-rendering";
import { requestDirect } from "@/shared/api/client";
import { appPath } from "@/shared/lib/basepath";
import { useLocale } from "@/shared/i18n/locale";

export { computeThreeSlotStyle };

export type DicomBoundsMm = {
  min: [number, number, number];
  max: [number, number, number];
};

export type DicomMeta = {
  has_volume: boolean;
  format?: string;
  shape_yzx?: VolumeShapeYzx;
  spacing_mm?: [number, number, number];
  original_shape_zyx?: [number, number, number];
  original_spacing_mm?: [number, number, number];
  fov_mm?: FovMmXyz;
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
  axial_line: boolean;
};

type WindowPreset = { id: string; labelEn: string; labelVi: string; wl: number; ww: number };

const WINDOW_PRESETS: WindowPreset[] = [
  { id: "bone", labelEn: "Bone", labelVi: "Xương", wl: 500, ww: 2000 },
  { id: "dental", labelEn: "Dental", labelVi: "Răng", wl: 900, ww: 2800 },
  { id: "soft", labelEn: "Soft", labelVi: "Mô mềm", wl: 50, ww: 400 },
  { id: "airway", labelEn: "Airway", labelVi: "Đường thở", wl: -500, ww: 1400 },
  { id: "brain", labelEn: "Brain", labelVi: "Nhu mô", wl: 40, ww: 120 },
];

const MODE_BUTTONS: { id: DicomViewMode; labelEn: string; labelVi: string }[] = [
  { id: "2x2", labelEn: "2×2", labelVi: "2×2" },
  { id: "3d_slices", labelEn: "3D + slices", labelVi: "3D + lát cắt" },
  { id: "row", labelEn: "In a row", labelVi: "1 hàng" },
  { id: "3d", labelEn: "3D render", labelVi: "Mô hình 3D" },
  { id: "axial", labelEn: "Axial", labelVi: "Axial" },
  { id: "coronal", labelEn: "Coronal", labelVi: "Coronal" },
  { id: "sagittal", labelEn: "Sagittal", labelVi: "Sagittal" },
  { id: "panoramic", labelEn: "Panoramic", labelVi: "Toàn cảnh" },
  { id: "ceph", labelEn: "Ceph", labelVi: "Sọ nghiêng" },
  { id: "tmj", labelEn: "TMJ", labelVi: "Khớp TMJ" },
  { id: "transverse", labelEn: "Transverse", labelVi: "Cắt ngang" },
];

const DEFAULT_STATE: Required<Omit<DicomSyncState, "pano_curve">> & { pano_curve: [number, number][] | null } = {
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
  view_mode: "2x2",
  crosshairs: true,
  invert: false,
  filter: "normal",
  pano_curve: null,
  pano_thickness_mm: 20,
  pano_mip: false,
  pano_pos: 0.5,
  ceph_orient: "lateral",
  ceph_mode: "radiograph",
  ceph_tilt: 0,
  tmj_angle: 22,
  tmj_offset: 0,
  render3d_mode: "bone",
  render3d_thresh: 460,
  render3d_opacity: 0.35,
  use_mesh_studio: false,
};

type OrthoPlane = "axial" | "coronal" | "sagittal";
type MeasureTool = "cursor" | "distance" | "angle";
type Point2D = { fx: number; fy: number };
type Measure2D = {
  id: number;
  viewportKey: string;
  kind: "distance" | "angle";
  points: Point2D[];
  valueText: string;
};

const TRANSVERSE_OFFSETS_MM = [-5, -3, -1, 1, 3, 5] as const;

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

async function decodeVolumeBuffer(buf: ArrayBuffer, shape?: VolumeShapeYzx): Promise<Int16Array> {
  const u8 = new Uint8Array(buf);
  let raw: Int16Array;
  if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b && typeof DecompressionStream !== "undefined") {
    const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"));
    const decompressed = await new Response(stream).arrayBuffer();
    raw = new Int16Array(decompressed);
  } else {
    raw = new Int16Array(buf);
  }
  return shape ? sanitizeVolumeCorners(raw, shape) : raw;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.5));
}

function sliceCoordMm(bounds: DicomBoundsMm | undefined, axis: 0 | 1 | 2, frac: number): number {
  if (!bounds) return 0;
  return bounds.min[axis] + frac * (bounds.max[axis] - bounds.min[axis]);
}

function paintImageToCanvas(canvas: HTMLCanvasElement | null, img: DiagnosticImage): void {
  if (!canvas) return;
  if (canvas.width !== img.width) canvas.width = img.width;
  if (canvas.height !== img.height) canvas.height = img.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const imageData = ctx.createImageData(img.width, img.height);
  imageData.data.set(img.rgba);
  ctx.putImageData(imageData, 0, 0);
}

function computeDistanceMm(p0: Point2D, p1: Point2D, widthMm: number, heightMm: number): number {
  return Math.hypot((p1.fx - p0.fx) * widthMm, (p1.fy - p0.fy) * heightMm);
}

function computeAngleDeg(p0: Point2D, p1: Point2D, p2: Point2D, widthMm: number, heightMm: number): number {
  const v1x = (p0.fx - p1.fx) * widthMm;
  const v1y = (p0.fy - p1.fy) * heightMm;
  const v2x = (p2.fx - p1.fx) * widthMm;
  const v2y = (p2.fy - p1.fy) * heightMm;
  const denom = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y);
  if (denom < 1e-6) return 0;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / denom));
  return (Math.acos(cos) * 180) / Math.PI;
}

function RadiographCanvas({
  image,
  alt,
  viewportKey,
  widthMm,
  heightMm,
  crossVFrac,
  crossHFrac,
  crossVColor = "#f59e0b",
  crossHColor = "#10b981",
  showCrosshairs,
  labels,
  rulerMm,
  measureTool,
  measures,
  draftPoints,
  onAddMeasurePoint,
  onPointerDrag,
  onHover,
  onWheel,
  overlay,
}: {
  image: DiagnosticImage | null;
  alt: string;
  viewportKey: string;
  widthMm: number;
  heightMm: number;
  crossVFrac?: number;
  crossHFrac?: number;
  crossVColor?: string;
  crossHColor?: string;
  showCrosshairs?: boolean;
  labels?: { top?: string; bottom?: string; left?: string; right?: string };
  rulerMm?: boolean;
  measureTool: MeasureTool;
  measures: Measure2D[];
  draftPoints: Point2D[];
  onAddMeasurePoint: (key: string, pt: Point2D, widthMm: number, heightMm: number) => void;
  onPointerDrag?: (fx: number, fy: number, event: React.PointerEvent<HTMLCanvasElement>, phase: "down" | "move" | "up") => void;
  onHover?: (fx: number, fy: number) => void;
  onWheel?: (deltaY: number) => void;
  overlay?: React.ReactNode;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  useEffect(() => {
    if (image) paintImageToCanvas(canvasRef.current, image);
  }, [image]);

  const toFrac = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      fx: clamp01((e.clientX - rect.left) / Math.max(1, rect.width)),
      fy: clamp01((e.clientY - rect.top) / Math.max(1, rect.height)),
    };
  };

  const viewMeasures = measures.filter((m) => m.viewportKey === viewportKey);
  const aspect = image ? `${image.width} / ${image.height}` : "1 / 1";

  return (
    <div
      className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-[#050811] p-1"
      onWheel={(e) => {
        if (onWheel) {
          e.preventDefault();
          onWheel(e.deltaY);
        }
      }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <div className="relative max-h-full max-w-full" style={{ aspectRatio: aspect, height: "100%" }}>
        <canvas
          ref={canvasRef}
          aria-label={alt}
          onPointerDown={(e) => {
            const { fx, fy } = toFrac(e);
            if (measureTool !== "cursor" && e.button === 0 && !e.altKey) {
              onAddMeasurePoint(viewportKey, { fx, fy }, widthMm, heightMm);
              return;
            }
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            onPointerDrag?.(fx, fy, e, "down");
          }}
          onPointerMove={(e) => {
            const { fx, fy } = toFrac(e);
            onHover?.(fx, fy);
            if (draggingRef.current) onPointerDrag?.(fx, fy, e, "move");
          }}
          onPointerUp={(e) => {
            if (!draggingRef.current) return;
            draggingRef.current = false;
            const { fx, fy } = toFrac(e);
            onPointerDrag?.(fx, fy, e, "up");
          }}
          onPointerCancel={() => { draggingRef.current = false; }}
          className={`block h-full w-full select-none ${measureTool !== "cursor" ? "cursor-crosshair" : "cursor-crosshair"}`}
          style={{ touchAction: "none" }}
        />

        {/* SVG overlay for crosshairs, 2D measurements, Ceph 1:1 ruler, and editable splines */}
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
        >
          {showCrosshairs && crossVFrac !== undefined && (
            <line
              x1={crossVFrac * 100}
              y1={0}
              x2={crossVFrac * 100}
              y2={100}
              stroke={crossVColor}
              strokeWidth={0.45}
              strokeOpacity={0.78}
              vectorEffect="non-scaling-stroke"
            />
          )}
          {showCrosshairs && crossHFrac !== undefined && (
            <line
              x1={0}
              y1={crossHFrac * 100}
              x2={100}
              y2={crossHFrac * 100}
              stroke={crossHColor}
              strokeWidth={0.55}
              strokeOpacity={0.85}
              vectorEffect="non-scaling-stroke"
            />
          )}
          {viewMeasures.map((m) => {
            if (m.kind === "distance" && m.points.length === 2) {
              const [a, b] = m.points;
              return (
                <g key={m.id}>
                  <line
                    x1={a.fx * 100}
                    y1={a.fy * 100}
                    x2={b.fx * 100}
                    y2={b.fy * 100}
                    stroke="#facc15"
                    strokeWidth={1.6}
                    vectorEffect="non-scaling-stroke"
                  />
                  <circle cx={a.fx * 100} cy={a.fy * 100} r={1.2} fill="#facc15" />
                  <circle cx={b.fx * 100} cy={b.fy * 100} r={1.2} fill="#facc15" />
                </g>
              );
            }
            if (m.kind === "angle" && m.points.length === 3) {
              const [a, b, c] = m.points;
              return (
                <g key={m.id}>
                  <polyline
                    points={`${a.fx * 100},${a.fy * 100} ${b.fx * 100},${b.fy * 100} ${c.fx * 100},${c.fy * 100}`}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth={1.6}
                    vectorEffect="non-scaling-stroke"
                  />
                  {m.points.map((p, idx) => (
                    <circle key={idx} cx={p.fx * 100} cy={p.fy * 100} r={1.2} fill="#38bdf8" />
                  ))}
                </g>
              );
            }
            return null;
          })}
          {draftPoints.map((p, idx) => (
            <circle key={idx} cx={p.fx * 100} cy={p.fy * 100} r={1.3} fill="#fbbf24" />
          ))}
        </svg>

        {/* HTML labels for crisp non-distorted text */}
        {viewMeasures.map((m) => {
          const anchor = m.kind === "distance" && m.points.length === 2
            ? { x: (m.points[0].fx + m.points[1].fx) * 50, y: (m.points[0].fy + m.points[1].fy) * 50 }
            : m.points[1]
              ? { x: m.points[1].fx * 100, y: m.points[1].fy * 100 }
              : null;
          if (!anchor) return null;
          return (
            <span
              key={m.id}
              className="pointer-events-none absolute -translate-x-1/2 -translate-y-full rounded bg-slate-950/90 px-1.5 py-0.5 font-mono text-[10px] font-bold text-amber-300 shadow"
              style={{ left: `${anchor.x}%`, top: `${Math.max(8, anchor.y - 2)}%` }}
            >
              {m.valueText}
            </span>
          );
        })}

        {/* Calibrated yellow 1:1 L-shaped 0..50 mm Ceph ruler (matches tresD DICOM Screenshot 6) */}
        {rulerMm && widthMm > 10 && heightMm > 10 && (
          <div className="pointer-events-none absolute bottom-3 left-3 flex flex-col items-start">
            <div className="relative" style={{ width: `${Math.min(40, (50 / widthMm) * 100)}%`, aspectRatio: `${50 / widthMm} / ${50 / heightMm}` }} />
            <svg
              width="120"
              height="110"
              viewBox="0 0 120 110"
              className="overflow-visible text-amber-300"
            >
              <line x1="20" y1="12" x2="20" y2="88" stroke="#f5c542" strokeWidth="1.5" />
              <line x1="20" y1="88" x2="96" y2="88" stroke="#f5c542" strokeWidth="1.5" />
              {[0, 10, 20, 30, 40, 50].map((mm) => {
                const py = 88 - (mm / 50) * 76;
                const px = 20 + (mm / 50) * 76;
                return (
                  <g key={mm}>
                    <line x1="20" y1={py} x2="25" y2={py} stroke="#f5c542" strokeWidth="1.2" />
                    {mm > 0 && (
                      <text x="16" y={py + 3} textAnchor="end" fill="#f5c542" fontSize="9" fontFamily="monospace">
                        {mm}
                      </text>
                    )}
                    <line x1={px} y1="88" x2={px} y2="83" stroke="#f5c542" strokeWidth="1.2" />
                    {mm > 0 && (
                      <text x={px} y="99" textAnchor="middle" fill="#f5c542" fontSize="9" fontFamily="monospace">
                        {mm}
                      </text>
                    )}
                  </g>
                );
              })}
              <text x="20" y="108" fill="#f5c542" fontSize="8.5" fontFamily="monospace">mm · 1:1</text>
            </svg>
          </div>
        )}

        {overlay}
      </div>

      {/* Edge anatomical labels */}
      {labels?.top && (
        <span className="pointer-events-none absolute top-1.5 left-1/2 -translate-x-1/2 text-[10px] font-bold text-cyan-300/80">
          {labels.top}
        </span>
      )}
      {labels?.bottom && (
        <span className="pointer-events-none absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[10px] font-bold text-cyan-300/80">
          {labels.bottom}
        </span>
      )}
      {labels?.left && (
        <span className="pointer-events-none absolute top-1/2 left-1.5 -translate-y-1/2 text-[10px] font-bold text-cyan-300/80">
          {labels.left}
        </span>
      )}
      {labels?.right && (
        <span className="pointer-events-none absolute top-1/2 right-1.5 -translate-y-1/2 text-[10px] font-bold text-cyan-300/80">
          {labels.right}
        </span>
      )}
    </div>
  );
}

export function DicomMprPanel({
  jobId,
  publicToken,
  activeModelId,
  enabled = true,
  topOffsetPx = 0,
  canSync,
  followRemote,
  remoteState,
  requestedViewMode,
  isFullscreen = false,
  onToggleFullscreen,
  onWorkspaceLayoutChange,
  onBroadcastState,
  onSliceChange,
  onPinToPlan,
}: {
  jobId: string;
  publicToken?: string;
  activeModelId?: string;
  enabled?: boolean;
  /** Extra top padding inside container (e.g. guest header height). */
  topOffsetPx?: number;
  canSync: boolean;
  followRemote: boolean;
  remoteState: DicomSyncState | null;
  /** External request (e.g. expand 3D tile back to full 3D render or back to 2x2). */
  requestedViewMode?: { seq: number; mode: DicomViewMode } | null;
  isFullscreen?: boolean;
  onToggleFullscreen?: () => void;
  onWorkspaceLayoutChange?: (info: { active: boolean; viewMode: DicomViewMode; useMeshStudio: boolean }) => void;
  onBroadcastState?: (state: DicomSyncState) => void;
  onSliceChange?: (payload: DicomSliceMessage | null) => void;
  onPinToPlan?: (summaryText: string) => void;
}) {
  const { t } = useLocale();
  const [state, setState] = useState(DEFAULT_STATE);
  const [prevMultiMode, setPrevMultiMode] = useState<DicomViewMode>("2x2");
  const [measureTool, setMeasureTool] = useState<MeasureTool>("cursor");
  const [measures, setMeasures] = useState<Measure2D[]>([]);
  const [draftMeasure, setDraftMeasure] = useState<{ key: string; points: Point2D[] }>({ key: "", points: [] });
  const [hoverInfo, setHoverInfo] = useState<{ hu: number; x: number; y: number; z: number } | null>(null);
  const [dragHandleIdx, setDragHandleIdx] = useState<number | null>(null);
  const wlDragRef = useRef<{ startX: number; startY: number; startWl: number; startWw: number } | null>(null);
  const broadcastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const measureIdRef = useRef(1);
  const autoDetectedForRef = useRef<string>("");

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
      const res = await requestDirect(`/api/v1/canvases/${encodeURIComponent(activeModelId || jobId)}/dicom-meta`, { signal });
      return (await res.json()) as DicomMeta;
    },
  });

  const meta = metaQuery.data;
  const hasVolume = Boolean(meta?.has_volume && meta?.shape_yzx && meta?.bounds_mm);
  const shape = meta?.shape_yzx;
  const fovMm: FovMmXyz = useMemo(() => {
    if (meta?.fov_mm && meta.fov_mm.length === 3) return meta.fov_mm;
    if (meta?.bounds_mm) {
      return [
        Math.max(1, meta.bounds_mm.max[0] - meta.bounds_mm.min[0]),
        Math.max(1, meta.bounds_mm.max[1] - meta.bounds_mm.min[1]),
        Math.max(1, meta.bounds_mm.max[2] - meta.bounds_mm.min[2]),
      ];
    }
    return [160, 160, 160];
  }, [meta?.fov_mm, meta?.bounds_mm]);

  const origShapeZyx = meta?.original_shape_zyx;
  const totalAxialSlices = origShapeZyx?.[0] ?? shape?.[0] ?? 1;
  const totalCoronalSlices = origShapeZyx?.[1] ?? shape?.[1] ?? 1;
  const totalSagittalSlices = origShapeZyx?.[2] ?? shape?.[2] ?? 1;

  const volumeQuery = useQuery<Int16Array>({
    queryKey: ["dicom-volume", publicToken ? `pub:${publicToken}` : "auth", activeModelId || jobId],
    enabled: hasVolume,
    staleTime: Infinity,
    gcTime: 10 * 60_000,
    retry: 1,
    queryFn: async ({ signal }) => {
      if (publicToken) {
        const res = await fetchPublicDicomResource(publicToken, "dicom-volume", activeModelId, signal);
        if (!res.ok) throw new Error(t("Failed to load DICOM volume.", "Không thể tải thể tích DICOM."));
        return decodeVolumeBuffer(await res.arrayBuffer(), shape);
      }
      const res = await requestDirect(`/api/v1/canvases/${encodeURIComponent(activeModelId || jobId)}/dicom-volume`, { signal });
      return decodeVolumeBuffer(await res.arrayBuffer(), shape);
    },
  });

  const volume = volumeQuery.data;

  // Notify parent StudioViewer / PublicCanvas to position the live 3D iframe slot with zero reload.
  useEffect(() => {
    onWorkspaceLayoutChange?.({ active: hasVolume, viewMode: state.view_mode, useMeshStudio: state.use_mesh_studio });
  }, [hasVolume, state.view_mode, state.use_mesh_studio, onWorkspaceLayoutChange]);

  useEffect(() => () => {
    onWorkspaceLayoutChange?.({ active: false, viewMode: "2x2", useMeshStudio: true });
    onSliceChange?.(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModelId, jobId]);

  // Keyboard shortcut: 'F' toggles Fullscreen mode when not typing in a text field.
  useEffect(() => {
    if (!hasVolume || !onToggleFullscreen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key !== "f") return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || target?.isContentEditable) return;
      e.preventDefault();
      onToggleFullscreen();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [hasVolume, onToggleFullscreen]);

  // Reset state cleanly on model switch.
  useEffect(() => {
    setState(DEFAULT_STATE);
    setPrevMultiMode("2x2");
    setMeasures([]);
    setDraftMeasure({ key: "", points: [] });
    setHoverInfo(null);
    autoDetectedForRef.current = "";
  }, [activeModelId, jobId]);

  // Auto-detect dental arch spline once per loaded volume.
  useEffect(() => {
    const key = activeModelId || jobId;
    if (!volume || !shape || autoDetectedForRef.current === key) return;
    autoDetectedForRef.current = key;
    const autoCurve = detectDentalArchCurve(volume, shape);
    setState((prev) => (prev.pano_curve ? prev : { ...prev, pano_curve: autoCurve }));
  }, [volume, shape, activeModelId, jobId]);

  // Apply external layout switch request (e.g. clicking maximize on the 3D render tile).
  useEffect(() => {
    if (!requestedViewMode) return;
    commitState((prev) => ({ ...prev, view_mode: requestedViewMode.mode }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requestedViewMode?.seq]);

  // Apply remote host/editor sync updates.
  useEffect(() => {
    if (!remoteState || !followRemote) return;
    setState((prev) => ({
      ...prev,
      ...remoteState,
      view_mode: remoteState.view_mode ?? prev.view_mode,
      crosshairs: remoteState.crosshairs ?? prev.crosshairs,
      invert: remoteState.invert ?? prev.invert,
      filter: remoteState.filter ?? prev.filter,
      pano_curve: remoteState.pano_curve ?? prev.pano_curve,
      pano_thickness_mm: remoteState.pano_thickness_mm ?? prev.pano_thickness_mm,
      pano_mip: remoteState.pano_mip ?? prev.pano_mip,
      pano_pos: remoteState.pano_pos ?? prev.pano_pos,
      ceph_orient: remoteState.ceph_orient ?? prev.ceph_orient,
      ceph_mode: remoteState.ceph_mode ?? prev.ceph_mode,
      ceph_tilt: remoteState.ceph_tilt ?? prev.ceph_tilt,
      tmj_angle: remoteState.tmj_angle ?? prev.tmj_angle,
      tmj_offset: remoteState.tmj_offset ?? prev.tmj_offset,
      render3d_mode: remoteState.render3d_mode ?? prev.render3d_mode,
      render3d_thresh: remoteState.render3d_thresh ?? prev.render3d_thresh,
      render3d_opacity: remoteState.render3d_opacity ?? prev.render3d_opacity,
      use_mesh_studio: remoteState.use_mesh_studio ?? prev.use_mesh_studio,
    }));
  }, [remoteState, followRemote]);

  // Sync 3D reference planes / axial line / GPU cut with studio.html iframe.
  useEffect(() => {
    if (!hasVolume || !meta?.bounds_mm) {
      onSliceChange?.(null);
      return;
    }
    const isMulti = state.view_mode === "2x2" || state.view_mode === "3d_slices" || state.view_mode === "row";
    onSliceChange?.({
      bounds: meta.bounds_mm,
      axial: state.axial,
      coronal: state.coronal,
      sagittal: state.sagittal,
      clip_axis: state.clip_axis,
      clip_flip: state.clip_flip,
      show_planes: state.show_planes,
      axial_line: isMulti && state.crosshairs,
    });
  }, [
    hasVolume, meta?.bounds_mm, state.axial, state.coronal, state.sagittal,
    state.clip_axis, state.clip_flip, state.show_planes, state.crosshairs, state.view_mode, onSliceChange,
  ]);

  useEffect(() => () => {
    if (broadcastTimerRef.current) clearTimeout(broadcastTimerRef.current);
  }, []);

  const commitState = useCallback((updater: (prev: typeof DEFAULT_STATE) => typeof DEFAULT_STATE, broadcast = true) => {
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

  const setViewMode = useCallback((mode: DicomViewMode) => {
    if (mode === "2x2" || mode === "3d_slices" || mode === "row") {
      setPrevMultiMode(mode);
    }
    commitState((prev) => ({ ...prev, view_mode: mode }));
  }, [commitState]);

  const toggleMaximize = useCallback((target: DicomViewMode) => {
    commitState((prev) => ({
      ...prev,
      view_mode: prev.view_mode === target ? prevMultiMode : target,
    }));
  }, [commitState, prevMultiMode]);

  const handleAddMeasurePoint = useCallback((key: string, pt: Point2D, widthMm: number, heightMm: number) => {
    if (measureTool === "cursor") return;
    setDraftMeasure((prev) => {
      const base = prev.key === key ? prev.points : [];
      const nextPts = [...base, pt];
      const needed = measureTool === "distance" ? 2 : 3;
      if (nextPts.length < needed) return { key, points: nextPts };
      const id = measureIdRef.current++;
      const valueText =
        measureTool === "distance"
          ? `${computeDistanceMm(nextPts[0], nextPts[1], widthMm, heightMm).toFixed(1)} mm`
          : `${computeAngleDeg(nextPts[0], nextPts[1], nextPts[2], widthMm, heightMm).toFixed(1)}°`;
      setMeasures((list) => [...list, { id, viewportKey: key, kind: measureTool, points: nextPts, valueText }]);
      return { key: "", points: [] };
    });
  }, [measureTool]);

  const handleOrthoPointer = useCallback((plane: OrthoPlane, fx: number, fy: number, event: React.PointerEvent<HTMLCanvasElement>, phase: "down" | "move" | "up") => {
    if (phase === "up") {
      wlDragRef.current = null;
      return;
    }
    if (phase === "down" && (event.button === 2 || event.altKey)) {
      wlDragRef.current = { startX: event.clientX, startY: event.clientY, startWl: state.wl, startWw: state.ww };
      return;
    }
    if (wlDragRef.current) {
      const dx = event.clientX - wlDragRef.current.startX;
      const dy = event.clientY - wlDragRef.current.startY;
      const ref = wlDragRef.current;
      commitState((prev) => ({
        ...prev,
        ww: Math.max(50, Math.min(4000, Math.round(ref.startWw + dx * 6))),
        wl: Math.max(-1000, Math.min(2500, Math.round(ref.startWl - dy * 4))),
        preset: "custom",
      }));
      return;
    }
    commitState((prev) => {
      if (plane === "axial") return { ...prev, sagittal: fx, coronal: 1 - fy };
      if (plane === "coronal") return { ...prev, sagittal: fx, axial: 1 - fy };
      return { ...prev, coronal: 1 - fx, axial: 1 - fy };
    });
  }, [commitState, state.wl, state.ww]);

  const handleOrthoHover = useCallback((plane: OrthoPlane, fx: number, fy: number) => {
    if (!volume || !shape || !meta?.bounds_mm) return;
    const [nY, nZ, nX] = shape;
    let ix = Math.round(clamp01(state.sagittal) * (nX - 1));
    let iy = Math.round(clamp01(state.axial) * (nY - 1));
    let iz = Math.round(clamp01(state.coronal) * (nZ - 1));
    if (plane === "axial") {
      ix = Math.round(fx * (nX - 1));
      iz = Math.round((1 - fy) * (nZ - 1));
    } else if (plane === "coronal") {
      ix = Math.round(fx * (nX - 1));
      iy = Math.round((1 - fy) * (nY - 1));
    } else {
      iz = Math.round((1 - fx) * (nZ - 1));
      iy = Math.round((1 - fy) * (nY - 1));
    }
    const hu = volume[(iy * nZ + iz) * nX + ix] ?? -1024;
    setHoverInfo({
      hu,
      x: sliceCoordMm(meta.bounds_mm, 0, ix / Math.max(1, nX - 1)),
      y: sliceCoordMm(meta.bounds_mm, 1, iy / Math.max(1, nY - 1)),
      z: sliceCoordMm(meta.bounds_mm, 2, iz / Math.max(1, nZ - 1)),
    });
  }, [volume, shape, meta?.bounds_mm, state.axial, state.coronal, state.sagittal]);

  const handleWheel = useCallback((plane: OrthoPlane, deltaY: number) => {
    if (!shape) return;
    const [nY, nZ, nX] = shape;
    const step = deltaY > 0 ? 1 : -1;
    commitState((prev) => {
      if (plane === "axial") {
        const next = Math.max(0, Math.min(nY - 1, Math.round(prev.axial * (nY - 1)) + step));
        return { ...prev, axial: next / Math.max(1, nY - 1) };
      }
      if (plane === "coronal") {
        const next = Math.max(0, Math.min(nZ - 1, Math.round(prev.coronal * (nZ - 1)) + step));
        return { ...prev, coronal: next / Math.max(1, nZ - 1) };
      }
      const next = Math.max(0, Math.min(nX - 1, Math.round(prev.sagittal * (nX - 1)) + step));
      return { ...prev, sagittal: next / Math.max(1, nX - 1) };
    });
  }, [commitState, shape]);

  // Derived dental arch spline (used in Panoramic & Transverse)
  const archControlPts = state.pano_curve && state.pano_curve.length >= 3 ? state.pano_curve : DEFAULT_ARCH_CURVE;
  const archSpline = useMemo(() => buildArchSpline(archControlPts, fovMm, 220), [archControlPts, fovMm]);

  // Derived images (computed only for active view mode so everything runs at 60 FPS!)
  const vm = state.view_mode;
  const needsOrtho = vm === "2x2" || vm === "3d_slices" || vm === "row" || vm === "axial" || vm === "coronal" || vm === "sagittal" || vm === "panoramic" || vm === "tmj" || vm === "transverse";
  const axialImg = useMemo(() => {
    if (!volume || !shape || !needsOrtho) return null;
    if (vm === "coronal" || vm === "sagittal") return null;
    return buildOrthogonalImage(volume, shape, fovMm, "axial", state.axial, state.coronal, state.sagittal, state.wl, state.ww, state.mip, 4, state.invert, state.filter);
  }, [volume, shape, fovMm, needsOrtho, vm, state.axial, state.coronal, state.sagittal, state.wl, state.ww, state.mip, state.invert, state.filter]);

  const coronalImg = useMemo(() => {
    if (!volume || !shape || !(vm === "2x2" || vm === "3d_slices" || vm === "row" || vm === "coronal")) return null;
    return buildOrthogonalImage(volume, shape, fovMm, "coronal", state.axial, state.coronal, state.sagittal, state.wl, state.ww, state.mip, 4, state.invert, state.filter);
  }, [volume, shape, fovMm, vm, state.axial, state.coronal, state.sagittal, state.wl, state.ww, state.mip, state.invert, state.filter]);

  const sagittalImg = useMemo(() => {
    if (!volume || !shape || !(vm === "2x2" || vm === "3d_slices" || vm === "row" || vm === "sagittal")) return null;
    return buildOrthogonalImage(volume, shape, fovMm, "sagittal", state.axial, state.coronal, state.sagittal, state.wl, state.ww, state.mip, 4, state.invert, state.filter);
  }, [volume, shape, fovMm, vm, state.axial, state.coronal, state.sagittal, state.wl, state.ww, state.mip, state.invert, state.filter]);

  const panoramicImg = useMemo(() => {
    if (!volume || !shape || vm !== "panoramic") return null;
    return buildPanoramicImage(volume, shape, fovMm, archSpline, state.pano_thickness_mm, state.pano_mip, state.wl, state.ww, state.invert, state.filter);
  }, [volume, shape, fovMm, vm, archSpline, state.pano_thickness_mm, state.pano_mip, state.wl, state.ww, state.invert, state.filter]);

  const cephImg = useMemo(() => {
    if (!volume || !shape || vm !== "ceph") return null;
    return buildCephalometricImage(volume, shape, fovMm, state.ceph_orient, state.ceph_mode, state.ceph_tilt, state.wl, state.ww, state.invert, state.filter);
  }, [volume, shape, fovMm, vm, state.ceph_orient, state.ceph_mode, state.ceph_tilt, state.wl, state.ww, state.invert, state.filter]);

  const tmjImgs = useMemo(() => {
    if (!volume || !shape || vm !== "tmj") return null;
    return {
      rSag: buildTmjImage(volume, shape, fovMm, "right", "sagittal", state.tmj_angle, state.tmj_offset, state.axial, state.wl, state.ww, state.invert, state.filter),
      rCor: buildTmjImage(volume, shape, fovMm, "right", "coronal", state.tmj_angle, state.tmj_offset, state.axial, state.wl, state.ww, state.invert, state.filter),
      lSag: buildTmjImage(volume, shape, fovMm, "left", "sagittal", state.tmj_angle, state.tmj_offset, state.axial, state.wl, state.ww, state.invert, state.filter),
      lCor: buildTmjImage(volume, shape, fovMm, "left", "coronal", state.tmj_angle, state.tmj_offset, state.axial, state.wl, state.ww, state.invert, state.filter),
    };
  }, [volume, shape, fovMm, vm, state.tmj_angle, state.tmj_offset, state.axial, state.wl, state.ww, state.invert, state.filter]);

  const transverseSlices = useMemo(() => {
    if (!volume || !shape || vm !== "transverse") return null;
    return buildTransverseImages(volume, shape, fovMm, archSpline, state.pano_pos, TRANSVERSE_OFFSETS_MM, state.wl, state.ww, state.invert, state.filter);
  }, [volume, shape, fovMm, vm, archSpline, state.pano_pos, state.wl, state.ww, state.invert, state.filter]);

  if (!hasVolume || !meta) return null;

  const axialSliceNum = Math.round(state.axial * Math.max(0, totalAxialSlices - 1)) + 1;
  const coronalSliceNum = Math.round(state.coronal * Math.max(0, totalCoronalSlices - 1)) + 1;
  const sagittalSliceNum = Math.round(state.sagittal * Math.max(0, totalSagittalSlices - 1)) + 1;

  const pinSlice = () => {
    if (!onPinToPlan) return;
    const axMm = sliceCoordMm(meta.bounds_mm, 1, state.axial);
    const coMm = sliceCoordMm(meta.bounds_mm, 2, state.coronal);
    const saMm = sliceCoordMm(meta.bounds_mm, 0, state.sagittal);
    onPinToPlan(
      `[DICOM ${vm.toUpperCase()} · Axial ${axialSliceNum}/${totalAxialSlices} (${axMm.toFixed(1)}mm) · Cor ${coronalSliceNum}/${totalCoronalSlices} (${coMm.toFixed(1)}mm) · Sag ${sagittalSliceNum}/${totalSagittalSlices} (${saMm.toFixed(1)}mm) · WL ${Math.round(state.wl)}/WW ${Math.round(state.ww)}]`,
    );
  };

  // Helper: render editable yellow dental arch spline overlay on top of Axial SVG
  const renderArchOverlay = (editable: boolean, showCrossPos: boolean) => {
    const halfMm = state.pano_thickness_mm * 0.5;
    const mainPath = archSpline.points
      .map((p, i) => `${i === 0 ? "M" : "L"} ${(p.fx * 100).toFixed(2)} ${(100 - p.fz * 100).toFixed(2)}`)
      .join(" ");
    const outerPath = archSpline.points
      .map((p, i) => {
        const ox = p.fx + (p.nx * halfMm) / Math.max(1, fovMm[0]);
        const oz = p.fz + (p.nz * halfMm) / Math.max(1, fovMm[2]);
        return `${i === 0 ? "M" : "L"} ${(ox * 100).toFixed(2)} ${(100 - oz * 100).toFixed(2)}`;
      })
      .join(" ");
    const innerPath = archSpline.points
      .map((p, i) => {
        const ix = p.fx - (p.nx * halfMm) / Math.max(1, fovMm[0]);
        const iz = p.fz - (p.nz * halfMm) / Math.max(1, fovMm[2]);
        return `${i === 0 ? "M" : "L"} ${(ix * 100).toFixed(2)} ${(100 - iz * 100).toFixed(2)}`;
      })
      .join(" ");
    const activePt = archSpline.points[Math.min(archSpline.points.length - 1, Math.round(state.pano_pos * (archSpline.points.length - 1)))];

    return (
      <div
        className={`absolute inset-0 ${editable ? "pointer-events-auto" : "pointer-events-none"}`}
        onPointerMove={(e) => {
          if (!editable || dragHandleIdx === null) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const fx = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / Math.max(1, rect.width)));
          const fz = Math.max(0.05, Math.min(0.95, 1 - (e.clientY - rect.top) / Math.max(1, rect.height)));
          commitState((prev) => {
            const pts = (prev.pano_curve ?? DEFAULT_ARCH_CURVE).map((p) => [p[0], p[1]] as [number, number]);
            pts[dragHandleIdx] = [fx, fz];
            return { ...prev, pano_curve: pts };
          });
        }}
        onPointerUp={() => setDragHandleIdx(null)}
        onPointerLeave={() => setDragHandleIdx(null)}
      >
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-full w-full overflow-visible">
          {editable && (
            <>
              <path d={outerPath} fill="none" stroke="#f5c542" strokeOpacity="0.45" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
              <path d={innerPath} fill="none" stroke="#f5c542" strokeOpacity="0.45" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
            </>
          )}
          <path d={mainPath} fill="none" stroke="#f5c542" strokeWidth="1.4" strokeDasharray="2 1.5" vectorEffect="non-scaling-stroke" />
          {showCrossPos && activePt && (
            <line
              x1={(activePt.fx - (activePt.nx * 24) / fovMm[0]) * 100}
              y1={100 - (activePt.fz - (activePt.nz * 24) / fovMm[2]) * 100}
              x2={(activePt.fx + (activePt.nx * 24) / fovMm[0]) * 100}
              y2={100 - (activePt.fz + (activePt.nz * 24) / fovMm[2]) * 100}
              stroke="#22d3ee"
              strokeWidth="1.8"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        {editable && archControlPts.map((pt, idx) => (
          <button
            key={idx}
            type="button"
            aria-label={t(`Drag arch point ${idx + 1}`, `Kéo điểm cung răng ${idx + 1}`)}
            onPointerDown={(e) => {
              e.stopPropagation();
              setDragHandleIdx(idx);
            }}
            className="absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 cursor-grab rounded-full border border-slate-950 bg-amber-400 shadow active:cursor-grabbing"
            style={{ left: `${pt[0] * 100}%`, top: `${(1 - pt[1]) * 100}%` }}
          />
        ))}
      </div>
    );
  };

  // Helper: render standard orthogonal slice tile (Axial / Coronal / Sagittal)
  const renderOrthoTile = (plane: OrthoPlane, extraClass = "", extraOverlay?: React.ReactNode, customLabels?: boolean) => {
    const isAxial = plane === "axial";
    const isCoronal = plane === "coronal";
    const img = isAxial ? axialImg : isCoronal ? coronalImg : sagittalImg;
    const title = isAxial ? "Axial" : isCoronal ? "Coronal" : "Sagittal";
    const sliceText = isAxial
      ? `Slice ${axialSliceNum} / ${totalAxialSlices}`
      : isCoronal
        ? `Slice ${coronalSliceNum} / ${totalCoronalSlices}`
        : `Slice ${sagittalSliceNum} / ${totalSagittalSlices}`;
    const sliderVal = isAxial ? state.axial : isCoronal ? state.coronal : state.sagittal;
    const sliderColor = isAxial ? "accent-rose-500" : isCoronal ? "accent-emerald-500" : "accent-blue-500";
    const labels = isAxial
      ? { top: "A", bottom: "P", left: "R", right: "L" }
      : isCoronal
        ? { top: "S", bottom: "I", left: "R", right: "L" }
        : { top: "S", bottom: "I", left: "A", right: "P" };
    const wMm = isAxial || isCoronal ? fovMm[0] : fovMm[2];
    const hMm = isAxial ? fovMm[2] : fovMm[1];
    const crossV = isAxial || isCoronal ? state.sagittal : 1 - state.coronal;
    const crossH = isAxial ? 1 - state.coronal : 1 - state.axial;
    const crossVC = isAxial || isCoronal ? "#f59e0b" : "#10b981";
    const crossHC = isAxial ? "#06b6d4" : "#22c55e";

    return (
      <div className={`relative flex min-h-0 min-w-0 flex-col overflow-hidden rounded-[10px] border border-slate-700/70 bg-[#070d1a] ${extraClass}`}>
        <div className="flex shrink-0 items-center justify-between gap-2 bg-[#0b1326] px-2.5 py-1 text-[11px]">
          <div className="flex min-w-0 items-center gap-2">
            <strong className="font-semibold text-white">{title}</strong>
            <span className="font-mono text-[10px] text-slate-400">{sliceText}</span>
          </div>
          <div className="flex items-center gap-1">
            {hoverInfo && vm === plane && (
              <span className="hidden font-mono text-[10px] text-cyan-300 sm:inline">
                {hoverInfo.hu} HU · X {hoverInfo.x.toFixed(1)} · Y {hoverInfo.y.toFixed(1)} · Z {hoverInfo.z.toFixed(1)} mm
              </span>
            )}
            <button
              type="button"
              onClick={() => toggleMaximize(plane)}
              className="rounded p-0.5 text-slate-300 hover:bg-slate-800 hover:text-white"
              title={vm === plane ? t("Restore layout", "Thu gọn bố cục") : t(`Maximize ${title}`, `Phóng to ${title}`)}
              aria-label={vm === plane ? t("Restore layout", "Thu gọn bố cục") : t(`Maximize ${title}`, `Phóng to ${title}`)}
            >
              {vm === plane ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
            </button>
          </div>
        </div>
        <RadiographCanvas
          image={img}
          alt={title}
          viewportKey={plane}
          widthMm={wMm}
          heightMm={hMm}
          crossVFrac={crossV}
          crossHFrac={crossH}
          crossVColor={crossVC}
          crossHColor={crossHC}
          showCrosshairs={state.crosshairs && !customLabels}
          labels={labels}
          measureTool={measureTool}
          measures={measures}
          draftPoints={draftMeasure.key === plane ? draftMeasure.points : []}
          onAddMeasurePoint={handleAddMeasurePoint}
          onPointerDrag={(fx, fy, e, phase) => handleOrthoPointer(plane, fx, fy, e, phase)}
          onHover={(fx, fy) => handleOrthoHover(plane, fx, fy)}
          onWheel={(dy) => handleWheel(plane, dy)}
          overlay={extraOverlay}
        />
        <div className="flex shrink-0 items-center gap-2 bg-[#0b1326] px-2.5 py-1">
          <input
            type="range"
            min={0}
            max={1}
            step={0.002}
            value={sliderVal}
            aria-label={title}
            onChange={(e) => {
              const v = Number(e.target.value);
              commitState((prev) =>
                isAxial ? { ...prev, axial: v } : isCoronal ? { ...prev, coronal: v } : { ...prev, sagittal: v },
              );
            }}
            className={`h-1.5 w-full cursor-pointer ${sliderColor}`}
          />
        </div>
      </div>
    );
  };

  return (
    <div
      className="pointer-events-none absolute inset-x-0 z-20 flex flex-col"
      style={{ top: topOffsetPx, bottom: 58 }}
    >
      {/* Top tresD-Style Diagnostic Mode Bar (44px) */}
      <div className="pointer-events-auto flex h-[44px] shrink-0 items-center gap-1.5 overflow-x-auto border-b border-slate-700/80 bg-[#081020]/95 px-2.5 text-[11px] text-slate-200 backdrop-blur">
        {/* View mode pills */}
        <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-slate-700/70 bg-slate-900/90 p-0.5">
          {MODE_BUTTONS.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setViewMode(m.id)}
              className={`whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium transition ${
                vm === m.id
                  ? "border border-emerald-400/60 bg-emerald-500/20 text-emerald-200 shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              {t(m.labelEn, m.labelVi)}
            </button>
          ))}
        </div>

        {/* Crosshairs toggle */}
        <button
          type="button"
          onClick={() => commitState((prev) => ({ ...prev, crosshairs: !prev.crosshairs }))}
          className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2 py-1 font-medium transition ${
            state.crosshairs
              ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-100"
              : "border-slate-700 bg-slate-900 text-slate-300 hover:text-white"
          }`}
          title={t("Toggle crosshairs", "Bật/tắt tâm chữ thập")}
        >
          <Crosshair size={12} /> <span className="hidden lg:inline">{t("Crosshairs", "Chữ thập")}</span>
        </button>

        {/* Window/Level presets */}
        <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-slate-700/70 bg-slate-900/90 p-0.5">
          {WINDOW_PRESETS.map((p) => {
            const active = Math.abs(state.wl - p.wl) < 5 && Math.abs(state.ww - p.ww) < 5;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => commitState((prev) => ({ ...prev, wl: p.wl, ww: p.ww, preset: p.id }))}
                className={`whitespace-nowrap rounded px-1.5 py-0.5 text-[10px] font-semibold transition ${
                  active ? "bg-cyan-500 text-slate-950" : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                {t(p.labelEn, p.labelVi)}
              </button>
            );
          })}
          <button
            type="button"
            onClick={() => commitState((prev) => ({ ...prev, invert: !prev.invert }))}
            className={`whitespace-nowrap rounded px-1.5 py-0.5 text-[10px] font-semibold ${
              state.invert ? "bg-slate-100 text-slate-950" : "text-slate-300 hover:bg-slate-800"
            }`}
          >
            {t("Inv", "Đảo")}
          </button>
        </div>

        {/* 2D Measurement Tools */}
        <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-slate-700/70 bg-slate-900/90 p-0.5">
          <button
            type="button"
            onClick={() => { setMeasureTool(measureTool === "distance" ? "cursor" : "distance"); setDraftMeasure({ key: "", points: [] }); }}
            className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
              measureTool === "distance" ? "bg-amber-400 text-slate-950" : "text-slate-300 hover:bg-slate-800"
            }`}
            title={t("2D Distance (mm)", "Đo khoảng cách 2D (mm)")}
          >
            <Ruler size={11} /> mm
          </button>
          <button
            type="button"
            onClick={() => { setMeasureTool(measureTool === "angle" ? "cursor" : "angle"); setDraftMeasure({ key: "", points: [] }); }}
            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
              measureTool === "angle" ? "bg-sky-400 text-slate-950" : "text-slate-300 hover:bg-slate-800"
            }`}
            title={t("2D Angle (°)", "Đo góc 2D (°)")}
          >
            ∠°
          </button>
          {measures.length > 0 && (
            <button
              type="button"
              onClick={() => { setMeasures([]); setDraftMeasure({ key: "", points: [] }); }}
              className="rounded px-1 py-0.5 text-rose-300 hover:bg-slate-800"
              title={t("Clear 2D measurements", "Xóa số đo 2D")}
            >
              <Trash2 size={11} />
            </button>
          )}
        </div>

        {/* 3D Cut */}
        <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-slate-700/70 bg-slate-900/90 p-0.5">
          <Scissors size={11} className="mx-1 text-slate-400" aria-hidden="true" />
          {(["none", "axial", "coronal", "sagittal"] as DicomClipAxis[]).map((ax) => (
            <button
              key={ax}
              type="button"
              onClick={() => commitState((prev) => ({ ...prev, clip_axis: ax }))}
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                state.clip_axis === ax ? "bg-rose-500 text-white" : "text-slate-300 hover:bg-slate-800"
              }`}
            >
              {ax === "none" ? t("Off", "Tắt") : ax[0].toUpperCase()}
            </button>
          ))}
          {state.clip_axis !== "none" && (
            <button
              type="button"
              onClick={() => commitState((prev) => ({ ...prev, clip_flip: !prev.clip_flip }))}
              className="rounded bg-slate-700 px-1 py-0.5 text-[10px] text-white"
              title={t("Flip cut", "Đảo chiều cắt")}
            >
              ⇄
            </button>
          )}
        </div>

        {/* Airway badge if computed */}
        {meta.airway && (
          <span className="shrink-0 rounded-full border border-sky-400/40 bg-sky-500/20 px-2 py-0.5 text-[10px] font-bold text-sky-200">
            {t(`Airway ${meta.airway.volume_cm3} cm³`, `Đường thở ${meta.airway.volume_cm3} cm³`)}
          </span>
        )}

        {/* Sync, Pin & Fullscreen */}
        <div className="ml-auto flex shrink-0 items-center gap-1">
          {state.use_mesh_studio && (
            <button
              type="button"
              onClick={() => commitState((prev) => ({ ...prev, use_mesh_studio: false }))}
              className="inline-flex items-center gap-1 rounded-md border border-emerald-400/50 bg-emerald-500/20 px-2 py-1 text-[10px] font-semibold text-emerald-200 hover:bg-emerald-500/30"
              title={t("Back to GPU Volume 3D", "Quay lại GPU Volume 3D")}
            >
              {t("← GPU 3D", "← GPU 3D")}
            </button>
          )}
          {canSync && onBroadcastState && (
            <button
              type="button"
              onClick={() => onBroadcastState(state)}
              className="inline-flex items-center gap-1 rounded-md border border-cyan-400/50 bg-cyan-500/15 px-2 py-1 text-[10px] font-semibold text-cyan-200 hover:bg-cyan-500/25"
            >
              <Radio size={11} /> {t("Sync", "Đồng bộ")}
            </button>
          )}
          {onPinToPlan && (
            <button
              type="button"
              onClick={pinSlice}
              className="inline-flex items-center gap-1 rounded-md bg-violet-600 px-2 py-1 text-[10px] font-semibold text-white hover:bg-violet-500"
            >
              <Pin size={11} /> {t("Pin", "Ghim")}
            </button>
          )}
          {onToggleFullscreen && (
            <button
              type="button"
              onClick={onToggleFullscreen}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] font-semibold transition ${
                isFullscreen
                  ? "border-emerald-400/60 bg-emerald-500/25 text-emerald-100 hover:bg-emerald-500/35"
                  : "border-slate-600/80 bg-slate-800/90 text-slate-100 hover:bg-slate-700"
              }`}
              title={isFullscreen ? t("Exit Fullscreen (F / Esc)", "Thoát toàn màn hình (F / Esc)") : t("Fullscreen (F)", "Toàn màn hình (F)")}
              aria-label={isFullscreen ? t("Exit Fullscreen", "Thoát toàn màn hình") : t("Fullscreen", "Toàn màn hình")}
            >
              {isFullscreen ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
              <span className="hidden sm:inline">{isFullscreen ? t("Exit", "Thoát") : t("Fullscreen", "Toàn màn hình")}</span>
            </button>
          )}
        </div>
      </div>

      {/* Persistent GPU Direct Volume 3D Renderer (never unmounts when toggling 2x2 / 3d_slices / row / 3d) */}
      {volume && shape && !state.use_mesh_studio && (vm === "2x2" || vm === "3d_slices" || vm === "row" || vm === "3d") && (
        <div
          className="pointer-events-auto"
          style={computeThreeSlotStyle(true, vm, 44, 0, true)}
        >
          <DicomVolume3D
            volume={volume}
            shape={shape}
            fovMm={fovMm}
            axial={state.axial}
            coronal={state.coronal}
            sagittal={state.sagittal}
            clipAxis={state.clip_axis}
            clipFlip={state.clip_flip}
            showPlanes={state.show_planes}
            showAxialGrid={(vm === "2x2" || vm === "3d_slices" || vm === "row" || vm === "3d") && state.crosshairs}
            renderMode={state.render3d_mode}
            thresholdHu={state.render3d_thresh}
            softOpacity={state.render3d_opacity}
            isExpanded={vm === "3d"}
            onToggleExpand={() => toggleMaximize("3d")}
            onModeChange={(nextMode: DicomRender3dMode, defaultThreshHu: number) => {
              commitState((prev) => ({
                ...prev,
                render3d_mode: nextMode,
                render3d_thresh: defaultThreshHu,
              }));
            }}
            onThresholdChange={(hu: number) => {
              commitState((prev) => ({ ...prev, render3d_thresh: hu }));
            }}
            onOpacityChange={(opacity: number) => {
              commitState((prev) => ({ ...prev, render3d_opacity: opacity }));
            }}
            onOpenMeshStudio={() => commitState((prev) => ({ ...prev, use_mesh_studio: true }))}
            onFallbackToMesh={() => commitState((prev) => ({ ...prev, use_mesh_studio: true }), false)}
          />
        </div>
      )}

      {/* Main Diagnostic Stage */}
      {volumeQuery.isPending && (vm !== "3d" || !state.use_mesh_studio) ? (
        <div className="pointer-events-auto flex flex-1 flex-col items-center justify-center gap-2 bg-[#060c18]/90 text-xs text-cyan-200 backdrop-blur">
          <SlidersHorizontal size={22} className="animate-pulse text-cyan-400" />
          <span>
            {t(
              `Loading CT volume (${meta.volume_bytes_gz ? (meta.volume_bytes_gz / 1024 / 1024).toFixed(1) + " MB" : "…"})`,
              `Đang tải dữ liệu lát cắt CT (${meta.volume_bytes_gz ? (meta.volume_bytes_gz / 1024 / 1024).toFixed(1) + " MB" : "…"})`,
            )}
          </span>
        </div>
      ) : volumeQuery.isError && (vm !== "3d" || !state.use_mesh_studio) ? (
        <div className="pointer-events-auto flex flex-1 items-center justify-center bg-[#060c18]/90 p-6 text-xs text-rose-200">
          {t("Unable to load DICOM volume.", "Không thể tải dữ liệu thể tích DICOM.")}
          <button type="button" onClick={() => void volumeQuery.refetch()} className="ml-3 rounded bg-rose-600 px-3 py-1 font-semibold text-white">
            {t("Retry", "Thử lại")}
          </button>
        </div>
      ) : vm === "3d" ? (
        /* Full 3D render — pointer-events-none lets the live Studio iframe own 100% of interaction */
        null
      ) : vm === "2x2" ? (
        <div className="pointer-events-none grid min-h-0 flex-1 grid-cols-2 grid-rows-2 gap-1.5 p-1.5">
          {/* Top-Left slot intentionally empty & transparent so live 3D iframe shows through */}
          <div className="rounded-[10px] border border-slate-700/70" />
          <div className="pointer-events-auto flex min-h-0 min-w-0 flex-col">{renderOrthoTile("axial", "flex-1")}</div>
          <div className="pointer-events-auto flex min-h-0 min-w-0 flex-col">{renderOrthoTile("coronal", "flex-1")}</div>
          <div className="pointer-events-auto flex min-h-0 min-w-0 flex-col">{renderOrthoTile("sagittal", "flex-1")}</div>
        </div>
      ) : vm === "3d_slices" ? (
        <div className="pointer-events-none grid min-h-0 flex-1 grid-cols-[66%_minmax(0,1fr)] gap-1.5 p-1.5">
          <div className="rounded-[10px] border border-slate-700/70" />
          <div className="pointer-events-auto grid min-h-0 min-w-0 grid-rows-3 gap-1.5">
            {renderOrthoTile("axial")}
            {renderOrthoTile("coronal")}
            {renderOrthoTile("sagittal")}
          </div>
        </div>
      ) : vm === "row" ? (
        <div className="pointer-events-none grid min-h-0 flex-1 grid-cols-4 gap-1.5 p-1.5">
          <div className="rounded-[10px] border border-slate-700/70" />
          <div className="pointer-events-auto flex min-h-0 min-w-0 flex-col">{renderOrthoTile("axial", "flex-1")}</div>
          <div className="pointer-events-auto flex min-h-0 min-w-0 flex-col">{renderOrthoTile("coronal", "flex-1")}</div>
          <div className="pointer-events-auto flex min-h-0 min-w-0 flex-col">{renderOrthoTile("sagittal", "flex-1")}</div>
        </div>
      ) : vm === "axial" || vm === "coronal" || vm === "sagittal" ? (
        <div className="pointer-events-auto flex min-h-0 flex-1 flex-col bg-[#060c18] p-1.5">
          {renderOrthoTile(vm, "flex-1")}
        </div>
      ) : vm === "panoramic" ? (
        <div className="pointer-events-auto grid min-h-0 flex-1 grid-cols-1 gap-1.5 bg-[#060c18] p-1.5 md:grid-cols-[40%_minmax(0,1fr)]">
          {/* Left: Axial slice with editable 7-point yellow dental arch spline */}
          <div className="flex min-h-0 min-w-0 flex-col gap-1.5">
            {renderOrthoTile("axial", "flex-1", renderArchOverlay(true, true), true)}
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-700/70 bg-[#0b1326] px-2.5 py-1.5 text-[11px]">
              <span className="text-slate-300">{t("Drag yellow points to fit dental arch", "Kéo các điểm vàng theo cung răng")}</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    if (!volume || !shape) return;
                    const detected = detectDentalArchCurve(volume, shape, state.axial);
                    commitState((prev) => ({ ...prev, pano_curve: detected }));
                  }}
                  className="inline-flex items-center gap-1 rounded-md bg-emerald-600/90 px-2 py-1 text-[10px] font-semibold text-white hover:bg-emerald-500"
                >
                  <Sparkles size={11} /> {t("Automatic curve", "Tự vẽ cung răng")}
                </button>
                <button
                  type="button"
                  onClick={() => commitState((prev) => ({ ...prev, pano_curve: DEFAULT_ARCH_CURVE.map((p) => [p[0], p[1]]) }))}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-600 bg-slate-800 px-2 py-1 text-[10px] text-slate-200 hover:bg-slate-700"
                >
                  <RotateCcw size={11} /> {t("Reset", "Đặt lại")}
                </button>
              </div>
            </div>
          </div>

          {/* Right: Curved Panoramic (OPG) radiograph */}
          <div className="flex min-h-0 min-w-0 flex-col overflow-hidden rounded-[10px] border border-slate-700/70 bg-[#070d1a]">
            <div className="flex shrink-0 items-center justify-between bg-[#0b1326] px-2.5 py-1 text-[11px]">
              <strong className="font-semibold text-white">{t("Panoramic (curved slice)", "Phim Toàn cảnh Panoramic (lát cắt cong)")}</strong>
              <span className="font-mono text-[10px] text-slate-400">
                {archSpline.totalArcMm.toFixed(0)} mm × {fovMm[1].toFixed(0)} mm
              </span>
            </div>
            <RadiographCanvas
              image={panoramicImg}
              alt="Panoramic OPG"
              viewportKey="panoramic"
              widthMm={archSpline.totalArcMm}
              heightMm={fovMm[1]}
              crossVFrac={state.pano_pos}
              crossVColor="#22d3ee"
              showCrosshairs={state.crosshairs}
              labels={{ left: "R", right: "L" }}
              measureTool={measureTool}
              measures={measures}
              draftPoints={draftMeasure.key === "panoramic" ? draftMeasure.points : []}
              onAddMeasurePoint={handleAddMeasurePoint}
              onPointerDrag={(fx) => commitState((prev) => ({ ...prev, pano_pos: fx }))}
            />
            <div className="flex shrink-0 flex-wrap items-center gap-3 border-t border-slate-800 bg-[#0b1326] px-3 py-1.5 text-[11px]">
              <label className="flex items-center gap-2">
                <span className="text-slate-400">{t("Thickness", "Độ dày")}</span>
                <input
                  type="range"
                  min={1}
                  max={40}
                  step={1}
                  value={state.pano_thickness_mm}
                  onChange={(e) => commitState((prev) => ({ ...prev, pano_thickness_mm: Number(e.target.value) }))}
                  className="h-1.5 w-24 cursor-pointer accent-emerald-400"
                />
                <strong className="w-11 font-mono text-white">{state.pano_thickness_mm} mm</strong>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-200">
                <input
                  type="checkbox"
                  checked={state.pano_mip}
                  onChange={(e) => commitState((prev) => ({ ...prev, pano_mip: e.target.checked }))}
                  className="accent-cyan-400"
                />
                MIP
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-400">
                {t("Filter", "Bộ lọc")}
                <select
                  value={state.filter}
                  onChange={(e) => commitState((prev) => ({ ...prev, filter: e.target.value as DicomFilterMode }))}
                  className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-white"
                >
                  <option value="normal">{t("Normal", "Bình thường")}</option>
                  <option value="sharpen">{t("Sharpen", "Sắc nét")}</option>
                  <option value="contrast">{t("Contrast", "Tương phản")}</option>
                </select>
              </label>
              <button
                type="button"
                onClick={() => setViewMode("transverse")}
                className="ml-auto rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-0.5 text-[10px] font-semibold text-cyan-200 hover:bg-cyan-500/25"
              >
                {t("Cross-sections →", "Xem lát cắt răng →")}
              </button>
            </div>
          </div>
        </div>
      ) : vm === "ceph" ? (
        <div className="pointer-events-auto flex min-h-0 flex-1 flex-col gap-1.5 bg-[#060c18] p-1.5">
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-[10px] border border-slate-700/70 bg-[#050811]">
            <div className="flex shrink-0 items-center justify-between bg-[#0b1326] px-3 py-1 text-[11px]">
              <strong className="font-semibold text-white">
                {t("Ceph (CBCT projection, 1:1 scale)", "Phim Sọ nghiêng / Thẳng Ceph (tỷ lệ 1:1)")}
              </strong>
              <span className="font-mono text-[10px] text-amber-300">
                {state.ceph_orient === "frontal" ? "PA" : state.ceph_orient.toUpperCase()} · {state.ceph_mode.toUpperCase()} · {(state.ceph_orient === "frontal" ? fovMm[0] : fovMm[2]).toFixed(0)} × {fovMm[1].toFixed(0)} mm
              </span>
            </div>
            <RadiographCanvas
              image={cephImg}
              alt="Cephalometric projection"
              viewportKey="ceph"
              widthMm={state.ceph_orient === "frontal" ? fovMm[0] : fovMm[2]}
              heightMm={fovMm[1]}
              rulerMm
              labels={state.ceph_orient === "frontal" ? { top: "S", bottom: "I", left: "R", right: "L" } : { top: "S", bottom: "I", left: "P", right: "A" }}
              measureTool={measureTool}
              measures={measures}
              draftPoints={draftMeasure.key === "ceph" ? draftMeasure.points : []}
              onAddMeasurePoint={handleAddMeasurePoint}
              onPointerDrag={(_fx, _fy, e, phase) => {
                if (phase === "up") { wlDragRef.current = null; return; }
                if (phase === "down") {
                  wlDragRef.current = { startX: e.clientX, startY: e.clientY, startWl: state.wl, startWw: state.ww };
                  return;
                }
                if (wlDragRef.current) {
                  const ref = wlDragRef.current;
                  commitState((prev) => ({
                    ...prev,
                    ww: Math.max(50, Math.min(4000, Math.round(ref.startWw + (e.clientX - ref.startX) * 6))),
                    wl: Math.max(-1000, Math.min(2500, Math.round(ref.startWl - (e.clientY - ref.startY) * 4))),
                  }));
                }
              }}
            />
          </div>

          {/* Ceph Bottom Control Bar (matches tresD DICOM Screenshot 6) */}
          <div className="flex shrink-0 flex-wrap items-center gap-2 rounded-lg border border-slate-700/70 bg-[#0b1326] px-3 py-1.5 text-[11px]">
            <div className="flex items-center gap-0.5 rounded-md border border-slate-700 bg-slate-900 p-0.5">
              {([
                ["lateral", "Lateral", "Nghiêng"],
                ["lateral_r", "Lateral R", "Bên Phải"],
                ["lateral_l", "Lateral L", "Bên Trái"],
                ["frontal", "Frontal (PA)", "Thẳng (PA)"],
              ] as [DicomCephOrient, string, string][]).map(([id, en, vi]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => commitState((prev) => ({ ...prev, ceph_orient: id }))}
                  className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                    state.ceph_orient === id ? "bg-emerald-500/25 text-emerald-200 border border-emerald-400/60" : "text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {t(en, vi)}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-0.5 rounded-md border border-slate-700 bg-slate-900 p-0.5">
              {([
                ["radiograph", "Radiograph", "X-quang"],
                ["mip", "MIP", "MIP"],
                ["soft", "Soft tissue", "Mô mềm"],
              ] as [DicomCephMode, string, string][]).map(([id, en, vi]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => commitState((prev) => ({ ...prev, ceph_mode: id }))}
                  className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                    state.ceph_mode === id ? "bg-cyan-500 text-slate-950" : "text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {t(en, vi)}
                </button>
              ))}
            </div>

            <label className="flex items-center gap-1.5 text-slate-400">
              {t("Tilt", "Xoay nghiêng")}
              <input
                type="range"
                min={-20}
                max={20}
                step={0.5}
                value={state.ceph_tilt}
                onChange={(e) => commitState((prev) => ({ ...prev, ceph_tilt: Number(e.target.value) }))}
                className="h-1.5 w-24 cursor-pointer accent-cyan-400"
              />
              <strong className="w-9 font-mono text-white">{state.ceph_tilt}°</strong>
            </label>

            <label className="inline-flex items-center gap-1.5 text-slate-400">
              {t("Filter", "Bộ lọc")}
              <select
                value={state.filter}
                onChange={(e) => commitState((prev) => ({ ...prev, filter: e.target.value as DicomFilterMode }))}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-white"
              >
                <option value="normal">{t("Normal", "Bình thường")}</option>
                <option value="sharpen">{t("Sharpen", "Sắc nét")}</option>
                <option value="contrast">{t("Contrast", "Tương phản")}</option>
              </select>
            </label>
          </div>
        </div>
      ) : vm === "tmj" ? (
        <div className="pointer-events-auto grid min-h-0 flex-1 grid-cols-1 gap-1.5 bg-[#060c18] p-1.5 md:grid-cols-[36%_minmax(0,1fr)]">
          <div className="flex min-h-0 min-w-0 flex-col gap-1.5">
            {renderOrthoTile("axial", "flex-1")}
            <div className="flex shrink-0 flex-wrap items-center gap-3 rounded-lg border border-slate-700/70 bg-[#0b1326] px-3 py-1.5 text-[11px]">
              <label className="flex items-center gap-1.5 text-slate-300">
                {t("Condyle Angle", "Góc lồi cầu")}
                <input
                  type="range"
                  min={0}
                  max={50}
                  step={1}
                  value={state.tmj_angle}
                  onChange={(e) => commitState((prev) => ({ ...prev, tmj_angle: Number(e.target.value) }))}
                  className="h-1.5 w-20 cursor-pointer accent-amber-400"
                />
                <strong className="w-8 font-mono text-white">{state.tmj_angle}°</strong>
              </label>
              <label className="flex items-center gap-1.5 text-slate-300">
                {t("AP Shift", "Dịch trước/sau")}
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.05}
                  value={state.tmj_offset}
                  onChange={(e) => commitState((prev) => ({ ...prev, tmj_offset: Number(e.target.value) }))}
                  className="h-1.5 w-20 cursor-pointer accent-cyan-400"
                />
              </label>
            </div>
          </div>
          <div className="grid min-h-0 min-w-0 grid-cols-2 grid-rows-2 gap-1.5">
            {([
              ["tmj-rs", t("Right TMJ · Sagittal", "TMJ Phải · Đứng dọc"), tmjImgs?.rSag ?? null],
              ["tmj-rc", t("Right TMJ · Coronal", "TMJ Phải · Trán"), tmjImgs?.rCor ?? null],
              ["tmj-ls", t("Left TMJ · Sagittal", "TMJ Trái · Đứng dọc"), tmjImgs?.lSag ?? null],
              ["tmj-lc", t("Left TMJ · Coronal", "TMJ Trái · Trán"), tmjImgs?.lCor ?? null],
            ] as [string, string, DiagnosticImage | null][]).map(([key, label, img]) => (
              <div key={key} className="flex min-h-0 flex-col overflow-hidden rounded-[10px] border border-slate-700/70 bg-[#070d1a]">
                <div className="flex shrink-0 items-center justify-between bg-[#0b1326] px-2.5 py-1 text-[11px]">
                  <strong className="font-semibold text-white">{label}</strong>
                  <span className="font-mono text-[10px] text-slate-400">64×64 mm</span>
                </div>
                <RadiographCanvas
                  image={img}
                  alt={label}
                  viewportKey={key}
                  widthMm={64}
                  heightMm={64}
                  measureTool={measureTool}
                  measures={measures}
                  draftPoints={draftMeasure.key === key ? draftMeasure.points : []}
                  onAddMeasurePoint={handleAddMeasurePoint}
                />
              </div>
            ))}
          </div>
        </div>
      ) : (
        /* Transverse / Tooth-by-Tooth Serial Cross-Sections */
        <div className="pointer-events-auto grid min-h-0 flex-1 grid-cols-1 gap-1.5 bg-[#060c18] p-1.5 md:grid-cols-[36%_minmax(0,1fr)]">
          <div className="flex min-h-0 min-w-0 flex-col gap-1.5">
            {renderOrthoTile("axial", "flex-1", renderArchOverlay(false, true), true)}
            <div className="flex shrink-0 items-center gap-2 rounded-lg border border-slate-700/70 bg-[#0b1326] px-3 py-1.5 text-[11px]">
              <ScanLine size={13} className="shrink-0 text-cyan-300" />
              <span className="shrink-0 text-slate-300">{t("Arch pos", "Vị trí cung răng")}</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.005}
                value={state.pano_pos}
                onChange={(e) => commitState((prev) => ({ ...prev, pano_pos: Number(e.target.value) }))}
                className="h-1.5 flex-1 cursor-pointer accent-cyan-400"
              />
              <strong className="w-12 text-right font-mono text-white">
                {(state.pano_pos * archSpline.totalArcMm).toFixed(0)} mm
              </strong>
            </div>
          </div>
          <div className="grid min-h-0 min-w-0 grid-cols-2 grid-rows-3 gap-1.5 sm:grid-cols-3 sm:grid-rows-2">
            {(transverseSlices ?? []).map(({ offsetMm, image }) => {
              const key = `tr-${offsetMm}`;
              return (
                <div key={key} className="flex min-h-0 flex-col overflow-hidden rounded-[10px] border border-slate-700/70 bg-[#070d1a]">
                  <div className="flex shrink-0 items-center justify-between bg-[#0b1326] px-2 py-1 text-[10px]">
                    <strong className={offsetMm === -1 || offsetMm === 1 ? "text-cyan-300" : "text-white"}>
                      {offsetMm >= 0 ? `+${offsetMm}` : offsetMm} mm
                    </strong>
                    <span className="font-mono text-slate-400">L ↔ B</span>
                  </div>
                  <RadiographCanvas
                    image={image}
                    alt={`Cross-section ${offsetMm}mm`}
                    viewportKey={key}
                    widthMm={image.width * image.mmPerPxX}
                    heightMm={image.height * image.mmPerPxY}
                    measureTool={measureTool}
                    measures={measures}
                    draftPoints={draftMeasure.key === key ? draftMeasure.points : []}
                    onAddMeasurePoint={handleAddMeasurePoint}
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
