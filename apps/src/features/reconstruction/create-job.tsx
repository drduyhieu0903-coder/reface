import { reconstructionKeys } from "@/features/reconstruction/keys";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Box, Camera, Plus, Upload, X } from "lucide-react";
import { Button } from "@/shared/ui/button";
import { Input } from "@/shared/ui/input";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
  DialogTrigger,
} from "@/shared/ui/dialog";
import { Field, ErrorMessage } from "@/shared/components/common";
import { json, uploadJson, type UploadProgress } from "@/shared/api/client";
import { jobsPath } from "@/shared/api/jobs";
import { type Job, type JobDetail, type Options, type Capabilities } from "@/shared/api/types";
import { bytes } from "@/shared/lib/utils";

type UploadOptions = Pick<Options, "engine" | "preset">;
type CreateMode = "video" | "meshes";
type MeshUnit = "auto" | "mm" | "cm" | "m";
type MeshModelType = "auto" | "facial" | "cbct" | "ios";
type MeshOrientation = "auto" | "dicom_lps" | "dicom_ras" | "opencv" | "yup_back_z" | "zup_front_x" | "none";

const IOS_TYPE_RE = /(?:^|[^a-z0-9])(ios|itero|invisalign|clincheck|intraoral|trios|3shape|medit|exocad|aligner|dental|tooth|teeth|gingiva|occlus|bite|arch|upper|lower|rang|răng|nuou|nướu|cung)(?:$|[^a-z0-9])|(ham[_\s-]*tren|ham[_\s-]*duoi|hàm\s*trên|hàm\s*dưới|trong\s*miệng|trong[_\s-]*mieng)/i;
const CBCT_TYPE_RE = /(?:^|[^a-z0-9])(cbct|ct|dicom|dcm|bone|skull|crani\w*|mandib\w*|maxill\w*|zygoma\w*|orbit\w*|sinus|mimics|vsp|slicer|nifti|osteo\w*|lefort|xuong|xương|sọ)(?:$|[^a-z0-9])|(x[_\s-]*ray|hàm\s*mặt|ham[_\s-]*mat|xuong[_\s-]*ham|xương\s*hàm)/i;
const FACIAL_TYPE_RE = /(?:^|[^a-z0-9])(face|facial|skin|portrait|aruco|bellus|scaniverse|metashape|meshroom|polycam|da[_\s-]*mat|khuon[_\s-]*mat|khuôn\s*mặt)(?:$|[^a-z0-9])/i;

function inferMeshModelType(files: File[], projectName: string): Exclude<MeshModelType, "auto"> {
  const text = [projectName, ...files.map((f) => f.name)].join(" ");
  if (IOS_TYPE_RE.test(text) && !/(?:^|[^a-z0-9])(cbct|dicom|dcm|mimics)(?:$|[^a-z0-9])/i.test(text)) {
    return "ios";
  }
  if (CBCT_TYPE_RE.test(text)) return "cbct";
  if (FACIAL_TYPE_RE.test(text)) return "facial";
  if (files.some((f) => /\.(png|jpe?g|webp|mtl)$/i.test(f.name))) return "facial";
  return "cbct";
}

const MODEL_TYPE_META: Record<Exclude<MeshModelType, "auto">, { label: string; colorDesc: string; swatch: string }> = {
  facial: {
    label: "Facial Scan",
    colorDesc: "Màu ảnh thật / RGB gốc của khuôn mặt",
    swatch: "linear-gradient(135deg,#F0C4AE,#C88A72)",
  },
  cbct: {
    label: "CTCB / CT",
    colorDesc: "Mặc định: Màu Xương Thực Tế (vân xương ngà CT)",
    swatch: "linear-gradient(135deg,#EFE6D2,#D0BC95)",
  },
  ios: {
    label: "IOS (Trong miệng)",
    colorDesc: "Mặc định: Màu Invisalign (nướu đỏ hồng + men răng sáng)",
    swatch: "linear-gradient(135deg,#CC3F42 48%,#F7F3EA 52%)",
  },
};

const defaultOptions: UploadOptions = { engine: "cpu", preset: "deep" };
const maxNameLength = 120;
const maxMeshFiles = 12;
const maxMeshBytes = 200 * 1024 * 1024;
const meshAccept = ".stl,.ply,.obj,.mtl,.png,.jpg,.jpeg,.webp";
const primaryMeshRe = /\.(stl|ply|obj)$/i;
const allowedMeshRe = /\.(stl|ply|obj|mtl|png|jpe?g|webp)$/i;

// MIME types alongside extensions so mobile pickers that don't map extensions
// still offer the gallery and camera (iOS Safari already does with either).
const videoTypes: Record<string, string> = {
  "video/mp4": ".mp4",
  "video/quicktime": ".mov",
  "video/x-msvideo": ".avi",
};
const videoAccept = [...Object.keys(videoTypes), ".mp4", ".mov", ".avi"].join(",");

/** Name sent to the server, which validates by extension; phone pickers can omit it. */
export function uploadName(file: Pick<File, "name" | "type">) {
  if (/\.(mp4|mov|avi)$/i.test(file.name)) return file.name;
  const extension = videoTypes[file.type];
  return extension ? `${file.name || "video"}${extension}` : undefined;
}

function fileBadge(name: string): string {
  const m = name.match(/\.([a-z0-9]+)$/i);
  const ext = (m?.[1] || "FILE").toUpperCase();
  if (ext === "PNG" || ext === "JPG" || ext === "JPEG" || ext === "WEBP") return "TEX";
  return ext;
}

export function CreateJob({
  inline = false,
  initialMode = "video",
  triggerLabel = "Tạo dự án",
  triggerVariant = "default",
  onCreated,
}: {
  inline?: boolean;
  initialMode?: CreateMode;
  triggerLabel?: string;
  triggerVariant?: "default" | "outline";
  onCreated?: (job: Job) => void;
} = {}) {
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<CreateMode>(initialMode);
  const [projectName, setProjectName] = useState("");
  const [patientName, setPatientName] = useState("");
  const [file, setFile] = useState<File>();
  const [meshFiles, setMeshFiles] = useState<File[]>([]);
  const [meshModelType, setMeshModelType] = useState<MeshModelType>("auto");
  const [meshUnit, setMeshUnit] = useState<MeshUnit>("auto");
  const [meshOrientation, setMeshOrientation] = useState<MeshOrientation>("auto");
  const videoInput = useRef<HTMLInputElement>(null);
  const recordInput = useRef<HTMLInputElement>(null);
  const meshInput = useRef<HTMLInputElement>(null);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const [cancelled, setCancelled] = useState(false);
  const uploading = useRef<AbortController | null>(null);
  const [options, setOptions] = useState(defaultOptions);
  const [validation, setValidation] = useState<unknown>();
  const queryClient = useQueryClient();
  const capabilities = useQuery({
    queryKey: reconstructionKeys.capabilities,
    queryFn: () => json<Capabilities>("/api/v1/capabilities"),
    staleTime: 60000,
  });
  const gpu = capabilities.data?.engines.find((e) => e.id === "gpu");
  const cpu = capabilities.data?.engines.find((e) => e.id === "cpu");
  const engineUnavailable =
    mode === "video" && (options.engine === "cpu" ? cpu?.available === false : !gpu?.available);

  function clearDraft() {
    setProjectName("");
    setPatientName("");
    setFile(undefined);
    setMeshFiles([]);
    setMeshModelType("auto");
    setMeshUnit("auto");
    setMeshOrientation("auto");
    if (videoInput.current) videoInput.current.value = "";
    if (recordInput.current) recordInput.current.value = "";
    if (meshInput.current) meshInput.current.value = "";
    setValidation(undefined);
    setMode(initialMode);
  }

  const mutation = useMutation({
    mutationFn: async () => {
      const controller = new AbortController();
      uploading.current = controller;

      if (mode === "meshes") {
        const total = meshFiles.reduce((sum, f) => sum + f.size, 0);
        const body = new FormData();
        body.append("project_name", projectName.trim());
        if (patientName.trim()) body.append("patient_name", patientName.trim());
        body.append("model_type", meshModelType);
        body.append("unit", meshUnit);
        body.append("orientation", meshOrientation);
        meshFiles.forEach((f) => body.append("files", f, f.name));
        setProgress({ loaded: 0, total });
        try {
          return await uploadJson<JobDetail>(`${jobsPath}/import-meshes`, body, {
            signal: controller.signal,
            onProgress: setProgress,
          });
        } finally {
          uploading.current = null;
          setProgress(null);
        }
      }

      if (!file) throw new Error("Chọn video trước khi tạo phiên.");
      const body = new FormData();
      body.append("project_name", projectName.trim());
      if (patientName.trim()) body.append("patient_name", patientName.trim());
      body.append("options", JSON.stringify({ ...options, inpaint_markers: true }));
      const name = uploadName(file);
      if (name && name !== file.name) body.append("video", file, name);
      else body.append("video", file);
      setProgress({ loaded: 0, total: file.size });
      try {
        return await uploadJson<JobDetail>(jobsPath, body, { signal: controller.signal, onProgress: setProgress });
      } finally {
        uploading.current = null;
        setProgress(null);
      }
    },
    onError: (error) => {
      if (error instanceof DOMException && error.name === "AbortError") {
        setCancelled(true);
        mutation.reset();
      }
    },
    onSuccess: ({ patient_name: _patientName, ...job }) => {
      const queryKey = reconstructionKeys.jobs;
      void queryClient.cancelQueries({ queryKey, exact: true });
      queryClient.setQueryData<{ items: Job[] }>(queryKey, (previous) => {
        const items = previous?.items ?? [];
        return items.some((item) => item.id === job.id) ? previous : { items: [job, ...items] };
      });
      setOpen(false);
      clearDraft();
      onCreated?.(job);
      void queryClient.invalidateQueries({ queryKey, exact: true });
    },
  });

  // While uploading: keep the screen on where the browser allows it and warn before leaving.
  const pending = mutation.isPending;
  useEffect(() => {
    if (!pending) return;
    let lock: { release(): Promise<void> } | null = null;
    let done = false;
    const wakeLock = (navigator as Navigator & {
      wakeLock?: { request(type: "screen"): Promise<{ release(): Promise<void> }> };
    }).wakeLock;
    void wakeLock?.request("screen").then((sentinel) => {
      if (done) void sentinel.release().catch(() => {});
      else lock = sentinel;
    }).catch(() => {});
    const warn = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => {
      done = true;
      window.removeEventListener("beforeunload", warn);
      if (lock) void lock.release().catch(() => {});
    };
  }, [pending]);

  function chooseFile(next: File | undefined) {
    setFile(next);
    setCancelled(false);
  }

  function appendMeshFiles(incoming: FileList | null) {
    if (!incoming || incoming.length === 0) return;
    setValidation(undefined);
    setCancelled(false);
    const added = Array.from(incoming);
    const bad = added.find((f) => !allowedMeshRe.test(f.name));
    if (bad) {
      setValidation(new Error(`Định dạng không hỗ trợ: ${bad.name}. Chỉ nhận STL, PLY, OBJ, MTL, PNG, JPG, WEBP.`));
      return;
    }
    setMeshFiles((prev) => {
      const next = [...prev];
      for (const f of added) {
        if (!next.some((existing) => existing.name === f.name && existing.size === f.size)) {
          next.push(f);
        }
      }
      if (next.length > maxMeshFiles) {
        setValidation(new Error(`Chỉ cho phép tối đa ${maxMeshFiles} tệp mỗi lần.`));
        return next.slice(0, maxMeshFiles);
      }
      return next;
    });
    if (!projectName.trim()) {
      const firstPrimary = added.find((f) => primaryMeshRe.test(f.name));
      if (firstPrimary) {
        setProjectName(firstPrimary.name.replace(/\.[^.]+$/, "").slice(0, maxNameLength));
      }
    }
    if (meshInput.current) meshInput.current.value = "";
  }

  function removeMeshFile(index: number) {
    setMeshFiles((prev) => prev.filter((_, i) => i !== index));
    setValidation(undefined);
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    setValidation(undefined);
    setCancelled(false);
    try {
      if (!projectName.trim()) throw new Error("Nhập tên dự án.");
      if (mode === "meshes") {
        if (meshFiles.length === 0) throw new Error("Vui lòng chọn ít nhất một tệp 3D (STL, PLY hoặc OBJ).");
        if (!meshFiles.some((f) => primaryMeshRe.test(f.name))) {
          throw new Error("Cần ít nhất một tệp lưới 3D chính (.stl, .ply hoặc .obj).");
        }
        const totalSize = meshFiles.reduce((sum, f) => sum + f.size, 0);
        if (totalSize > maxMeshBytes) {
          throw new Error("Tổng dung lượng các tệp 3D vượt 200 MB.");
        }
        mutation.mutate();
        return;
      }
      if (!file) throw new Error("Vui lòng chọn video.");
      if (!uploadName(file))
        throw new Error("Chỉ hỗ trợ video MP4, MOV hoặc AVI.");
      if (file.size > 1024 * 1024 * 1024)
        throw new Error(
          "Video vượt 1 GB. Kiểm tra giới hạn upload trên máy chủ.",
        );
      mutation.mutate();
    } catch (e) {
      setValidation(e);
    }
  }

  const patch = (value: Partial<UploadOptions>) =>
    setOptions((o) => ({ ...o, ...value }));

  const totalMeshBytes = meshFiles.reduce((sum, f) => sum + f.size, 0);
  const resolvedMeshType =
    meshModelType === "auto" ? inferMeshModelType(meshFiles, projectName) : meshModelType;
  const resolvedMeta = MODEL_TYPE_META[resolvedMeshType];

  const form = (
    <form onSubmit={submit} className="reconstruction-form">
      <div className="mb-4 grid grid-cols-2 gap-1.5 rounded-xl border border-border bg-muted/50 p-1" role="tablist" aria-label="Nguồn dữ liệu 3D">
        <button
          type="button"
          role="tab"
          aria-selected={mode === "video"}
          disabled={mutation.isPending}
          onClick={() => { setMode("video"); setValidation(undefined); setCancelled(false); }}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
            mode === "video"
              ? "bg-card text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Camera className="size-4" aria-hidden="true" />
          Từ video ArUco
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "meshes"}
          disabled={mutation.isPending}
          onClick={() => { setMode("meshes"); setValidation(undefined); setCancelled(false); }}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
            mode === "meshes"
              ? "bg-card text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Box className="size-4" aria-hidden="true" />
          Tải file 3D (STL / PLY / OBJ)
        </button>
      </div>

      <fieldset disabled={mutation.isPending} className="reconstruction-fields">
        <div className="form-grid">
          <Field label="Tên dự án" id="project-name">
            <Input
              id="project-name"
              value={projectName}
              required
              maxLength={maxNameLength}
              onChange={(e) => setProjectName(e.target.value)}
            />
          </Field>
          <Field label="Tên bệnh nhân (tùy chọn)" id="patient-name">
            <Input
              id="patient-name"
              value={patientName}
              maxLength={maxNameLength}
              autoComplete="off"
              onChange={(e) => setPatientName(e.target.value)}
            />
          </Field>
        </div>

        {mode === "video" ? (
          <>
            <div className="field">
              <label htmlFor="video" className="text-sm font-medium" id="video-label">
                Video quét khuôn mặt
              </label>
              <div className="reconstruction-file">
                {/* Touch devices: record straight from the back camera. */}
                <input
                  ref={recordInput}
                  id="video-record"
                  type="file"
                  className="sr-only"
                  accept="video/*"
                  capture="environment"
                  aria-label="Quay video"
                  onChange={(e) => chooseFile(e.target.files?.[0])}
                />
                <label htmlFor="video-record" className="reconstruction-file-record">
                  <Camera aria-hidden="true" />
                  Quay video
                </label>
                <input
                  ref={videoInput}
                  id="video"
                  type="file"
                  className="sr-only"
                  accept={videoAccept}
                  aria-labelledby="video-label"
                  aria-describedby="video-hint"
                  aria-required="true"
                  onChange={(e) => chooseFile(e.target.files?.[0])}
                />
                <label htmlFor="video" className="reconstruction-file-picker">
                  <span className="reconstruction-file-copy">
                    {file && <strong title={file.name}>{file.name}</strong>}
                    <span id="video-hint" className="hint">
                      {file ? bytes(file.size) : "MP4, MOV hoặc AVI. Tối đa 1 GB."}
                    </span>
                  </span>
                  <span className="reconstruction-file-action">
                    {file ? "Đổi video" : "Chọn video"}
                    {!file && <span className="touch-only"> có sẵn</span>}
                  </span>
                </label>
              </div>
            </div>
            <div className="form-grid">
              <Field label="Bộ xử lý" id="engine">
                <select
                  id="engine"
                  value={options.engine}
                  onChange={(e) =>
                    patch({ engine: e.target.value as Options["engine"] })
                  }
                >
                  <option value="cpu">CPU</option>
                  <option value="gpu" disabled={!gpu?.available}>
                    GPU NVIDIA CUDA{!gpu?.available ? " (không khả dụng)" : ""}
                  </option>
                </select>
              </Field>
              <Field label="Mức xử lý" id="preset">
                <select
                  id="preset"
                  value={options.preset}
                  onChange={(e) =>
                    patch({ preset: e.target.value as Options["preset"] })
                  }
                >
                  <option value="fast">Nhanh</option>
                  <option value="balanced">Cân bằng</option>
                  <option value="deep">Chuyên sâu (khuyến nghị)</option>
                  <option value="max">Tối đa 4K (chậm hơn)</option>
                </select>
              </Field>
            </div>
            {cpu?.reason && !cpu.available && (
              <p role="alert" className="text-destructive text-sm">
                CPU chưa sẵn sàng: {cpu.reason}
              </p>
            )}
            {capabilities.isError && (
              <p className="hint">
                Chưa xác định được GPU. Chỉ cho phép chọn CPU.
              </p>
            )}
          </>
        ) : (
          <>
            <div className="field">
              <label htmlFor="mesh-files" className="text-sm font-medium" id="mesh-files-label">
                Tệp 3D (CBCT, Facial Scan, IOS)
              </label>
              <input
                ref={meshInput}
                id="mesh-files"
                type="file"
                multiple
                className="sr-only"
                accept={meshAccept}
                aria-labelledby="mesh-files-label"
                aria-describedby="mesh-files-hint"
                onChange={(e) => appendMeshFiles(e.target.files)}
              />
              <label
                htmlFor="mesh-files"
                className="reconstruction-file-picker cursor-pointer"
              >
                <span className="reconstruction-file-copy">
                  <strong>
                    {meshFiles.length > 0
                      ? `Đã chọn ${meshFiles.length} tệp (${bytes(totalMeshBytes)})`
                      : "Chọn một hoặc nhiều tệp 3D"}
                  </strong>
                  <span id="mesh-files-hint" className="hint">
                    Hỗ trợ STL, PLY, OBJ kèm MTL / texture (PNG, JPG, WEBP). Tối đa {maxMeshFiles} tệp, tổng 200 MB.
                  </span>
                </span>
                <span className="reconstruction-file-action inline-flex items-center gap-1">
                  <Upload className="size-3.5" aria-hidden="true" />
                  {meshFiles.length > 0 ? "Thêm tệp" : "Chọn tệp"}
                </span>
              </label>
              {meshFiles.length > 0 && (
                <ul className="mt-2 max-h-40 space-y-1.5 overflow-y-auto rounded-lg border border-border bg-muted/30 p-2" aria-label="Danh sách tệp 3D đã chọn">
                  {meshFiles.map((f, idx) => (
                    <li
                      key={`${f.name}-${f.size}-${idx}`}
                      className="flex items-center justify-between gap-2 rounded-md bg-card px-2.5 py-1.5 text-xs shadow-sm"
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <span className="shrink-0 rounded bg-primary/10 px-1.5 py-0.5 text-[10px] font-bold text-primary">
                          {fileBadge(f.name)}
                        </span>
                        <span className="truncate font-medium" title={f.name}>{f.name}</span>
                        <span className="shrink-0 text-muted-foreground">{bytes(f.size)}</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => removeMeshFile(idx)}
                        aria-label={`Xóa ${f.name}`}
                        className="shrink-0 rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-destructive"
                      >
                        <X className="size-3.5" aria-hidden="true" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div className="field">
              <label htmlFor="mesh-model-type" className="text-sm font-medium">
                Loại dữ liệu 3D (màu mặc định khi mở Studio)
              </label>
              <select
                id="mesh-model-type"
                value={meshModelType}
                onChange={(e) => setMeshModelType(e.target.value as MeshModelType)}
              >
                <option value="auto">Tự động phát hiện theo tên / tệp</option>
                <option value="facial">Facial Scan — Màu ảnh thật / da mặt</option>
                <option value="cbct">CTCB / CT — Màu Xương Thực Tế</option>
                <option value="ios">IOS (Trong miệng) — Màu răng &amp; nướu Invisalign</option>
              </select>
              <div className="mt-1.5 flex items-center gap-2 rounded-lg border border-border bg-muted/40 px-2.5 py-1.5 text-xs text-muted-foreground">
                <span
                  aria-hidden="true"
                  className="inline-block size-3.5 shrink-0 rounded-full border border-black/15 shadow-sm"
                  style={{ background: resolvedMeta.swatch }}
                />
                <span>
                  {meshModelType === "auto" ? `Tự nhận diện: ${resolvedMeta.label} · ` : `${resolvedMeta.label} · `}
                  <strong className="font-medium text-foreground">{resolvedMeta.colorDesc}</strong>
                </span>
              </div>
            </div>
            <div className="form-grid">
              <Field label="Đơn vị kích thước" id="mesh-unit">
                <select
                  id="mesh-unit"
                  value={meshUnit}
                  onChange={(e) => setMeshUnit(e.target.value as MeshUnit)}
                >
                  <option value="auto">Tự động nhận diện (mm / m)</option>
                  <option value="mm">Milimét (mm — CBCT / IOS)</option>
                  <option value="cm">Centimét (cm)</option>
                  <option value="m">Mét (m — iOS / Scaniverse)</option>
                </select>
              </Field>
              <Field label="Chuẩn hóa hướng xoay" id="mesh-orientation">
                <select
                  id="mesh-orientation"
                  value={meshOrientation}
                  onChange={(e) => setMeshOrientation(e.target.value as MeshOrientation)}
                >
                  <option value="auto">Tự động chuẩn hóa Trên/Dưới · Trái/Phải · Trước</option>
                  <option value="dicom_lps">CBCT / DICOM chuẩn LPS (Z-lên, mặt -Y)</option>
                  <option value="dicom_ras">3DSlicer / NIfTI chuẩn RAS (Z-lên, mặt +Y)</option>
                  <option value="opencv">Camera / OpenCV (Y-xuống, mặt -Z)</option>
                  <option value="yup_back_z">Y-lên, mặt hướng -Z (quay 180°)</option>
                  <option value="zup_front_x">Z-lên, mặt hướng +X</option>
                  <option value="none">Giữ nguyên trục gốc (không xoay)</option>
                </select>
              </Field>
            </div>
            <p className="hint">
              Có thể chọn lần lượt từ nhiều thư mục (ví dụ: xương CBCT .stl + cung răng IOS .ply + da mặt .obj/.png). Mô hình được xoay cứng theo chuẩn Trên/Dưới/Trái/Phải/Trước (không lật gương), giữ đồng trục giữa các lớp; lưới quá nặng (&gt; 65.000 mặt) sẽ tự động tối ưu QEM để vẽ phác họa mượt 60 FPS.
            </p>
          </>
        )}
      </fieldset>
      {(validation || mutation.error) && (
        <ErrorMessage error={validation || mutation.error} />
      )}
      {cancelled && (
        <p className="hint" role="status">
          {mode === "meshes" ? "Đã hủy tải tệp 3D." : 'Đã hủy tải video. Bấm "Tái tạo" để tải lại.'}
        </p>
      )}
      {progress ? (
        <UploadStatus
          progress={progress}
          label={mode === "meshes" ? "tệp 3D" : "video"}
          processingLabel={mode === "meshes" ? "Đang gộp và chuẩn bị 3D Studio…" : "Máy chủ đang nhận video…"}
          onCancel={() => uploading.current?.abort()}
        />
      ) : (
        <div className="reconstruction-form-actions">
          <Button type="submit" disabled={mutation.isPending || engineUnavailable}>
            {mode === "meshes" ? "Mở trong 3D Studio" : "Tái tạo"}
          </Button>
        </div>
      )}
    </form>
  );

  if (inline) return form;

  return (
    <Dialog
      open={open}
      onOpenChange={(value) => {
        if (mutation.isPending) return;
        if (!value) {
          clearDraft();
          mutation.reset();
        }
        setOpen(value);
      }}
    >
      <DialogTrigger asChild>
        <Button variant={triggerVariant} className="h-10">
          {initialMode === "meshes" ? <Upload aria-hidden="true" /> : <Plus aria-hidden="true" />}
          {triggerLabel}
        </Button>
      </DialogTrigger>
      <DialogContent>
        <div>
          <DialogTitle className="text-2xl font-semibold">
            {mode === "meshes" ? "Nhập dữ liệu 3D hội chẩn" : "Tái tạo từ video"}
          </DialogTitle>
          <DialogDescription className="mt-2 text-muted-foreground">
            {mode === "meshes"
              ? "Tải trực tiếp STL, PLY, OBJ từ CBCT, Facial Scan hoặc IOS để mở ngay trong 3D Studio."
              : "Dùng video quay nhiều góc với marker ArUco."}
          </DialogDescription>
        </div>
        {form}
      </DialogContent>
    </Dialog>
  );
}

function UploadStatus({
  progress,
  label,
  processingLabel,
  onCancel,
}: {
  progress: UploadProgress;
  label: string;
  processingLabel: string;
  onCancel(): void;
}) {
  const total = Math.max(progress.total, 1);
  const percent = Math.min(100, Math.floor((progress.loaded / total) * 100));
  const sent = progress.loaded >= progress.total && progress.total > 0;
  return (
    <div className="upload-status" role="status" aria-live="polite">
      <div className="upload-status-line">
        <strong>{sent ? processingLabel : `Đang tải ${label} lên · ${percent}%`}</strong>
        <span className="hint">{bytes(progress.loaded)} / {bytes(progress.total)}</span>
      </div>
      <progress value={progress.loaded} max={total} aria-label={`Tiến độ tải ${label}`} />
      <p className="hint">Giữ trang này mở và không khóa màn hình cho tới khi tải xong.</p>
      <div className="reconstruction-form-actions">
        <Button type="button" variant="outline" onClick={onCancel} disabled={sent}>Hủy tải</Button>
      </div>
    </div>
  );
}
