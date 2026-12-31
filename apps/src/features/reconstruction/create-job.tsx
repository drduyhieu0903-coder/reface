import { reconstructionKeys } from "@/features/reconstruction/keys";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Box, Camera, FolderOpen, Plus, ScanLine, Upload, X } from "lucide-react";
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
import { buildTarBlob } from "@/shared/lib/tar-stream";
import { tx, useLocale } from "@/shared/i18n/locale";

type UploadOptions = Pick<Options, "engine" | "preset">;
type CreateMode = "video" | "meshes" | "dicom";
type MeshUnit = "auto" | "mm" | "cm" | "m";
type MeshModelType = "auto" | "facial" | "cbct" | "ios" | "organ";
type MeshOrientation = "auto" | "yup_front_z" | "dicom_lps" | "dicom_ras" | "opencv" | "yup_back_z" | "zup_front_x" | "none";
type DicomPreset = "bone" | "bone_teeth" | "teeth" | "soft_bone" | "airway" | "custom";

const DICOM_ARCHIVE_EXT_RE = /\.(dcm|dicom|ima|zip|rar|tar|gz|tgz|7z)$/i;
const DICOM_JUNK_RE = /(^\.|thumbs\.db$|desktop\.ini$|\.(exe|dll|bat|cmd|sh|ini|log|xml|html?|txt|json|csv|pdf|jpe?g|png|bmp|gif|webp)$)/i;
const maxDicomBytes = 800 * 1024 * 1024;
const dicomAccept = ".dcm,.dicom,.ima,.zip,.rar,.tar,.gz,.tgz,.7z";

const ORGAN_TYPE_RE = /(?:^|[^a-z0-9])(heart|cardiac|coronary|ventric\w*|atrium|myocard\w*|pericard\w*|aorta|lung\w*|pulmon\w*|bronch\w*|trachea\w*|pleura\w*|alveol\w*|thorax|kidney\w*|renal|nephr\w*|ureter\w*|liver|hepat\w*|spleen|pancrea\w*|stomach|colon|viscer\w*|organ\w*|nih3d|tim|phoi|phổi|than|thận|gan)(?:$|[^a-z0-9])|(nội\s*tạng|noi[_\s-]*tang|tim[_\s-]*phoi|heart[_\s-]*kidney|lungs?[_\s-]*heart)/i;
const IOS_TYPE_RE = /(?:^|[^a-z0-9])(ios|itero|invisalign|clincheck|intraoral|trios|3shape|medit|exocad|aligner|dental|tooth|teeth|gingiva|occlus|bite|arch|upper|lower|rang|răng|nuou|nướu|cung)(?:$|[^a-z0-9])|(ham[_\s-]*tren|ham[_\s-]*duoi|hàm\s*trên|hàm\s*dưới|trong\s*miệng|trong[_\s-]*mieng)/i;
const CBCT_TYPE_RE = /(?:^|[^a-z0-9])(cbct|ct|dicom|dcm|bone|skull|crani\w*|mandib\w*|maxill\w*|zygoma\w*|orbit\w*|sinus|mimics|vsp|slicer|nifti|osteo\w*|lefort|xuong|xương|sọ)(?:$|[^a-z0-9])|(x[_\s-]*ray|hàm\s*mặt|ham[_\s-]*mat|xuong[_\s-]*ham|xương\s*hàm)/i;
const FACIAL_TYPE_RE = /(?:^|[^a-z0-9])(face|facial|skin|portrait|aruco|bellus|scaniverse|metashape|meshroom|polycam|da[_\s-]*mat|khuon[_\s-]*mat|khuôn\s*mặt)(?:$|[^a-z0-9])/i;

function inferMeshModelType(files: File[], projectName: string): Exclude<MeshModelType, "auto"> {
  const text = [projectName, ...files.map((f) => f.name)].join(" ");
  if (ORGAN_TYPE_RE.test(text)) return "organ";
  if (IOS_TYPE_RE.test(text) && !/(?:^|[^a-z0-9])(cbct|dicom|dcm|mimics)(?:$|[^a-z0-9])/i.test(text)) {
    return "ios";
  }
  if (CBCT_TYPE_RE.test(text)) return "cbct";
  if (FACIAL_TYPE_RE.test(text)) return "facial";
  if (files.some((f) => /\.(glb|gltf)$/i.test(f.name))) return "organ";
  if (files.some((f) => /\.(png|jpe?g|webp|mtl)$/i.test(f.name))) return "facial";
  return "cbct";
}

const MODEL_TYPE_META: Record<Exclude<MeshModelType, "auto">, { label: string; colorDescEn: string; colorDescVi: string; swatch: string }> = {
  facial: {
    label: "Facial Scan",
    colorDescEn: "Original photo texture (UV) / RGB face color",
    colorDescVi: "Màu ảnh thật / RGB gốc của khuôn mặt",
    swatch: "linear-gradient(135deg,#F0C4AE,#C88A72)",
  },
  cbct: {
    label: "CBCT / CT",
    colorDescEn: "Default: Realistic Bone (CT ivory texture)",
    colorDescVi: "Mặc định: Màu Xương Thực Tế (vân xương ngà CT)",
    swatch: "linear-gradient(135deg,#EFE6D2,#D0BC95)",
  },
  ios: {
    label: "IOS (Intraoral)",
    colorDescEn: "Default: Invisalign (coral-pink gingiva + bright enamel)",
    colorDescVi: "Mặc định: Màu Invisalign (nướu đỏ hồng + men răng sáng)",
    swatch: "linear-gradient(135deg,#CC3F42 48%,#F7F3EA 52%)",
  },
  organ: {
    label: "Visceral Organs (3D)",
    colorDescEn: "Default: Realistic Organ (Heart / Lung / Kidney / Liver)",
    colorDescVi: "Mặc định: Nội tạng thực tế (Tim / Phổi / Thận / Gan)",
    swatch: "linear-gradient(135deg,#D44042 45%,#E3949B 75%,#7A201E 100%)",
  },
};

const defaultOptions: UploadOptions = { engine: "cpu", preset: "deep" };
const maxNameLength = 120;
const maxMeshFiles = 12;
const maxMeshBytes = 400 * 1024 * 1024;
const meshAccept = ".stl,.ply,.obj,.glb,.gltf,.bin,.mtl,.png,.jpg,.jpeg,.webp";
const primaryMeshRe = /\.(stl|ply|obj|glb|gltf)$/i;
const allowedMeshRe = /\.(stl|ply|obj|glb|gltf|bin|mtl|png|jpe?g|webp)$/i;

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
  triggerLabel,
  triggerVariant = "default",
  onCreated,
}: {
  inline?: boolean;
  initialMode?: CreateMode;
  triggerLabel?: string;
  triggerVariant?: "default" | "outline";
  onCreated?: (job: Job) => void;
} = {}) {
  const { isEn, t } = useLocale();
  const effectiveTriggerLabel = triggerLabel ?? t("New Project", "Tạo dự án");
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<CreateMode>(initialMode);
  const [projectName, setProjectName] = useState("");
  const [patientName, setPatientName] = useState("");
  const [file, setFile] = useState<File>();
  const [meshFiles, setMeshFiles] = useState<File[]>([]);
  const [meshModelType, setMeshModelType] = useState<MeshModelType>("auto");
  const [meshUnit, setMeshUnit] = useState<MeshUnit>("auto");
  const [meshOrientation, setMeshOrientation] = useState<MeshOrientation>("auto");
  const [dicomFiles, setDicomFiles] = useState<File[]>([]);
  const [dicomPreset, setDicomPreset] = useState<DicomPreset>("bone");
  const [dicomIsoHu, setDicomIsoHu] = useState<number>(320);
  const videoInput = useRef<HTMLInputElement>(null);
  const recordInput = useRef<HTMLInputElement>(null);
  const meshInput = useRef<HTMLInputElement>(null);
  const dicomInput = useRef<HTMLInputElement>(null);
  const dicomFolderInput = useRef<HTMLInputElement>(null);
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
    setDicomFiles([]);
    setDicomPreset("bone");
    setDicomIsoHu(320);
    if (videoInput.current) videoInput.current.value = "";
    if (recordInput.current) recordInput.current.value = "";
    if (meshInput.current) meshInput.current.value = "";
    if (dicomInput.current) dicomInput.current.value = "";
    if (dicomFolderInput.current) dicomFolderInput.current.value = "";
    setValidation(undefined);
    setMode(initialMode);
  }

  const mutation = useMutation({
    mutationFn: async () => {
      const controller = new AbortController();
      uploading.current = controller;

      if (mode === "dicom") {
        if (dicomFiles.length === 0) {
          throw new Error(t("Please select a DICOM archive (.zip/.rar) or folder.", "Vui lòng chọn tệp nén DICOM (.zip/.rar) hoặc thư mục lát cắt CT."));
        }
        const shouldDirect = dicomFiles.length === 1 && DICOM_ARCHIVE_EXT_RE.test(dicomFiles[0].name);
        const uploadFile = shouldDirect
          ? dicomFiles[0]
          : new File([buildTarBlob(dicomFiles)], "dicom_series.tar", { type: "application/x-tar" });
        const body = new FormData();
        body.append("project_name", projectName.trim());
        if (patientName.trim()) body.append("patient_name", patientName.trim());
        body.append("preset", dicomPreset);
        if (dicomPreset === "custom") body.append("iso_hu", String(dicomIsoHu));
        body.append("file", uploadFile, uploadFile.name);
        setProgress({ loaded: 0, total: uploadFile.size });
        try {
          return await uploadJson<JobDetail>(`${jobsPath}/import-dicom`, body, {
            signal: controller.signal,
            onProgress: setProgress,
          });
        } finally {
          uploading.current = null;
          setProgress(null);
        }
      }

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

      if (!file) throw new Error(t("Select a video before starting.", "Chọn video trước khi tạo phiên."));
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
      setValidation(new Error(t(
        `Unsupported format: ${bad.name}. Only STL, PLY, OBJ, GLB, GLTF, BIN, MTL, PNG, JPG, WEBP are accepted.`,
        `Định dạng không hỗ trợ: ${bad.name}. Chỉ nhận STL, PLY, OBJ, GLB, GLTF, BIN, MTL, PNG, JPG, WEBP.`,
      )));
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
        setValidation(new Error(t(
          `Up to ${maxMeshFiles} files are allowed per import.`,
          `Chỉ cho phép tối đa ${maxMeshFiles} tệp mỗi lần.`,
        )));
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

  function appendDicomFiles(incoming: FileList | null, fromFolder = false) {
    if (!incoming || incoming.length === 0) return;
    setValidation(undefined);
    setCancelled(false);
    const list = Array.from(incoming).filter((f) => {
      if (f.size <= 0) return false;
      if (!fromFolder) return true;
      return !DICOM_JUNK_RE.test(f.name);
    });
    if (list.length === 0) {
      setValidation(new Error(t("No valid DICOM slice files found in the selected folder.", "Không tìm thấy tệp lát cắt DICOM hợp lệ trong thư mục đã chọn.")));
      return;
    }
    setDicomFiles(list);
    if (!projectName.trim()) {
      const first = list[0];
      const relPath = (first as File & { webkitRelativePath?: string }).webkitRelativePath || "";
      const folderName = fromFolder && relPath.includes("/") ? relPath.split("/")[0] : "";
      const suggested = folderName || first.name.replace(/\.(tar\.gz|tgz|zip|rar|tar|gz|7z|dcm|dicom|ima)$/i, "");
      if (suggested) setProjectName(suggested.slice(0, maxNameLength));
    }
    if (dicomInput.current) dicomInput.current.value = "";
    if (dicomFolderInput.current) dicomFolderInput.current.value = "";
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    setValidation(undefined);
    setCancelled(false);
    try {
      if (!projectName.trim()) throw new Error(t("Enter a project name.", "Nhập tên dự án."));
      if (mode === "dicom") {
        if (dicomFiles.length === 0) {
          throw new Error(t("Select a DICOM archive (.zip, .rar, .tar), multi-frame .dcm, or CT folder.", "Chọn tệp nén DICOM (.zip, .rar, .tar), file .dcm đa khung hoặc thư mục CT."));
        }
        const totalSize = dicomFiles.reduce((sum, f) => sum + f.size, 0);
        if (totalSize > maxDicomBytes) {
          throw new Error(t("Total DICOM size exceeds 800 MB.", "Tổng dung lượng DICOM vượt quá 800 MB."));
        }
        mutation.mutate();
        return;
      }
      if (mode === "meshes") {
        if (meshFiles.length === 0) throw new Error(t("Please select at least one 3D file (STL, PLY, OBJ, or GLB).", "Vui lòng chọn ít nhất một tệp 3D (STL, PLY, OBJ hoặc GLB)."));
        if (!meshFiles.some((f) => primaryMeshRe.test(f.name))) {
          throw new Error(t("At least one primary 3D mesh (.stl, .ply, .obj, .glb, or .gltf) is required.", "Cần ít nhất một tệp lưới 3D chính (.stl, .ply, .obj, .glb hoặc .gltf)."));
        }
        const totalSize = meshFiles.reduce((sum, f) => sum + f.size, 0);
        if (totalSize > maxMeshBytes) {
          throw new Error(t("Total 3D file size exceeds 400 MB.", "Tổng dung lượng các tệp 3D vượt 400 MB."));
        }
        mutation.mutate();
        return;
      }
      if (!file) throw new Error(t("Please select a video.", "Vui lòng chọn video."));
      if (!uploadName(file))
        throw new Error(t("Only MP4, MOV, or AVI videos are supported.", "Chỉ hỗ trợ video MP4, MOV hoặc AVI."));
      if (file.size > 1024 * 1024 * 1024)
        throw new Error(
          t("Video exceeds 1 GB. Check server upload limits.", "Video vượt 1 GB. Kiểm tra giới hạn upload trên máy chủ."),
        );
      mutation.mutate();
    } catch (e) {
      setValidation(e);
    }
  }

  const patch = (value: Partial<UploadOptions>) =>
    setOptions((o) => ({ ...o, ...value }));

  const totalMeshBytes = meshFiles.reduce((sum, f) => sum + f.size, 0);
  const totalDicomBytes = dicomFiles.reduce((sum, f) => sum + f.size, 0);
  const resolvedMeshType =
    meshModelType === "auto" ? inferMeshModelType(meshFiles, projectName) : meshModelType;
  const resolvedMeta = MODEL_TYPE_META[resolvedMeshType];

  const form = (
    <form onSubmit={submit} className="reconstruction-form">
      <div className="mb-4 grid grid-cols-3 gap-1.5 rounded-xl border border-border bg-muted/50 p-1" role="tablist" aria-label={t("3D data source", "Nguồn dữ liệu 3D")}>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "video"}
          disabled={mutation.isPending}
          onClick={() => { setMode("video"); setValidation(undefined); setCancelled(false); }}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-medium transition sm:text-sm ${
            mode === "video"
              ? "bg-card text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Camera className="size-4 shrink-0" aria-hidden="true" />
          <span className="truncate">{t("ArUco Video", "Video ArUco")}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "meshes"}
          disabled={mutation.isPending}
          onClick={() => { setMode("meshes"); setValidation(undefined); setCancelled(false); }}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-medium transition sm:text-sm ${
            mode === "meshes"
              ? "bg-card text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <Box className="size-4 shrink-0" aria-hidden="true" />
          <span className="truncate">{t("3D Files (STL/OBJ/GLB)", "File 3D (STL/OBJ/GLB)")}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "dicom"}
          disabled={mutation.isPending}
          onClick={() => { setMode("dicom"); setValidation(undefined); setCancelled(false); }}
          className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-medium transition sm:text-sm ${
            mode === "dicom"
              ? "bg-card text-foreground shadow-sm"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <ScanLine className="size-4 shrink-0" aria-hidden="true" />
          <span className="truncate">{t("DICOM (CBCT / CT)", "DICOM (CBCT / CT)")}</span>
        </button>
      </div>

      <fieldset disabled={mutation.isPending} className="reconstruction-fields">
        <div className="form-grid">
          <Field label={t("Project name", "Tên dự án")} id="project-name">
            <Input
              id="project-name"
              value={projectName}
              required
              maxLength={maxNameLength}
              onChange={(e) => setProjectName(e.target.value)}
            />
          </Field>
          <Field label={t("Patient name (optional)", "Tên bệnh nhân (tùy chọn)")} id="patient-name">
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
                {t("Facial scan video", "Video quét khuôn mặt")}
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
                  aria-label={t("Record video", "Quay video")}
                  onChange={(e) => chooseFile(e.target.files?.[0])}
                />
                <label htmlFor="video-record" className="reconstruction-file-record">
                  <Camera aria-hidden="true" />
                  {t("Record video", "Quay video")}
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
                      {file ? bytes(file.size) : t("MP4, MOV, or AVI. Max 1 GB.", "MP4, MOV hoặc AVI. Tối đa 1 GB.")}
                    </span>
                  </span>
                  <span className="reconstruction-file-action">
                    {file ? t("Change video", "Đổi video") : t("Choose video", "Chọn video")}
                    {!file && <span className="touch-only">{t(" from device", " có sẵn")}</span>}
                  </span>
                </label>
              </div>
            </div>
            <div className="form-grid">
              <Field label={t("Processor", "Bộ xử lý")} id="engine">
                <select
                  id="engine"
                  value={options.engine}
                  onChange={(e) =>
                    patch({ engine: e.target.value as Options["engine"] })
                  }
                >
                  <option value="cpu">CPU</option>
                  <option value="gpu" disabled={!gpu?.available}>
                    GPU NVIDIA CUDA{!gpu?.available ? t(" (unavailable)", " (không khả dụng)") : ""}
                  </option>
                </select>
              </Field>
              <Field label={t("Quality preset", "Mức xử lý")} id="preset">
                <select
                  id="preset"
                  value={options.preset}
                  onChange={(e) =>
                    patch({ preset: e.target.value as Options["preset"] })
                  }
                >
                  <option value="fast">{t("Fast", "Nhanh")}</option>
                  <option value="balanced">{t("Balanced", "Cân bằng")}</option>
                  <option value="deep">{t("Deep (recommended)", "Chuyên sâu (khuyến nghị)")}</option>
                  <option value="max">{t("Max 4K (slower)", "Tối đa 4K (chậm hơn)")}</option>
                </select>
              </Field>
            </div>
            {cpu?.reason && !cpu.available && (
              <p role="alert" className="text-destructive text-sm">
                {t(`CPU unavailable: ${cpu.reason}`, `CPU chưa sẵn sàng: ${cpu.reason}`)}
              </p>
            )}
            {capabilities.isError && (
              <p className="hint">
                {t("Could not detect GPU. Only CPU is available.", "Chưa xác định được GPU. Chỉ cho phép chọn CPU.")}
              </p>
            )}
          </>
        ) : mode === "dicom" ? (
          <>
            <div className="field">
              <label className="text-sm font-medium" id="dicom-files-label">
                {t("CBCT / CT DICOM Study (.zip, .rar, .dcm or folder)", "Dữ liệu phim CT / CBCT DICOM (.zip, .rar, .dcm hoặc thư mục)")}
              </label>
              <input
                ref={dicomInput}
                id="dicom-files"
                type="file"
                multiple
                className="sr-only"
                accept={dicomAccept}
                aria-labelledby="dicom-files-label"
                onChange={(e) => appendDicomFiles(e.target.files, false)}
              />
              <input
                ref={dicomFolderInput}
                id="dicom-folder"
                type="file"
                multiple
                className="sr-only"
                aria-label={t("Select DICOM folder", "Chọn thư mục DICOM")}
                {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
                onChange={(e) => appendDicomFiles(e.target.files, true)}
              />
              <div className="flex flex-wrap gap-2">
                <label
                  htmlFor="dicom-files"
                  className="reconstruction-file-picker flex-1 cursor-pointer"
                >
                  <span className="reconstruction-file-copy">
                    <strong>
                      {dicomFiles.length > 0
                        ? t(`${dicomFiles.length} file(s) ready (${bytes(totalDicomBytes)})`, `Đã chọn ${dicomFiles.length} tệp (${bytes(totalDicomBytes)})`)
                        : t("Choose .ZIP / .RAR / .DCM", "Chọn tệp .ZIP / .RAR / .DCM")}
                    </strong>
                    <span className="hint">
                      {t("Max 800 MB. Extracts 3D surface + MPR slices automatically.", "Tối đa 800 MB. Tự động dựng 3D + xuất lát cắt MPR.")}
                    </span>
                  </span>
                  <span className="reconstruction-file-action inline-flex items-center gap-1">
                    <Upload className="size-3.5" aria-hidden="true" />
                    {t("Archive / DCM", "Tệp nén / DCM")}
                  </span>
                </label>
                <label
                  htmlFor="dicom-folder"
                  className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-input bg-card px-4 py-3 text-sm font-medium text-foreground shadow-sm transition hover:bg-muted"
                >
                  <FolderOpen className="size-4 text-primary" aria-hidden="true" />
                  {t("DICOM Folder", "Chọn thư mục")}
                </label>
              </div>
              {dicomFiles.length > 0 && (
                <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-border bg-muted/40 px-3 py-2 text-xs">
                  <span className="truncate font-medium">
                    {dicomFiles.length === 1
                      ? dicomFiles[0].name
                      : t(`${dicomFiles.length} DICOM files bundled seamlessly as .tar`, `${dicomFiles.length} tệp DICOM sẽ được đóng gói .tar tự động`)}
                  </span>
                  <button
                    type="button"
                    onClick={() => setDicomFiles([])}
                    className="shrink-0 rounded p-0.5 text-muted-foreground hover:text-destructive"
                    aria-label={t("Clear DICOM selection", "Bỏ chọn tệp DICOM")}
                  >
                    <X className="size-3.5" aria-hidden="true" />
                  </button>
                </div>
              )}
            </div>
            <div className={dicomPreset === "custom" ? "form-grid" : "field"}>
              <Field label={t("3D Extraction Preset (tresD-inspired)", "Chế độ dựng 3D (tham khảo tresD)")} id="dicom-preset">
                <select
                  id="dicom-preset"
                  value={dicomPreset}
                  onChange={(e) => setDicomPreset(e.target.value as DicomPreset)}
                >
                  <option value="bone">{t("Bone (CT Ivory · 320 HU)", "Xương CT (Mặc định · 320 HU)")}</option>
                  <option value="bone_teeth">{t("Bone + Teeth (Dual-layer HU)", "Xương + Răng tách lớp HU")}</option>
                  <option value="teeth">{t("Teeth & Enamel (High HU · 950 HU)", "Chỉ Răng / Men răng (950 HU)")}</option>
                  <option value="soft_bone">{t("Soft Tissue + Bone", "Mô mềm + Xương sọ")}</option>
                  <option value="airway">{t("Airway Volume + Bone (cm³ / mm²)", "Phân tích Đường thở + Xương (cm³ / mm²)")}</option>
                  <option value="custom">{t("Custom HU Threshold…", "Ngưỡng HU tùy chỉnh…")}</option>
                </select>
              </Field>
              {dicomPreset === "custom" && (
                <Field label={t("HU Threshold (-600 to 2000)", "Ngưỡng HU (-600 đến 2000)")} id="dicom-iso-hu">
                  <Input
                    id="dicom-iso-hu"
                    type="number"
                    min={-600}
                    max={2000}
                    step={10}
                    value={dicomIsoHu}
                    onChange={(e) => setDicomIsoHu(Number(e.target.value))}
                  />
                </Field>
              )}
            </div>
            <p className="hint">
              {t(
                "Patient-identifying DICOM tags are stripped automatically. Includes live synced Axial / Coronal / Sagittal / Panoramic MIP viewer and 3D cross-section cutting inside the consultation room.",
                "Thông tin định danh bệnh nhân trong header DICOM được tự động loại bỏ. Kèm bảng đọc phim Axial / Coronal / Sagittal / MIP Toàn cảnh đồng bộ trực tiếp và cắt mặt phẳng 3D trong phòng hội chẩn.",
              )}
            </p>
          </>
        ) : (
          <>
            <div className="field">
              <label htmlFor="mesh-files" className="text-sm font-medium" id="mesh-files-label">
                {t("3D Files (CBCT, Facial Scan, IOS, Organ GLB)", "Tệp 3D (CBCT, Facial Scan, IOS, Nội tạng GLB)")}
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
                      ? t(`${meshFiles.length} files selected (${bytes(totalMeshBytes)})`, `Đã chọn ${meshFiles.length} tệp (${bytes(totalMeshBytes)})`)
                      : t("Select one or more 3D files", "Chọn một hoặc nhiều tệp 3D")}
                  </strong>
                  <span id="mesh-files-hint" className="hint">
                    {t(
                      `Supports STL, PLY, OBJ, GLB, GLTF with BIN / MTL / textures (PNG, JPG, WEBP). Up to ${maxMeshFiles} files, 400 MB total.`,
                      `Hỗ trợ STL, PLY, OBJ, GLB, GLTF kèm BIN / MTL / texture (PNG, JPG, WEBP). Tối đa ${maxMeshFiles} tệp, tổng 400 MB.`,
                    )}
                  </span>
                </span>
                <span className="reconstruction-file-action inline-flex items-center gap-1">
                  <Upload className="size-3.5" aria-hidden="true" />
                  {meshFiles.length > 0 ? t("Add files", "Thêm tệp") : t("Choose files", "Chọn tệp")}
                </span>
              </label>
              {meshFiles.length > 0 && (
                <ul className="mt-2 max-h-40 space-y-1.5 overflow-y-auto rounded-lg border border-border bg-muted/30 p-2" aria-label={t("Selected 3D files", "Danh sách tệp 3D đã chọn")}>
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
                        aria-label={t(`Remove ${f.name}`, `Xóa ${f.name}`)}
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
                {t("3D Modality (default color in Studio)", "Loại dữ liệu 3D (màu mặc định khi mở Studio)")}
              </label>
              <select
                id="mesh-model-type"
                value={meshModelType}
                onChange={(e) => setMeshModelType(e.target.value as MeshModelType)}
              >
                <option value="auto">{t("Auto-detect from file name / type", "Tự động phát hiện theo tên / tệp")}</option>
                <option value="facial">{t("Facial Scan — Original photo / skin texture", "Facial Scan — Màu ảnh thật / da mặt")}</option>
                <option value="cbct">{t("CBCT / CT — Realistic Bone", "CTCB / CT — Màu Xương Thực Tế")}</option>
                <option value="ios">{t("IOS (Intraoral) — Invisalign teeth & gingiva", "IOS (Trong miệng) — Màu răng & nướu Invisalign")}</option>
                <option value="organ">{t("Visceral Organs (Heart, Lung, Kidney, Liver — GLB / CT)", "Nội tạng 3D (Tim, Phổi, Thận, Gan — GLB / CT)")}</option>
              </select>
              <div className="mt-1.5 flex items-center gap-2 rounded-lg border border-border bg-muted/40 px-2.5 py-1.5 text-xs text-muted-foreground">
                <span
                  aria-hidden="true"
                  className="inline-block size-3.5 shrink-0 rounded-full border border-black/15 shadow-sm"
                  style={{ background: resolvedMeta.swatch }}
                />
                <span>
                  {meshModelType === "auto"
                    ? `${t("Detected", "Tự nhận diện")}: ${resolvedMeta.label} · `
                    : `${resolvedMeta.label} · `}
                  <strong className="font-medium text-foreground">{isEn ? resolvedMeta.colorDescEn : resolvedMeta.colorDescVi}</strong>
                </span>
              </div>
            </div>
            <div className="form-grid">
              <Field label={t("Scale unit", "Đơn vị kích thước")} id="mesh-unit">
                <select
                  id="mesh-unit"
                  value={meshUnit}
                  onChange={(e) => setMeshUnit(e.target.value as MeshUnit)}
                >
                  <option value="auto">{t("Auto-detect (mm / m)", "Tự động nhận diện (mm / m)")}</option>
                  <option value="mm">{t("Millimetres (mm — CBCT / IOS)", "Milimét (mm — CBCT / IOS)")}</option>
                  <option value="cm">{t("Centimetres (cm)", "Centimét (cm)")}</option>
                  <option value="m">{t("Metres (m — iOS / Scaniverse)", "Mét (m — iOS / Scaniverse)")}</option>
                </select>
              </Field>
              <Field label={t("Orientation normalization", "Chuẩn hóa hướng xoay")} id="mesh-orientation">
                <select
                  id="mesh-orientation"
                  value={meshOrientation}
                  onChange={(e) => setMeshOrientation(e.target.value as MeshOrientation)}
                >
                  <option value="auto">{t("Auto-align Up/Down · Left/Right · Front", "Tự động chuẩn hóa Trên/Dưới · Trái/Phải · Trước")}</option>
                  <option value="yup_front_z">{t("glTF / Blender (Y-up, front +Z)", "glTF / Blender (Y-lên, mặt +Z)")}</option>
                  <option value="dicom_lps">{t("CBCT / DICOM LPS (Z-up, front -Y)", "CBCT / DICOM chuẩn LPS (Z-lên, mặt -Y)")}</option>
                  <option value="dicom_ras">{t("3DSlicer / NIfTI RAS (Z-up, front +Y)", "3DSlicer / NIfTI chuẩn RAS (Z-lên, mặt +Y)")}</option>
                  <option value="opencv">{t("Camera / OpenCV (Y-down, front -Z)", "Camera / OpenCV (Y-xuống, mặt -Z)")}</option>
                  <option value="yup_back_z">{t("Y-up, front -Z (rotate 180°)", "Y-lên, mặt hướng -Z (quay 180°)")}</option>
                  <option value="zup_front_x">{t("Z-up, front +X", "Z-lên, mặt hướng +X")}</option>
                  <option value="none">{t("Keep original axes (no rotation)", "Giữ nguyên trục gốc (không xoay)")}</option>
                </select>
              </Field>
            </div>
            <p className="hint">
              {t(
                "You can pick files from multiple folders (e.g., CBCT bone .stl + IOS arch .ply + face .obj/.png). Models are rigidly oriented (no mirroring) while preserving co-registration; dense meshes (> 65,000 faces) are automatically QEM-decimated for smooth 60 FPS sketching.",
                "Có thể chọn lần lượt từ nhiều thư mục (ví dụ: xương CBCT .stl + cung răng IOS .ply + da mặt .obj/.png). Mô hình được xoay cứng theo chuẩn Trên/Dưới/Trái/Phải/Trước (không lật gương), giữ đồng trục giữa các lớp; lưới quá nặng (> 65.000 mặt) sẽ tự động tối ưu QEM để vẽ phác họa mượt 60 FPS.",
              )}
            </p>
          </>
        )}
      </fieldset>
      {(validation || mutation.error) && (
        <ErrorMessage error={validation || mutation.error} />
      )}
      {cancelled && (
        <p className="hint" role="status">
          {mode === "dicom"
            ? t("DICOM upload cancelled.", "Đã hủy tải dữ liệu DICOM.")
            : mode === "meshes"
              ? t("3D file upload cancelled.", "Đã hủy tải tệp 3D.")
              : t('Video upload cancelled. Click "Reconstruct" to try again.', 'Đã hủy tải video. Bấm "Tái tạo" để tải lại.')}
        </p>
      )}
      {progress ? (
        <UploadStatus
          progress={progress}
          label={mode === "dicom" ? "DICOM" : mode === "meshes" ? t("3D files", "tệp 3D") : "video"}
          processingLabel={mode === "dicom"
            ? t("Extracting CBCT/CT 3D model and MPR slices…", "Đang dựng mô hình 3D và trích xuất lát cắt MPR…")
            : mode === "meshes"
              ? t("Merging and preparing 3D Studio…", "Đang gộp và chuẩn bị 3D Studio…")
              : t("Server is receiving video…", "Máy chủ đang nhận video…")}
          onCancel={() => uploading.current?.abort()}
        />
      ) : (
        <div className="reconstruction-form-actions">
          <Button type="submit" disabled={mutation.isPending || engineUnavailable}>
            {mode === "dicom"
              ? t("Build 3D & MPR Studio", "Dựng 3D & Mở MPR")
              : mode === "meshes"
                ? t("Open in 3D Studio", "Mở trong 3D Studio")
                : t("Reconstruct", "Tái tạo")}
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
          {initialMode === "dicom" ? <ScanLine aria-hidden="true" /> : initialMode === "meshes" ? <Upload aria-hidden="true" /> : <Plus aria-hidden="true" />}
          {effectiveTriggerLabel}
        </Button>
      </DialogTrigger>
      <DialogContent>
        <div>
          <DialogTitle className="text-2xl font-semibold">
            {mode === "dicom"
              ? t("Import CBCT / CT DICOM Study", "Nhập phim CT / CBCT DICOM")
              : mode === "meshes"
                ? t("Import 3D Models", "Nhập dữ liệu 3D hội chẩn")
                : t("Reconstruct from Video", "Tái tạo từ video")}
          </DialogTitle>
          <DialogDescription className="mt-2 text-muted-foreground">
            {mode === "dicom"
              ? t("Upload a CBCT/CT DICOM folder or archive (.zip, .rar, .dcm) for 3D reconstruction, airway analysis, and live MPR consultation.", "Tải lên thư mục hoặc tệp nén DICOM (.zip, .rar, .dcm) để dựng 3D, đo đường thở và hội chẩn MPR trực tuyến.")
              : mode === "meshes"
                ? t("Upload STL, PLY, OBJ, or GLB files from CBCT, Facial Scan, IOS, or visceral organs (Heart, Lung, Kidney, Liver) directly into 3D Studio.", "Tải trực tiếp STL, PLY, OBJ, GLB từ CBCT, Facial Scan, IOS hoặc nội tạng (Tim, Phổi, Thận, Gan) để mở ngay trong 3D Studio.")
                : t("Use a multi-view video recorded with ArUco markers.", "Dùng video quay nhiều góc với marker ArUco.")}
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
  const { t } = useLocale();
  const total = Math.max(progress.total, 1);
  const percent = Math.min(100, Math.floor((progress.loaded / total) * 100));
  const sent = progress.loaded >= progress.total && progress.total > 0;
  return (
    <div className="upload-status" role="status" aria-live="polite">
      <div className="upload-status-line">
        <strong>{sent ? processingLabel : t(`Uploading ${label} · ${percent}%`, `Đang tải ${label} lên · ${percent}%`)}</strong>
        <span className="hint">{bytes(progress.loaded)} / {bytes(progress.total)}</span>
      </div>
      <progress value={progress.loaded} max={total} aria-label={t(`Upload progress ${label}`, `Tiến độ tải ${label}`)} />
      <p className="hint">{t("Keep this tab open and unlocked until the upload finishes.", "Giữ trang này mở và không khóa màn hình cho tới khi tải xong.")}</p>
      <div className="reconstruction-form-actions">
        <Button type="button" variant="outline" onClick={onCancel} disabled={sent}>{t("Cancel upload", "Hủy tải")}</Button>
      </div>
    </div>
  );
}
