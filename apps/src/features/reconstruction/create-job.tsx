import { reconstructionKeys } from "@/features/reconstruction/keys";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Camera, Plus } from "lucide-react";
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
const defaultOptions: UploadOptions = { engine: "cpu", preset: "deep" };
const maxNameLength = 120;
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
export function CreateJob({
  inline = false,
  onCreated,
}: { inline?: boolean; onCreated?: (job: Job) => void } = {}) {
  const [open, setOpen] = useState(false);
  const [projectName, setProjectName] = useState("");
  const [patientName, setPatientName] = useState("");
  const [file, setFile] = useState<File>();
  const videoInput = useRef<HTMLInputElement>(null);
  const recordInput = useRef<HTMLInputElement>(null);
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
    options.engine === "cpu" ? cpu?.available === false : !gpu?.available;
  function clearDraft() {
    setProjectName("");
    setPatientName("");
    setFile(undefined);
    if (videoInput.current) videoInput.current.value = "";
    if (recordInput.current) recordInput.current.value = "";
    setValidation(undefined);
  }
  const mutation = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error("Chọn video trước khi tạo phiên.");
      const body = new FormData();
      body.append("project_name", projectName.trim());
      if (patientName.trim()) body.append("patient_name", patientName.trim());
      body.append("options", JSON.stringify({ ...options, inpaint_markers: true }));
      const name = uploadName(file);
      if (name && name !== file.name) body.append("video", file, name);
      else body.append("video", file);
      const controller = new AbortController();
      uploading.current = controller;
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
  // While a video uploads: keep the screen on where the browser allows it (a locked
  // phone drops the upload) and warn before leaving the page.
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
  function submit(e: FormEvent) {
    e.preventDefault();
    setValidation(undefined);
    setCancelled(false);
    try {
      if (!projectName.trim()) throw new Error("Nhập tên dự án.");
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
  const form = (
    <form onSubmit={submit} className="reconstruction-form">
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
      </fieldset>
      {(validation || mutation.error) && (
        <ErrorMessage error={validation || mutation.error} />
      )}
      {cancelled && <p className="hint" role="status">Đã hủy tải video. Bấm "Tái tạo" để tải lại.</p>}
      {progress ? (
        <UploadStatus progress={progress} onCancel={() => uploading.current?.abort()} />
      ) : (
        <div className="reconstruction-form-actions">
          <Button type="submit" disabled={mutation.isPending || engineUnavailable}>
            Tái tạo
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
        <Button className="h-10">
          <Plus aria-hidden="true" />
          Tạo dự án
        </Button>
      </DialogTrigger>
      <DialogContent>
        <div>
          <DialogTitle className="text-2xl font-semibold">
            Tái tạo từ video
          </DialogTitle>
          <DialogDescription className="mt-2 text-muted-foreground">
            Dùng video quay nhiều góc với marker ArUco.
          </DialogDescription>
        </div>
        {form}
      </DialogContent>
    </Dialog>
  );
}

function UploadStatus({ progress, onCancel }: { progress: UploadProgress; onCancel(): void }) {
  const total = Math.max(progress.total, 1);
  const percent = Math.min(100, Math.floor((progress.loaded / total) * 100));
  const sent = progress.loaded >= progress.total && progress.total > 0;
  return (
    <div className="upload-status" role="status" aria-live="polite">
      <div className="upload-status-line">
        <strong>{sent ? "Máy chủ đang nhận video…" : `Đang tải video lên · ${percent}%`}</strong>
        <span className="hint">{bytes(progress.loaded)} / {bytes(progress.total)}</span>
      </div>
      <progress value={progress.loaded} max={total} aria-label="Tiến độ tải video" />
      <p className="hint">Giữ trang này mở và không khóa màn hình cho tới khi tải xong.</p>
      <div className="reconstruction-form-actions">
        <Button type="button" variant="outline" onClick={onCancel} disabled={sent}>Hủy tải</Button>
      </div>
    </div>
  );
}
