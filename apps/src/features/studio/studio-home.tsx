import { reconstructionKeys } from "@/features/reconstruction";
import { studioKeys } from "@/features/studio/keys";
import { useCallback, useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "@tanstack/react-router";
import * as Select from "@radix-ui/react-select";
import { Activity, ArrowLeft, ArrowUpRight, Box, Check, ChevronDown, CircleAlert, CircleCheck, CircleMinus, Clock, FolderOpen, LayoutGrid, List, Pencil, Search, Trash2, X } from "lucide-react";
import { ErrorMessage, Field, Loading, Status } from "@/shared/components/common";
import { CaseHeader, CaseViews } from "@/shared/components/case-views";
import { ThemeToggle } from "@/shared/components/theme-toggle";
import { CreateJob, jobProgressText } from "@/features/reconstruction";
import { useAuth } from "@/features/auth";
import { CanvasUnavailable } from "@/features/studio/canvas-unavailable";
import { ShareDialog } from "@/features/studio/share-dialog";
import { StudioViewer } from "@/features/studio/studio-viewer";
import { Button } from "@/shared/ui/button";
import { AlertDialog, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogTitle, AlertDialogTrigger } from "@/shared/ui/alert-dialog";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/shared/ui/dialog";
import { Input } from "@/shared/ui/input";
import { activeJob, jobsPath } from "@/shared/api/jobs";
import { ApiError, json, request } from "@/shared/api/client";
import { canvasesPath, type CanvasInfo, type SharedCanvas } from "@/features/studio/api";
import { roleText } from "@/shared/i18n/vi";
import { tx, useLocale } from "@/shared/i18n/locale";
import { type Job, type ModelType } from "@/shared/api/types";
import { appPath } from "@/shared/lib/basepath";
import { date, progressFraction, progressPercent, projectName, searchText } from "@/shared/lib/utils";

const projectCollator = new Intl.Collator("vi-VN", { numeric: true });
const viewPreference = "aruco.studio.view";
const orderPreference = "aruco.studio.order";
type ProjectView = "grid" | "list";
const projectOrderKeys = ["newest", "oldest", "name"] as const;

function studioPreference(key: string) {
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function rememberStudioPreference(key: string, value: string) {
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    // The gallery can still use the selected preference in memory.
  }
}

function preferredOrder() {
  const stored = studioPreference(orderPreference);
  return projectOrderKeys.find((value) => value === stored) ?? "newest";
}

function preferredView(): ProjectView {
  const stored = studioPreference(viewPreference);
  if (stored === "list" || stored === "grid") return stored;
  // Phones start with the compact list: more cases on one screen when looking one up.
  return window.matchMedia?.("(max-width: 540px)").matches ? "list" : "grid";
}

function newestFirst(a: Job, b: Job) {
  return Date.parse(b.created_at) - Date.parse(a.created_at) || b.id.localeCompare(a.id);
}

export function StudioHomePage() {
  const { t } = useLocale();
  const navigate = useNavigate();
  const [editingUpload, setEditingUpload] = useState(false);
  const [trackedJobs, setTrackedJobs] = useState(() => new Set<string>());
  const [focusJobId, setFocusJobId] = useState<string | null>(null);
  const jobs = useQuery({
    queryKey: reconstructionKeys.jobs,
    queryFn: ({ signal }) => json<{ items: Job[] }>(jobsPath, { signal }),
    refetchInterval: ({ state }) => state.data?.items.some(activeJob) ? 2500 : false,
    refetchIntervalInBackground: true,
  });
  const shared = useQuery({
    queryKey: studioKeys.shared,
    queryFn: ({ signal }) => json<{ items: SharedCanvas[] }>(`${canvasesPath}/shared-with-me`, { signal }),
  });
  const sharedItems = shared.data?.items ?? [];
  const items = jobs.data?.items ?? [];
  const completed = items.filter((job) => job.status === "succeeded");
  // Unfinished cases sit in the gallery until they finish; failures stay until dismissed.
  const pending = items
    .filter((job) => job.status !== "succeeded" && (activeJob(job) || trackedJobs.has(job.id)))
    .sort(pendingOrder);
  const showProjects = (completed.length > 0 || sharedItems.length > 0 || pending.length > 0) && !editingUpload;
  const clearFocus = useCallback(() => setFocusJobId(null), []);

  useEffect(() => {
    const activeIds = jobs.data?.items.filter(activeJob).map((job) => job.id);
    if (!activeIds?.length) return;
    setTrackedJobs((previous) =>
      activeIds.every((id) => previous.has(id)) ? previous : new Set([...previous, ...activeIds]),
    );
  }, [jobs.data]);

  function handleCreated(job: Job) {
    if (job.status === "succeeded") {
      setEditingUpload(false);
      void navigate({ to: "/studio/$jobId", params: { jobId: job.id } });
      return;
    }
    setTrackedJobs((ids) => new Set([...ids, job.id]));
    setEditingUpload(false);
  }

  function dismissPending(jobId: string) {
    setTrackedJobs((ids) => new Set([...ids].filter((id) => id !== jobId)));
  }

  return (
    <div className="studio-library">
      <div className="reco-topbar">
        <div
          className="reco-cmd-trigger cursor-pointer"
          onClick={() => {
            window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true }));
          }}
        >
          <Search size={15} className="shrink-0 text-cyan-400" aria-hidden="true" />
          <span className="truncate">{t("Quick jump: cases, markers, accounts…", "Tìm nhanh ca bệnh, marker, tài khoản…")}</span>
          <kbd className="reco-cmd-kbd">Ctrl K</kbd>
        </div>
        <div className="flex items-center gap-2">
          <ThemeToggle variant="surface" compact />
          <span className="reco-network-pill">
            <span className="reco-network-dot" aria-hidden="true" />
            {t("Hospital Network · Online", "Mạng Hội chẩn · Trực tuyến")}
          </span>
        </div>
      </div>

      <div className="reco-modules-grid" aria-hidden="true">
        <div className="reco-module-card">
          <img src={appPath("/brand/reco-3d.webp")} alt="" width={46} height={46} className="reco-module-icon" />
          <div className="reco-module-meta">
            <span className="reco-module-tag">RECO 3D</span>
            <p className="reco-module-desc">
              {t("Facial Scan, CBCT Bone, DICOM MPR, IOS & GLB Organs", "Tái tạo 3D Khuôn mặt, Xương CBCT, DICOM MPR, Răng IOS & Nội tạng GLB")}
            </p>
          </div>
        </div>
        <div className="reco-module-card">
          <img src={appPath("/brand/reco-consult.webp")} alt="" width={46} height={46} className="reco-module-icon" />
          <div className="reco-module-meta">
            <span className="reco-module-tag">RECO Consult</span>
            <p className="reco-module-desc">
              {t("Live Multi-Doctor 3D Sync, Voice/Video & Surgical Plan", "Hội chẩn 3D đồng bộ góc nhìn, Đàm thoại & Kế hoạch mổ")}
            </p>
          </div>
        </div>
        <div className="reco-module-card">
          <img src={appPath("/brand/reco-connect.webp")} alt="" width={46} height={46} className="reco-module-icon" />
          <div className="reco-module-meta">
            <span className="reco-module-tag">RECO Connect</span>
            <p className="reco-module-desc">
              {t("1-Click QR Livestream & Clinical PDF Export", "Chia sẻ mã QR Livestream & Xuất báo cáo PDF lâm sàng")}
            </p>
          </div>
        </div>
      </div>

      <CaseViews current="projects" />
      <CaseHeader
        jobs={showProjects ? items : undefined}
        action={showProjects && (
          <div className="flex flex-wrap items-center gap-2">
            <CreateJob
              initialMode="dicom"
              triggerLabel={t("Import DICOM (CBCT/CT)", "Tải phim DICOM (CT/CBCT)")}
              triggerVariant="outline"
              onCreated={handleCreated}
            />
            <CreateJob
              initialMode="meshes"
              triggerLabel={t("Import 3D Files", "Tải file 3D")}
              triggerVariant="outline"
              onCreated={handleCreated}
            />
            <CreateJob onCreated={handleCreated} />
          </div>
        )}
      />
      {shared.isError && <ErrorMessage error={shared.error} retry={() => shared.refetch()} />}
      {!jobs.data ? (
        jobs.isError
          ? <ErrorMessage error={jobs.error} retry={() => jobs.refetch()} />
          : <Loading text={t("Loading models…", "Đang tải danh sách mô hình…")} />
      ) : showProjects ? (
        <StudioProjectGallery
          projects={completed}
          pending={pending}
          shared={sharedItems}
          onDismiss={dismissPending}
          focusJobId={focusJobId}
          onFocused={clearFocus}
        />
      ) : (
        <div className="studio-start">
          <section className="surface studio-upload" aria-labelledby="studio-upload-title" onChangeCapture={() => setEditingUpload(true)}>
            <div className="studio-upload-heading">
              <div>
                <h2 id="studio-upload-title">
                  {completed.length
                    ? t("Reconstruct from Video", "Tái tạo từ video")
                    : t("Create your first project", "Tạo dự án đầu tiên")}
                </h2>
                <p className="hint mt-1">
                  {t(
                    "Upload a multi-view facial scan video with ArUco markers.",
                    "Tải video quay khuôn mặt từ nhiều góc, có marker ArUco.",
                  )}
                </p>
              </div>
              {completed.length > 0 && (
                <Button variant="outline" onClick={() => setEditingUpload(false)}>{t("View projects", "Xem dự án")}</Button>
              )}
            </div>
            <CreateJob inline onCreated={(job) => {
              handleCreated(job);
              setFocusJobId(job.id);
            }} />
          </section>
        </div>
      )}
    </div>
  );
}

const pendingRank: Record<Job["status"], number> = { running: 0, queued: 1, failed: 2, cancelled: 3, succeeded: 4 };

function pendingOrder(a: Job, b: Job) {
  return pendingRank[a.status] - pendingRank[b.status]
    || (a.queue_position ?? 0) - (b.queue_position ?? 0)
    || newestFirst(a, b);
}

const pendingIcon = {
  queued: Clock,
  running: Activity,
  succeeded: CircleCheck,
  failed: CircleAlert,
  cancelled: CircleMinus,
};

function StudioPendingCard({ job, onDismiss, focus, onFocused }: {
  job: Job;
  onDismiss: (id: string) => void;
  focus: boolean;
  onFocused: () => void;
}) {
  const { t } = useLocale();
  const link = useRef<HTMLAnchorElement>(null);
  const title = projectName(job);
  const Icon = pendingIcon[job.status];
  const finished = !activeJob(job);
  const titleId = `studio-pending-${job.id}`;
  const statusId = `studio-pending-status-${job.id}`;

  useEffect(() => {
    if (!focus) return;
    link.current?.focus();
    onFocused();
  }, [focus, onFocused]);

  return (
    <li className="studio-pending" data-status={job.status}>
      <Link
        ref={link}
        to="/reconstructions/$jobId"
        params={{ jobId: job.id }}
        className="studio-project-card studio-pending-card"
        aria-labelledby={titleId}
        aria-describedby={statusId}
      >
        <div className="studio-project-preview studio-pending-preview" data-preview="pending">
          <FolderOpen size={22} aria-hidden="true" />
        </div>
        <div className="studio-project-info">
          <h2 id={titleId} title={title}>{title}</h2>
          <div className="studio-pending-status" id={statusId}>
            <p aria-live="polite"><Icon size={14} aria-hidden="true" /><span>{jobProgressText(job)}</span></p>
            {job.status === "running" && (
              <div className="studio-pending-progress">
                <progress aria-label={t(`Progress ${title}`, `Tiến độ ${title}`)} max={1} value={progressFraction(job.progress)} />
                <span>{progressPercent(job.progress)}%</span>
              </div>
            )}
          </div>
        </div>
      </Link>
      {finished && (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="studio-pending-dismiss"
          aria-label={t(`Dismiss notice ${title}`, `Ẩn thông báo ${title}`)}
          onClick={() => onDismiss(job.id)}
        >
          <X aria-hidden="true" />
        </Button>
      )}
    </li>
  );
}

const MODEL_TYPE_META: Record<ModelType, {
  labelEn: string;
  labelVi: string;
  filterDescEn: string;
  filterDescVi: string;
  swatch: string;
  badgeClass: string;
}> = {
  facial: {
    labelEn: "Facial Scan",
    labelVi: "Facial Scan",
    filterDescEn: "Original photo texture (UV) / RGB face color",
    filterDescVi: "Màu ảnh thật (UV) / RGB khuôn mặt",
    swatch: "linear-gradient(135deg,#F0C4AE,#C88A72)",
    badgeClass: "border-orange-300/70 bg-orange-50 text-orange-800 dark:border-orange-500/40 dark:bg-orange-500/15 dark:text-orange-200",
  },
  ios: {
    labelEn: "IOS",
    labelVi: "IOS",
    filterDescEn: "Invisalign (coral-pink gingiva + bright enamel)",
    filterDescVi: "Màu Invisalign (nướu đỏ hồng + men răng sáng)",
    swatch: "linear-gradient(135deg,#CC3F42 48%,#F7F3EA 52%)",
    badgeClass: "border-rose-300/70 bg-rose-50 text-rose-800 dark:border-rose-500/40 dark:bg-rose-500/15 dark:text-rose-200",
  },
  cbct: {
    labelEn: "CBCT",
    labelVi: "CT Conebeam",
    filterDescEn: "Realistic Bone (CT ivory texture)",
    filterDescVi: "Màu Xương Thực Tế (vân xương ngà CT)",
    swatch: "linear-gradient(135deg,#EFE6D2,#D0BC95)",
    badgeClass: "border-amber-300/80 bg-amber-50 text-amber-900 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-200",
  },
  organ: {
    labelEn: "Organ 3D",
    labelVi: "Nội tạng 3D",
    filterDescEn: "Anatomical organ shader (Heart / Lung / Kidney / Liver)",
    filterDescVi: "Màu giải phẫu nội tạng (Tim / Phổi / Thận / Gan)",
    swatch: "linear-gradient(135deg,#D44042 45%,#E3949B 75%,#7A201E 100%)",
    badgeClass: "border-red-300/80 bg-red-50 text-red-900 dark:border-red-500/40 dark:bg-red-500/15 dark:text-red-200",
  },
};

function inferClientModelType(item: {
  model_type?: ModelType | null;
  project_name?: string | null;
  input_filename?: string | null;
}): ModelType {
  if (item.model_type === "facial" || item.model_type === "ios" || item.model_type === "cbct" || item.model_type === "organ") {
    return item.model_type;
  }
  const text = `${item.project_name ?? ""} ${item.input_filename ?? ""}`.toLowerCase();
  if (/(?:^|[^a-z0-9])(heart|cardiac|coronary|lung|pulmon|bronch|trachea|pleura|kidney|renal|liver|hepat|spleen|pancrea|viscer|organ|nih3d|tim|phoi|phổi|than|thận|gan)(?:$|[^a-z0-9])|\.(glb|gltf)\b/.test(text)) {
    return "organ";
  }
  if (/(?:^|[^a-z0-9])(ios|itero|invisalign|clincheck|intraoral|dental|tooth|teeth|arch|upper|lower|rang|răng|nuou|nướu|cung|ham_tren|ham_duoi)(?:$|[^a-z0-9])/.test(text) && !/(cbct|dicom|dcm|mimics)/.test(text)) {
    return "ios";
  }
  if (/(?:^|[^a-z0-9])(cbct|ct|dicom|dcm|bone|skull|crani|mandib|maxill|segment|xuong|xương|sọ)(?:$|[^a-z0-9])/.test(text)) {
    return "cbct";
  }
  return "facial";
}

function ModelTypeBadge({ type }: { type: ModelType }) {
  const { isEn } = useLocale();
  const meta = MODEL_TYPE_META[type];
  return (
    <span className={`inline-flex w-fit shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-semibold leading-tight ${meta.badgeClass}`}>
      <span
        aria-hidden="true"
        className="inline-block size-2.5 shrink-0 rounded-full border border-black/15"
        style={{ background: meta.swatch }}
      />
      {isEn ? meta.labelEn : meta.labelVi}
    </span>
  );
}

function EditProjectDialog({
  job,
  open,
  onOpenChange,
}: {
  job: Job | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const { isEn, t } = useLocale();
  const client = useQueryClient();
  const [name, setName] = useState("");
  const [patientName, setPatientName] = useState("");
  const [modelType, setModelType] = useState<ModelType>("facial");
  const [applyFilter, setApplyFilter] = useState(true);

  useEffect(() => {
    if (!job || !open) return;
    setName(projectName(job));
    setPatientName(job.patient_name ?? "");
    setModelType(inferClientModelType(job));
    setApplyFilter(true);
  }, [job, open]);

  const save = useMutation({
    mutationFn: async () => {
      if (!job) throw new Error(t("Project not found.", "Không tìm thấy dự án."));
      const cleanName = name.trim();
      if (!cleanName) throw new Error(t("Project name cannot be empty.", "Tên dự án không được để trống."));
      const res = await request(`${canvasesPath}/${encodeURIComponent(job.id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_name: cleanName,
          patient_name: patientName.trim() || null,
          model_type: modelType,
          apply_color_filter: applyFilter,
        }),
      });
      return res.json() as Promise<CanvasInfo>;
    },
    onSuccess: async (updated) => {
      client.setQueryData<{ items: Job[] }>(reconstructionKeys.jobs, (prev) =>
        prev
          ? {
              ...prev,
              items: prev.items.map((it) =>
                it.id === updated.id
                  ? {
                      ...it,
                      project_name: updated.project_name,
                      patient_name: updated.patient_name ?? null,
                      model_type: updated.model_type ?? modelType,
                    }
                  : it,
              ),
            }
          : prev,
      );
      await client.invalidateQueries({ queryKey: studioKeys.canvas(updated.id) });
      void client.invalidateQueries({ queryKey: reconstructionKeys.jobs });
      onOpenChange(false);
    },
  });

  return (
    <Dialog
      open={open}
      onOpenChange={(v) => {
        if (save.isPending) return;
        if (!v) save.reset();
        onOpenChange(v);
      }}
    >
      <DialogContent>
        <div>
          <DialogTitle className="text-xl font-semibold">{t("Edit Project & 3D Modality", "Chỉnh sửa dự án & loại file 3D")}</DialogTitle>
          <DialogDescription className="mt-1 text-sm text-muted-foreground">
            {t(
              "Update details and apply the matching color preset (Facial Scan / IOS / CBCT / Organ 3D) in 3D Studio.",
              "Cập nhật thông tin và tự động áp bộ lọc màu tương ứng (Facial Scan / IOS / CT Conebeam / Nội tạng 3D) trong 3D Studio.",
            )}
          </DialogDescription>
        </div>
        <form
          className="mt-4 space-y-4"
          onSubmit={(e) => {
            e.preventDefault();
            save.mutate();
          }}
        >
          <Field label={t("Project name", "Tên dự án")} id="edit-project-name">
            <Input
              id="edit-project-name"
              value={name}
              required
              maxLength={120}
              onChange={(e) => setName(e.target.value)}
            />
          </Field>
          <Field label={t("Patient name (optional)", "Tên bệnh nhân (tùy chọn)")} id="edit-patient-name">
            <Input
              id="edit-patient-name"
              value={patientName}
              maxLength={120}
              autoComplete="off"
              onChange={(e) => setPatientName(e.target.value)}
            />
          </Field>
          <fieldset className="space-y-2">
            <legend className="text-sm font-medium">{t("3D modality & default color filter", "Loại file 3D & bộ lọc màu tương ứng")}</legend>
            <div className="grid gap-2">
              {(["facial", "ios", "cbct", "organ"] as ModelType[]).map((key) => {
                const meta = MODEL_TYPE_META[key];
                const active = modelType === key;
                return (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setModelType(key)}
                    className={`flex items-center gap-3 rounded-xl border px-3 py-2.5 text-left transition ${
                      active
                        ? "border-primary bg-primary/5 ring-1 ring-primary/40"
                        : "border-border bg-card hover:bg-secondary/60"
                    }`}
                  >
                    <span
                      aria-hidden="true"
                      className="inline-block size-6 shrink-0 rounded-full border border-black/15 shadow-sm"
                      style={{ background: meta.swatch }}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-sm font-semibold">{isEn ? meta.labelEn : meta.labelVi}</div>
                      <div className="text-xs text-muted-foreground">{isEn ? meta.filterDescEn : meta.filterDescVi}</div>
                    </div>
                    {active && <Check size={16} className="shrink-0 text-primary" aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
          </fieldset>
          <label className="flex cursor-pointer items-center gap-2 text-sm text-muted-foreground">
            <input
              type="checkbox"
              checked={applyFilter}
              onChange={(e) => setApplyFilter(e.target.checked)}
              className="size-4 accent-primary"
            />
            <span>{t("Apply matching default color filter in Studio", "Áp ngay bộ lọc màu mặc định tương ứng khi mở Studio")}</span>
          </label>
          {save.isError && <ErrorMessage error={save.error} />}
          <div className="flex flex-wrap justify-end gap-2 pt-1">
            <Button type="button" variant="outline" disabled={save.isPending} onClick={() => onOpenChange(false)}>
              {t("Cancel", "Hủy")}
            </Button>
            <Button type="submit" disabled={save.isPending || !name.trim()}>
              {save.isPending ? t("Saving…", "Đang lưu…") : t("Save & Apply", "Lưu & áp màu")}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function DeleteProjectDialog({
  job,
  open,
  onOpenChange,
}: {
  job: Job | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const { t } = useLocale();
  const client = useQueryClient();
  const title = job ? projectName(job) : "";
  const remove = useMutation({
    mutationFn: async () => {
      if (!job) throw new Error(t("Project not found.", "Không tìm thấy dự án."));
      return request(`${canvasesPath}/${encodeURIComponent(job.id)}`, { method: "DELETE" });
    },
    onSuccess: async () => {
      if (!job) return;
      await client.cancelQueries({ queryKey: reconstructionKeys.jobs });
      client.setQueryData<{ items: Job[] }>(reconstructionKeys.jobs, (prev) =>
        prev ? { ...prev, items: prev.items.filter((it) => it.id !== job.id) } : prev,
      );
      void client.invalidateQueries({ queryKey: reconstructionKeys.jobs });
      onOpenChange(false);
    },
  });

  return (
    <AlertDialog
      open={open}
      onOpenChange={(v) => {
        if (remove.isPending) return;
        if (!v) remove.reset();
        onOpenChange(v);
      }}
    >
      <AlertDialogContent>
        <AlertDialogTitle className="text-xl font-semibold">{t("Delete project?", "Xóa dự án?")}</AlertDialogTitle>
        <AlertDialogDescription className="break-words text-sm text-muted-foreground">
          {t("The 3D model, source files, notes, version history, and share links for ", "Mô hình, video nguồn còn lưu, ghi chú, lịch sử phiên bản và các liên kết chia sẻ của ")}
          <strong>{title}</strong>
          {t(" will be permanently deleted.", " sẽ bị xóa vĩnh viễn.")}
        </AlertDialogDescription>
        {remove.isError && <ErrorMessage error={remove.error} />}
        <div className="flex flex-wrap justify-end gap-2">
          <AlertDialogCancel disabled={remove.isPending}>{t("Keep", "Giữ lại")}</AlertDialogCancel>
          <Button variant="destructive" disabled={remove.isPending} onClick={() => remove.mutate()}>
            {remove.isPending ? t("Deleting…", "Đang xóa…") : t("Delete project", "Xóa dự án")}
          </Button>
        </div>
      </AlertDialogContent>
    </AlertDialog>
  );
}

function StudioProjectGallery({ projects, pending, shared, onDismiss, focusJobId, onFocused }: {
  projects: Job[];
  pending: Job[];
  shared: SharedCanvas[];
  onDismiss: (id: string) => void;
  focusJobId: string | null;
  onFocused: () => void;
}) {
  const { isEn, t } = useLocale();
  const projectOrders = [
    { value: "newest", label: t("Newest", "Mới nhất") },
    { value: "oldest", label: t("Oldest", "Cũ nhất") },
    { value: "name", label: t("Name A–Z", "Tên A–Z") },
  ] as const;
  const [search, setSearch] = useState("");
  const [typeFilter, setTypeFilter] = useState<"all" | ModelType>("all");
  const [order, setOrder] = useState(preferredOrder);
  const [view, setView] = useState(preferredView);
  const [editingJob, setEditingJob] = useState<Job | null>(null);
  const [deletingJob, setDeletingJob] = useState<Job | null>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const query = searchText(search.trim());
  const terms = query.split(/\s+/).filter(Boolean);
  const matchesType = (item: { model_type?: ModelType | null; project_name?: string | null; input_filename?: string | null }) =>
    typeFilter === "all" || inferClientModelType(item) === typeFilter;
  const matchesJob = (job: Job) => {
    if (!terms.length) return true;
    const meta = MODEL_TYPE_META[inferClientModelType(job)];
    const text = searchText([
      projectName(job), job.input_filename, job.id, date(job.created_at), meta.labelEn, meta.labelVi,
    ].join(" "));
    return terms.every((term) => text.includes(term));
  };
  const visible = projects.filter((job) => matchesType(job) && matchesJob(job));
  // Cases still in the pipeline stay first whatever the sort order.
  const visiblePending = typeFilter === "all" ? pending.filter(matchesJob) : [];
  const total = visible.length + visiblePending.length;
  const visibleShared = shared.filter((canvas) => {
    if (!matchesType(canvas)) return false;
    const meta = MODEL_TYPE_META[inferClientModelType(canvas)];
    const text = searchText(`${projectName(canvas)} ${canvas.owner_name} ${meta.labelEn} ${meta.labelVi}`);
    return terms.every((term) => text.includes(term));
  }).sort((a, b) => {
    if (order === "name") return projectCollator.compare(projectName(a), projectName(b));
    const difference = Date.parse(b.created_at) - Date.parse(a.created_at) || b.id.localeCompare(a.id);
    return order === "oldest" ? -difference : difference;
  });
  visible.sort((a, b) => {
    if (order === "oldest") return newestFirst(b, a);
    if (order === "name") {
      return projectCollator.compare(projectName(a), projectName(b)) || newestFirst(a, b);
    }
    return newestFirst(a, b);
  });

  function clearSearch() {
    setSearch("");
    searchInput.current?.focus();
  }

  function changeView(value: ProjectView) {
    setView(value);
    rememberStudioPreference(viewPreference, value);
  }

  function changeOrder(value: string) {
    const next = projectOrders.find((item) => item.value === value)?.value ?? "newest";
    setOrder(next);
    rememberStudioPreference(orderPreference, next);
  }

  return (
    <>
      <div className="studio-gallery-toolbar">
        <div className="search-input studio-gallery-search">
          <Search size={17} aria-hidden="true" />
          <Input
            ref={searchInput}
            type="search"
            aria-label={t("Search projects", "Tìm dự án")}
            placeholder={t("Search projects…", "Tìm dự án…")}
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Escape" && search && !event.nativeEvent.isComposing) {
                event.preventDefault();
                clearSearch();
              }
            }}
          />
          <span className="studio-gallery-results" role="status">
            {query && t(`${total + visibleShared.length} results`, `${total + visibleShared.length} kết quả`)}
          </span>
          {search && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="studio-gallery-clear"
              aria-label={t("Clear search", "Xóa nội dung tìm kiếm")}
              onClick={clearSearch}
            >
              <X aria-hidden="true" />
            </Button>
          )}
        </div>
        <div className="studio-gallery-controls">
          <Select.Root value={order} onValueChange={changeOrder}>
            <Select.Trigger asChild>
              <Button variant="outline" className="studio-sort-trigger" aria-label={t("Sort projects", "Sắp xếp dự án")}>
                <Select.Value />
                <Select.Icon asChild><ChevronDown className="studio-sort-chevron" aria-hidden="true" /></Select.Icon>
              </Button>
            </Select.Trigger>
            <Select.Portal>
              <Select.Content data-ui className="studio-sort-menu" position="popper" align="end" sideOffset={6}>
                <Select.Viewport>
                  {projectOrders.map(({ value, label }) => (
                    <Select.Item key={value} value={value} className="studio-sort-option">
                      <Select.ItemText>{label}</Select.ItemText>
                      <Select.ItemIndicator><Check size={15} aria-hidden="true" /></Select.ItemIndicator>
                    </Select.Item>
                  ))}
                </Select.Viewport>
              </Select.Content>
            </Select.Portal>
          </Select.Root>
          <div className="studio-view-controls" role="group" aria-label={t("View mode", "Kiểu hiển thị")}>
            <button type="button" aria-label={t("Grid view", "Dạng lưới")} title={t("Grid view", "Dạng lưới")} aria-pressed={view === "grid"} onClick={() => changeView("grid")}>
              <LayoutGrid size={17} aria-hidden="true" />
            </button>
            <button type="button" aria-label={t("List view", "Dạng danh sách")} title={t("List view", "Dạng danh sách")} aria-pressed={view === "list"} onClick={() => changeView("list")}>
              <List size={18} aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
      <div className="mb-3 flex flex-wrap items-center gap-1.5" role="group" aria-label={t("Filter by 3D modality", "Lọc theo loại file 3D")}>
        {(
          [
            { key: "all", label: t("All", "Tất cả") },
            { key: "facial", label: "Facial Scan" },
            { key: "ios", label: "IOS" },
            { key: "cbct", label: isEn ? "CBCT" : "CT Conebeam" },
            { key: "organ", label: isEn ? "Organ 3D" : "Nội tạng 3D" },
          ] as const
        ).map(({ key, label }) => {
          const active = typeFilter === key;
          const swatch = key === "all" ? null : MODEL_TYPE_META[key].swatch;
          return (
            <button
              key={key}
              type="button"
              aria-pressed={active}
              onClick={() => setTypeFilter(key)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition ${
                active
                  ? "border-primary bg-primary text-primary-foreground shadow-sm"
                  : "border-border bg-card text-muted-foreground hover:bg-secondary hover:text-foreground"
              }`}
            >
              {swatch && (
                <span
                  aria-hidden="true"
                  className="inline-block size-2.5 rounded-full border border-black/15"
                  style={{ background: swatch }}
                />
              )}
              {label}
            </button>
          );
        })}
      </div>
      {view === "list" && total > 0 && (
        <div className="studio-project-columns" aria-hidden="true">
          <span>{t("Project", "Dự án")}</span><span>{t("Type", "Loại file")}</span><span>{t("Created", "Ngày tạo")}</span><span className="text-right">{t("Actions", "Thao tác")}</span>
        </div>
      )}
      {total ? (
        <ul className={view === "grid" ? "studio-project-grid" : "studio-project-list"} aria-label={t("Projects", "Dự án")}>
          {visiblePending.map((job) => (
            <StudioPendingCard key={job.id} job={job} onDismiss={onDismiss} focus={focusJobId === job.id} onFocused={onFocused} />
          ))}
          {visible.map((job) => {
            const title = projectName(job);
            const canManage = job.can_delete !== false;
            return (
              <li key={job.id} className="studio-project-item">
                <StudioProjectCard
                  id={job.id}
                  title={title}
                  createdAt={job.created_at}
                  previewSrc={`${jobsPath}/${encodeURIComponent(job.id)}/files/preview_frontal.png`}
                  modelType={inferClientModelType(job)}
                  actions={
                    canManage ? (
                      <div className="studio-project-actions">
                        <Button
                          type="button"
                          variant="outline"
                          size="icon"
                          className="h-8 w-8"
                          aria-label={t(`Edit ${title}`, `Sửa ${title}`)}
                          title={t("Edit name & 3D modality", "Chỉnh sửa tên & loại file 3D")}
                          onClick={(e) => {
                            e.preventDefault();
                            e.stopPropagation();
                            setEditingJob(job);
                          }}
                        >
                          <Pencil className="size-3.5" aria-hidden="true" />
                        </Button>
                        <Button
                          type="button"
                          variant="outline"
                          size="icon"
                          className="h-8 w-8 text-destructive hover:bg-destructive-muted hover:text-destructive"
                          aria-label={t(`Delete ${title}`, `Xóa ${title}`)}
                          title={t("Delete project", "Xóa dự án")}
                          onClick={(e) => {
                            e.preventDefault();
                            e.stopPropagation();
                            setDeletingJob(job);
                          }}
                        >
                          <Trash2 className="size-3.5" aria-hidden="true" />
                        </Button>
                      </div>
                    ) : undefined
                  }
                />
              </li>
            );
          })}
        </ul>
      ) : visibleShared.length === 0 ? (
        <div className="surface studio-gallery-empty">
          <div>
            <h2>{t("No projects found", "Không tìm thấy dự án")}</h2>
            <p>{t("Try another search term, date, or modality filter.", "Thử tìm theo tên, ngày tạo hoặc đổi bộ lọc loại file.")}</p>
          </div>
          <Button variant="outline" size="sm" onClick={() => { clearSearch(); setTypeFilter("all"); }}>
            {t("Clear filters", "Xóa bộ lọc")}
          </Button>
        </div>
      ) : null}
      {shared.length > 0 && (
        <section aria-label={t("Shared with me", "Được chia sẻ với tôi")} className="mt-6">
          <h2 className="mb-4">{t("Shared with me", "Được chia sẻ với tôi")}</h2>
          <ul className={view === "grid" ? "studio-project-grid" : "studio-project-list"}>
            {visibleShared.map((canvas) => (
              <li key={canvas.id} className="studio-project-item">
                <StudioProjectCard id={canvas.id} title={projectName(canvas)} createdAt={canvas.created_at}
                  previewSrc={`${canvasesPath}/${encodeURIComponent(canvas.id)}/preview`}
                  modelType={inferClientModelType(canvas)}
                  meta={`${canvas.owner_name} · ${roleText[canvas.role]}`} />
              </li>
            ))}
          </ul>
        </section>
      )}
      <EditProjectDialog
        job={editingJob}
        open={Boolean(editingJob)}
        onOpenChange={(open) => { if (!open) setEditingJob(null); }}
      />
      <DeleteProjectDialog
        job={deletingJob}
        open={Boolean(deletingJob)}
        onOpenChange={(open) => { if (!open) setDeletingJob(null); }}
      />
    </>
  );
}

function StudioProjectCard({ id, title, createdAt, previewSrc, meta, modelType, actions }: {
  id: string;
  title: string;
  createdAt: string;
  previewSrc: string;
  meta?: string;
  modelType: ModelType;
  actions?: React.ReactNode;
}) {
  const { t } = useLocale();
  const [previewState, setPreviewState] = useState<"loading" | "ready" | "missing">("loading");
  const label = title;
  const dateId = `studio-project-date-${id}`;
  const missingPreviewId = `studio-project-preview-${id}`;

  return (
    <div className="studio-project-row">
      <Link
        to="/studio/$jobId"
        params={{ jobId: id }}
        className="studio-project-card"
        aria-labelledby={`studio-project-${id}`}
        aria-describedby={previewState === "missing" ? `${dateId} ${missingPreviewId}` : dateId}
      >
        <div className="studio-project-preview" data-preview={previewState}>
          {previewState === "missing" ? (
            <span className="studio-project-placeholder">
              <Box size={28} aria-hidden="true" />
              <span id={missingPreviewId}>{t("No preview image", "Chưa có ảnh xem trước")}</span>
            </span>
          ) : (
            <img
              src={previewSrc}
              alt=""
              loading="lazy"
              decoding="async"
              onLoad={() => setPreviewState("ready")}
              onError={() => setPreviewState("missing")}
            />
          )}
          {previewState === "loading" && <Box className="studio-project-loading" size={24} aria-hidden="true" />}
        </div>
        <div className="studio-project-info">
          <div className="studio-project-title-cell">
            <h2 id={`studio-project-${id}`} title={label}>{label}</h2>
            {meta && <p className="hint">{meta}</p>}
          </div>
          <div className="studio-project-type">
            <ModelTypeBadge type={modelType} />
          </div>
          <time id={dateId} dateTime={createdAt}>
            {date(createdAt)}
          </time>
        </div>
      </Link>
      {actions}
    </div>
  );
}

export function StudioProjectPage() {
  const { t } = useLocale();
  const auth = useAuth();
  const navigate = useNavigate();
  const client = useQueryClient();
  const [unavailable, setUnavailable] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const { jobId } = useParams({ strict: false }) as { jobId: string };
  const path = `${canvasesPath}/${encodeURIComponent(jobId)}`;
  const project = useQuery({
    queryKey: studioKeys.canvas(jobId),
    queryFn: () => json<CanvasInfo>(path),
    refetchInterval: ({ state }) => state.data && activeJob(state.data) ? 2000 : false,
  });
  const remove = useMutation({
    mutationFn: () => request(path, { method: "DELETE" }),
    onSuccess: async () => {
      await client.cancelQueries({ queryKey: reconstructionKeys.jobs });
      client.setQueryData<{ items: Job[] }>(reconstructionKeys.jobs, (jobs) => jobs && {
        ...jobs, items: jobs.items.filter((item) => item.id !== jobId),
      });
      void client.invalidateQueries({ queryKey: reconstructionKeys.jobs });
      await navigate({ to: "/studio", replace: true });
    },
  });
  const job = project.data;
  const title = job ? projectName(job) : "";

  return (
    <div className="studio-project">
      <Link to="/studio" className="back-link">
        <ArrowLeft size={16} aria-hidden="true" />
        {t("All projects", "Tất cả dự án")}
      </Link>
      {unavailable ? <CanvasUnavailable /> : project.isError ? (
        project.error instanceof ApiError && project.error.status === 404
          ? <CanvasUnavailable />
          : <ErrorMessage error={project.error} retry={() => project.refetch()} />
      ) : job ? (
        <>
          <header className="reco-case-banner">
            <div className="reco-case-fields">
              <div className="reco-case-field">
                <span>{t("Case ID", "Mã ca bệnh")}</span>
                <span className="mono text-xs font-semibold text-cyan-300">RECO-{job.id.slice(0, 8).toUpperCase()}</span>
              </div>
              <div className="reco-case-divider" aria-hidden="true" />
              <div className="reco-case-field">
                <span>{t("Clinical Case", "Hồ sơ 3D")}</span>
                <h1 className="text-xl font-bold leading-tight text-white sm:text-2xl">{title}</h1>
              </div>
              <div className="reco-case-divider" aria-hidden="true" />
              <div className="reco-case-field">
                <span>{t("3D Modality", "Loại dữ liệu")}</span>
                <div><ModelTypeBadge type={inferClientModelType(job)} /></div>
              </div>
              <div className="reco-case-divider" aria-hidden="true" />
              <div className="reco-case-field">
                <span>{t("Case Status", "Trạng thái")}</span>
                <span className="reco-network-pill py-0.5 text-[11px]">
                  <span className="reco-network-dot" aria-hidden="true" />
                  {job.status === "succeeded" ? t("3D Studio Ready", "Sẵn sàng hội chẩn") : t("Processing", "Đang xử lý")}
                </span>
              </div>
            </div>
            {job.role === "owner" && (
              <div className="flex shrink-0 items-center gap-2">
                <ShareDialog jobId={jobId} projectTitle={title} />
                {job.can_delete && (
                  <AlertDialog open={deleteOpen} onOpenChange={(open) => {
                    if (!remove.isPending) {
                      remove.reset();
                      setDeleteOpen(open);
                    }
                  }}>
                    <AlertDialogTrigger asChild>
                      <Button variant="outline" aria-label={t("Delete project", "Xóa dự án")} title={t("Delete project", "Xóa dự án")}
                        className="text-destructive hover:bg-destructive-muted hover:text-destructive max-sm:w-10 max-sm:px-0">
                        <Trash2 aria-hidden="true" /> <span className="hidden sm:inline">{t("Delete project", "Xóa dự án")}</span>
                      </Button>
                    </AlertDialogTrigger>
                    <AlertDialogContent>
                      <AlertDialogTitle className="text-xl font-semibold">{t("Delete project?", "Xóa dự án?")}</AlertDialogTitle>
                      <AlertDialogDescription className="break-words text-sm text-muted-foreground">
                        {t("The 3D model, source files, notes, version history, and share links for ", "Mô hình, video nguồn còn lưu, ghi chú, lịch sử phiên bản và các liên kết chia sẻ của ")}
                        <strong>{title}</strong>
                        {t(" will be permanently deleted.", " sẽ bị xóa vĩnh viễn.")}
                      </AlertDialogDescription>
                      {remove.isError && <ErrorMessage error={remove.error} />}
                      <div className="flex flex-wrap justify-end gap-2">
                        <AlertDialogCancel disabled={remove.isPending}>{t("Keep", "Giữ lại")}</AlertDialogCancel>
                        <Button variant="destructive" disabled={remove.isPending} onClick={() => remove.mutate()}>
                          {remove.isPending ? t("Deleting…", "Đang xóa…") : t("Delete project", "Xóa dự án")}
                        </Button>
                      </div>
                    </AlertDialogContent>
                  </AlertDialog>
                )}
              </div>
            )}
          </header>
          {job.status === "succeeded" ? (
            <StudioViewer key={jobId} jobId={jobId} role={job.role} onClosed={(reason) => {
              if (reason === "revoked" || reason === "not_found") setUnavailable(true);
              else if (reason === "unauthorized") void auth.hydrate();
            }} />
          ) : (
            <section className="surface p-6">
              <Status job={job} />
              <p className="hint mt-3">{t("Studio opens once reconstruction finishes.", "Studio mở được khi phiên tái tạo hoàn tất.")}</p>
              <Link to="/reconstructions/$jobId" params={{ jobId }} className="back-link mt-4 mb-0">
                {t("View case details", "Xem chi tiết phiên")} <ArrowUpRight size={16} aria-hidden="true" />
              </Link>
            </section>
          )}
        </>
      ) : (
        <Loading text={t("Loading project…", "Đang tải dự án…")} />
      )}
    </div>
  );
}
