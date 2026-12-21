import { reconstructionKeys } from "@/features/reconstruction";
import { studioKeys } from "@/features/studio/keys";
import { useCallback, useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "@tanstack/react-router";
import * as Select from "@radix-ui/react-select";
import { Activity, ArrowLeft, ArrowUpRight, Box, Check, ChevronDown, CircleAlert, CircleCheck, CircleMinus, Clock, FolderOpen, LayoutGrid, List, Search, Trash2, X } from "lucide-react";
import { ErrorMessage, Loading, PageHeader, Status } from "@/shared/components/common";
import { CaseHeader, CaseViews } from "@/shared/components/case-views";
import { CreateJob, jobProgressText } from "@/features/reconstruction";
import { useAuth } from "@/features/auth";
import { CanvasUnavailable } from "@/features/studio/canvas-unavailable";
import { ShareDialog } from "@/features/studio/share-dialog";
import { StudioViewer } from "@/features/studio/studio-viewer";
import { Button } from "@/shared/ui/button";
import { AlertDialog, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogTitle, AlertDialogTrigger } from "@/shared/ui/alert-dialog";
import { Input } from "@/shared/ui/input";
import { activeJob, jobsPath } from "@/shared/api/jobs";
import { ApiError, json, request } from "@/shared/api/client";
import { canvasesPath, type CanvasInfo, type SharedCanvas } from "@/features/studio/api";
import { roleText } from "@/shared/i18n/vi";
import { type Job } from "@/shared/api/types";
import { date, progressFraction, progressPercent, projectName, searchText } from "@/shared/lib/utils";

const projectCollator = new Intl.Collator("vi-VN", { numeric: true });
const viewPreference = "aruco.studio.view";
const orderPreference = "aruco.studio.order";
type ProjectView = "grid" | "list";
const projectOrders = [
  { value: "newest", label: "Mới nhất" },
  { value: "oldest", label: "Cũ nhất" },
  { value: "name", label: "Tên A–Z" },
];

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
  return projectOrders.find(({ value }) => value === stored)?.value ?? "newest";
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
      <CaseViews current="projects" />
      <CaseHeader
        jobs={showProjects ? items : undefined}
        action={showProjects && (
          <div className="flex flex-wrap items-center gap-2">
            <CreateJob
              initialMode="meshes"
              triggerLabel="Tải file 3D"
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
          : <Loading text="Đang tải danh sách mô hình…" />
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
                  {completed.length ? "Tái tạo từ video" : "Tạo dự án đầu tiên"}
                </h2>
                <p className="hint mt-1">Tải video quay khuôn mặt từ nhiều góc, có marker ArUco.</p>
              </div>
              {completed.length > 0 && (
                <Button variant="outline" onClick={() => setEditingUpload(false)}>Xem dự án</Button>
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
                <progress aria-label={`Tiến độ ${title}`} max={1} value={progressFraction(job.progress)} />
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
          aria-label={`Ẩn thông báo ${title}`}
          onClick={() => onDismiss(job.id)}
        >
          <X aria-hidden="true" />
        </Button>
      )}
    </li>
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
  const [search, setSearch] = useState("");
  const [order, setOrder] = useState(preferredOrder);
  const [view, setView] = useState(preferredView);
  const searchInput = useRef<HTMLInputElement>(null);
  const query = searchText(search.trim());
  const terms = query.split(/\s+/).filter(Boolean);
  const matchesJob = (job: Job) => {
    if (!terms.length) return true;
    const text = searchText([
      projectName(job), job.input_filename, job.id, date(job.created_at),
    ].join(" "));
    return terms.every((term) => text.includes(term));
  };
  const visible = projects.filter(matchesJob);
  // Cases still in the pipeline stay first whatever the sort order.
  const visiblePending = pending.filter(matchesJob);
  const total = visible.length + visiblePending.length;
  const visibleShared = shared.filter((canvas) => {
    const text = searchText(`${projectName(canvas)} ${canvas.owner_name}`);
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
    setOrder(value);
    rememberStudioPreference(orderPreference, value);
  }

  return (
    <>
      <div className="studio-gallery-toolbar">
        <div className="search-input studio-gallery-search">
          <Search size={17} aria-hidden="true" />
          <Input
            ref={searchInput}
            type="search"
            aria-label="Tìm dự án"
            placeholder="Tìm dự án…"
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
            {query && `${total + visibleShared.length} kết quả`}
          </span>
          {search && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="studio-gallery-clear"
              aria-label="Xóa nội dung tìm kiếm"
              onClick={clearSearch}
            >
              <X aria-hidden="true" />
            </Button>
          )}
        </div>
        <div className="studio-gallery-controls">
          <Select.Root value={order} onValueChange={changeOrder}>
            <Select.Trigger asChild>
              <Button variant="outline" className="studio-sort-trigger" aria-label="Sắp xếp dự án">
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
          <div className="studio-view-controls" role="group" aria-label="Kiểu hiển thị">
            <button type="button" aria-label="Dạng lưới" title="Dạng lưới" aria-pressed={view === "grid"} onClick={() => changeView("grid")}>
              <LayoutGrid size={17} aria-hidden="true" />
            </button>
            <button type="button" aria-label="Dạng danh sách" title="Dạng danh sách" aria-pressed={view === "list"} onClick={() => changeView("list")}>
              <List size={18} aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
      {view === "list" && total > 0 && (
        <div className="studio-project-columns" aria-hidden="true">
          <span>Dự án</span><span>Ngày tạo</span>
        </div>
      )}
      {total ? (
        <ul className={view === "grid" ? "studio-project-grid" : "studio-project-list"} aria-label="Dự án">
          {visiblePending.map((job) => (
            <StudioPendingCard key={job.id} job={job} onDismiss={onDismiss} focus={focusJobId === job.id} onFocused={onFocused} />
          ))}
          {visible.map((job) => (
            <li key={job.id}>
              <StudioProjectCard id={job.id} title={projectName(job)} createdAt={job.created_at} previewSrc={`${jobsPath}/${encodeURIComponent(job.id)}/files/preview_frontal.png`} />
            </li>
          ))}
        </ul>
      ) : visibleShared.length === 0 ? (
        <div className="surface studio-gallery-empty">
          <div>
            <h2>Không tìm thấy dự án</h2>
            <p>Thử tìm theo tên, ngày tạo hoặc tên video.</p>
          </div>
          <Button variant="outline" size="sm" onClick={clearSearch}>
            Xóa tìm kiếm
          </Button>
        </div>
      ) : null}
      {shared.length > 0 && (
        <section aria-label="Được chia sẻ với tôi" className="mt-6">
          <h2 className="mb-4">Được chia sẻ với tôi</h2>
          <ul className={view === "grid" ? "studio-project-grid" : "studio-project-list"}>
            {visibleShared.map((canvas) => (
              <li key={canvas.id}>
                <StudioProjectCard id={canvas.id} title={projectName(canvas)} createdAt={canvas.created_at}
                  previewSrc={`${canvasesPath}/${encodeURIComponent(canvas.id)}/preview`}
                  meta={`${canvas.owner_name} · ${roleText[canvas.role]}`} />
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

function StudioProjectCard({ id, title, createdAt, previewSrc, meta }: { id: string; title: string; createdAt: string; previewSrc: string; meta?: string }) {
  const [previewState, setPreviewState] = useState<"loading" | "ready" | "missing">("loading");
  const label = title;
  const dateId = `studio-project-date-${id}`;
  const missingPreviewId = `studio-project-preview-${id}`;

  return (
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
            <span id={missingPreviewId}>Chưa có ảnh xem trước</span>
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
        <h2 id={`studio-project-${id}`} title={label}>{label}</h2>
        {meta && <p className="hint">{meta}</p>}
        <time id={dateId} dateTime={createdAt}>
          {date(createdAt)}
        </time>
      </div>
    </Link>
  );
}

export function StudioProjectPage() {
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
        Tất cả dự án
      </Link>
      {unavailable ? <CanvasUnavailable /> : project.isError ? (
        project.error instanceof ApiError && project.error.status === 404
          ? <CanvasUnavailable />
          : <ErrorMessage error={project.error} retry={() => project.refetch()} />
      ) : job ? (
        <>
          <PageHeader title={title} action={job.role === "owner" && (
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
                    <Button variant="outline" aria-label="Xóa dự án" title="Xóa dự án"
                      className="text-destructive hover:bg-destructive-muted hover:text-destructive max-sm:w-10 max-sm:px-0">
                      <Trash2 aria-hidden="true" /> <span className="hidden sm:inline">Xóa dự án</span>
                    </Button>
                  </AlertDialogTrigger>
                  <AlertDialogContent>
                    <AlertDialogTitle className="text-xl font-semibold">Xóa dự án?</AlertDialogTitle>
                    <AlertDialogDescription className="break-words text-sm text-muted-foreground">
                      Mô hình, video nguồn còn lưu, ghi chú, lịch sử phiên bản và các liên kết chia sẻ của <strong>{title}</strong> sẽ bị xóa vĩnh viễn.
                    </AlertDialogDescription>
                    {remove.isError && <ErrorMessage error={remove.error} />}
                    <div className="flex flex-wrap justify-end gap-2">
                      <AlertDialogCancel disabled={remove.isPending}>Giữ lại</AlertDialogCancel>
                      <Button variant="destructive" disabled={remove.isPending} onClick={() => remove.mutate()}>
                        {remove.isPending ? "Đang xóa…" : "Xóa dự án"}
                      </Button>
                    </div>
                  </AlertDialogContent>
                </AlertDialog>
              )}
            </div>
          )} />
          {job.status === "succeeded" ? (
            <StudioViewer key={jobId} jobId={jobId} role={job.role} onClosed={(reason) => {
              if (reason === "revoked" || reason === "not_found") setUnavailable(true);
              else if (reason === "unauthorized") void auth.hydrate();
            }} />
          ) : (
            <section className="surface p-6">
              <Status job={job} />
              <p className="hint mt-3">Studio mở được khi phiên tái tạo hoàn tất.</p>
              <Link to="/reconstructions/$jobId" params={{ jobId }} className="back-link mt-4 mb-0">
                Xem chi tiết phiên <ArrowUpRight size={16} aria-hidden="true" />
              </Link>
            </section>
          )}
        </>
      ) : (
        <Loading text="Đang tải dự án…" />
      )}
    </div>
  );
}
