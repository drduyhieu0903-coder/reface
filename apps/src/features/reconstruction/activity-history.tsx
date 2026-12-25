import { reconstructionKeys } from "@/features/reconstruction/keys";
import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  useReactTable,
} from "@tanstack/react-table";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpRight,
  Box,
  FolderOpen,
  Search,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { json, request } from "@/shared/api/client";
import { jobsPath, activeJob } from "@/shared/api/jobs";
import { type Job } from "@/shared/api/types";
import { CaseHeader, CaseViews } from "@/shared/components/case-views";
import { date, matchesSearch, progressPercent, projectName } from "@/shared/lib/utils";
import { Loading, ErrorMessage, Status } from "@/shared/components/common";
import { Input } from "@/shared/ui/input";
import { Button } from "@/shared/ui/button";
import {
  AlertDialog,
  AlertDialogTrigger,
  AlertDialogContent,
  AlertDialogTitle,
  AlertDialogDescription,
  AlertDialogAction,
  AlertDialogCancel,
} from "@/shared/ui/alert-dialog";
import { CreateJob } from "./create-job";
import { jobProgressText } from "./progress-text";
import { useLocale } from "@/shared/i18n/locale";

const column = createColumnHelper<Job>();
const statusFilterKeys = ["all", "active", "succeeded", "failed"] as const;
type StatusFilter = (typeof statusFilterKeys)[number];

/** Filter, search and order live in the URL so Back and shared links keep them. */
export function activitySearch(search: Record<string, unknown>): {
  status?: Exclude<StatusFilter, "all">;
  q?: string;
  sort?: "oldest";
} {
  const status = statusFilterKeys.find((value) => value !== "all" && value === search.status);
  const q = typeof search.q === "string" && search.q.trim() ? search.q.slice(0, 200) : undefined;
  return {
    status: status as Exclude<StatusFilter, "all"> | undefined,
    q,
    sort: search.sort === "oldest" ? "oldest" : undefined,
  };
}

function matchesFilter(job: Job, filter: StatusFilter) {
  if (filter === "all") return true;
  return filter === "active" ? activeJob(job) : job.status === filter;
}

/** Frontal preview when the job produced one; a folder icon otherwise. */
function JobThumb({ job }: { job: Job }) {
  const [missing, setMissing] = useState(false);
  return (
    <span className="job-thumb viewfinder" aria-hidden="true">
      {job.status === "succeeded" && !missing ? (
        <img src={`${jobsPath}/${encodeURIComponent(job.id)}/files/preview_frontal.png`} alt="" loading="lazy" onError={() => setMissing(true)} />
      ) : (
        <FolderOpen size={18} />
      )}
    </span>
  );
}

/** Progress while running; afterwards how long it took or why it failed. */
function JobOutcome({ job }: { job: Job }) {
  const { t } = useLocale();
  const text = jobProgressText(job);
  if (activeJob(job)) {
    return (
      <div className="table-progress">
        <span>{text}</span>
        {job.status === "running" && (
          <progress max={100} value={progressPercent(job.progress)} aria-label={t(`Progress ${projectName(job)}`, `Tiến độ ${projectName(job)}`)} />
        )}
      </div>
    );
  }
  return (
    <span className={job.status === "failed" ? "job-outcome is-failed" : "job-outcome"} title={text}>
      {text}
    </span>
  );
}

export function ActivityHistoryPage() {
  const { locale, t } = useLocale();
  const statusFilters = useMemo(() => ([
    ["all", t("All", "Tất cả")],
    ["active", t("Processing", "Đang xử lý")],
    ["succeeded", t("Completed", "Hoàn tất")],
    ["failed", t("Failed", "Thất bại")],
  ] as const), [t]);
  const search = useSearch({ from: "/_session/_app/history" });
  const navigate = useNavigate({ from: "/history" });
  const filter: StatusFilter = search.status ?? "all";
  const queryText = search.q ?? "";
  const oldestFirst = search.sort === "oldest";
  const client = useQueryClient();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  function updateSearch(next: Partial<ReturnType<typeof activitySearch>>) {
    void navigate({ search: (previous) => ({ ...previous, ...next }), replace: true });
  }
  const toggle = (id: string) =>
    setSelected((current) => {
      const next = new Set(current);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  const removeSelected = useMutation({
    mutationFn: async () => {
      const results = await Promise.allSettled(
        [...selected].map((id) => request(`${jobsPath}/${encodeURIComponent(id)}`, { method: "DELETE" })),
      );
      const failed = results.filter((r) => r.status === "rejected").length;
      if (failed) throw new Error(t(
        `Could not delete ${failed}/${results.length} cases (you can only delete cases you created).`,
        `Không xóa được ${failed}/${results.length} phiên (bạn chỉ xóa được phiên do mình tạo).`,
      ));
    },
    onSettled: async () => {
      setSelected(new Set());
      await client.invalidateQueries({ queryKey: reconstructionKeys.jobs });
    },
  });
  const query = useQuery({
    queryKey: reconstructionKeys.jobs,
    queryFn: () => json<{ items: Job[] }>(jobsPath),
    // Poll only while something is still moving; the refresh button covers the rest.
    refetchInterval: (q) => (q.state.data?.items.some(activeJob) ? 2500 : false),
  });
  const items = useMemo(() => query.data?.items ?? [], [query.data]);
  const counts = useMemo(
    () => Object.fromEntries(statusFilterKeys.map((value) => [value, items.filter((job) => matchesFilter(job, value)).length])),
    [items],
  );
  const rows = useMemo(() => {
    const visible = items.filter((job) =>
      matchesFilter(job, filter)
      && matchesSearch(queryText, [projectName(job), job.input_filename, job.patient_name, date(job.created_at)]),
    );
    return visible.sort((a, b) => {
      const difference = Date.parse(b.created_at) - Date.parse(a.created_at) || b.id.localeCompare(a.id);
      return oldestFirst ? -difference : difference;
    });
  }, [items, filter, queryText, oldestFirst]);
  const columns = useMemo(
    () => [
      column.display({
        id: "select",
        header: () => <span className="sr-only">{t("Select", "Chọn")}</span>,
        cell: (info) => (
          <input
            type="checkbox"
            aria-label={t(`Select ${projectName(info.row.original)}`, `Chọn ${projectName(info.row.original)}`)}
            checked={selected.has(info.row.original.id)}
            onChange={() => toggle(info.row.original.id)}
          />
        ),
      }),
      column.display({
        id: "job-name",
        header: () => t("Case", "Phiên tái tạo"),
        cell: (info) => (
          <Link
            to="/reconstructions/$jobId"
            params={{ jobId: info.row.original.id }}
            className="job-link"
          >
            <JobThumb job={info.row.original} />
            <span>
              <strong>{projectName(info.row.original)}</strong>
              <small className="job-filename">
                {info.row.original.patient_name ? `${info.row.original.patient_name} · ` : ""}
                {info.row.original.input_filename}
              </small>
            </span>
          </Link>
        ),
      }),
      column.display({
        id: "status",
        header: t("Status", "Trạng thái"),
        cell: (info) => <Status job={info.row.original} />,
      }),
      column.display({
        id: "outcome",
        header: t("Outcome", "Kết quả"),
        cell: (info) => <JobOutcome job={info.row.original} />,
      }),
      column.display({
        id: "created",
        header: () => (
          <button
            type="button"
            className="sort-button"
            aria-label={oldestFirst ? t("Created, oldest first", "Thời gian tạo, cũ nhất trước") : t("Created, newest first", "Thời gian tạo, mới nhất trước")}
            onClick={() => updateSearch({ sort: oldestFirst ? undefined : "oldest" })}
          >
            {t("Created", "Thời gian tạo")}
            {oldestFirst ? <ArrowUp size={14} aria-hidden="true" /> : <ArrowDown size={14} aria-hidden="true" />}
          </button>
        ),
        cell: (info) => (
          <span className="whitespace-nowrap">{date(info.row.original.created_at)}</span>
        ),
      }),
      column.display({
        id: "open",
        header: () => <span className="sr-only">{t("Open", "Mở")}</span>,
        cell: (info) => {
          const job = info.row.original;
          return (
            <span className="job-actions">
              {job.status === "succeeded" && (
                <Link
                  to="/studio/$jobId"
                  params={{ jobId: job.id }}
                  aria-label={t(`Open 3D model ${projectName(job)}`, `Mở mô hình 3D ${projectName(job)}`)}
                  title={t("Open 3D model", "Mở mô hình 3D")}
                  className="open-job"
                >
                  <Box size={18} aria-hidden="true" />
                </Link>
              )}
              <Link
                to="/reconstructions/$jobId"
                params={{ jobId: job.id }}
                aria-label={t(`Open ${projectName(job)}`, `Mở ${projectName(job)}`)}
                title={t("View case details", "Xem chi tiết phiên")}
                className="open-job"
              >
                <ArrowUpRight size={19} aria-hidden="true" />
              </Link>
            </span>
          );
        },
      }),
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [selected, oldestFirst, locale],
  );
  const table = useReactTable({
    data: rows,
    columns,
    getCoreRowModel: getCoreRowModel(),
  });
  return (
    <div className="studio-library">
      <CaseViews current="activity" />
      <CaseHeader jobs={query.data ? items : undefined} action={<CreateJob />} />
      <section className="surface">
        <div className="section-toolbar">
          <div className="filter-tabs" role="group" aria-label={t("Filter status", "Lọc trạng thái")}>
            {statusFilters.map(([value, label]) => (
              <button
                key={value}
                type="button"
                aria-pressed={filter === value}
                className={filter === value ? "selected" : ""}
                onClick={() => updateSearch({ status: value === "all" ? undefined : value })}
              >
                {label}
                {query.data && (
                  <span className={value === "failed" && counts[value] ? "filter-count is-failed" : "filter-count"}>
                    {counts[value]}
                  </span>
                )}
              </button>
            ))}
          </div>
          <div className="search-actions">
            <div className="search-input">
              <Search size={17} aria-hidden="true" />
              <Input
                type="search"
                aria-label={t("Search cases", "Tìm phiên tái tạo")}
                placeholder={t("Search project, patient, or file…", "Tìm tên dự án, bệnh nhân hoặc video…")}
                value={queryText}
                onChange={(e) => updateSearch({ q: e.target.value || undefined })}
              />
            </div>
            <Button
              variant="ghost"
              size="icon"
              aria-label={t("Refresh list", "Làm mới danh sách")}
              onClick={() => query.refetch()}
              disabled={query.isFetching}
            >
              <RefreshCw className={query.isFetching ? "animate-spin" : ""} />
            </Button>
          </div>
        </div>
        {query.isLoading ? (
          <Loading />
        ) : query.isError ? (
          <ErrorMessage error={query.error} retry={() => query.refetch()} />
        ) : items.length === 0 ? (
          <div className="empty-state">
            <div className="empty-symbol">
              <FolderOpen size={30} />
            </div>
            <h3>{t("No cases yet", "Chưa có phiên tái tạo")}</h3>
            <Button asChild>
              <Link to="/studio">{t("Back to cases", "Về danh sách ca bệnh")}</Link>
            </Button>
          </div>
        ) : (
          <>
            {selected.size > 0 && (
              <div className="bulk-bar" role="region" aria-label={t("Bulk actions", "Thao tác hàng loạt")}>
                <span>{t(`${selected.size} selected`, `Đã chọn ${selected.size} phiên`)}</span>
                <Button variant="ghost" size="sm" onClick={() => setSelected(new Set())}>{t("Clear", "Bỏ chọn")}</Button>
                <AlertDialog>
                  <AlertDialogTrigger asChild>
                    <Button variant="outline" size="sm" disabled={removeSelected.isPending}>
                      <Trash2 /> {t("Delete selected", "Xóa đã chọn")}
                    </Button>
                  </AlertDialogTrigger>
                  <AlertDialogContent>
                    <AlertDialogTitle className="text-xl font-semibold">{t(`Delete ${selected.size} selected cases?`, `Xóa ${selected.size} phiên đã chọn?`)}</AlertDialogTitle>
                    <AlertDialogDescription className="text-muted-foreground">
                      {t("Source files and all outputs for these cases will be deleted. This cannot be undone.", "Video và toàn bộ kết quả của các phiên này sẽ bị xóa. Thao tác không thể hoàn tác.")}
                    </AlertDialogDescription>
                    <div className="flex justify-end gap-2">
                      <AlertDialogCancel>{t("Keep", "Giữ lại")}</AlertDialogCancel>
                      <AlertDialogAction onClick={() => removeSelected.mutate()}>{t("Delete", "Xác nhận xóa")}</AlertDialogAction>
                    </div>
                  </AlertDialogContent>
                </AlertDialog>
              </div>
            )}
            {removeSelected.isError && <ErrorMessage error={removeSelected.error} />}
            <div className="table-scroll">
              <table className="jobs-table">
                <thead>
                  {table.getHeaderGroups().map((group) => (
                    <tr key={group.id}>
                      {group.headers.map((header) => (
                        <th key={header.id}>
                          {flexRender(header.column.columnDef.header, header.getContext())}
                        </th>
                      ))}
                    </tr>
                  ))}
                </thead>
                <tbody>
                  {table.getRowModel().rows.map((row) => (
                    <tr key={row.id}>
                      {row.getVisibleCells().map((cell) => (
                        <td key={cell.id}>
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {/* Phones: one card per reconstruction instead of the six-column table. */}
            <ul className="job-cards" aria-label={t("Cases", "Phiên tái tạo")}>
              {rows.map((job) => (
                <li key={job.id}>
                  <Link to="/reconstructions/$jobId" params={{ jobId: job.id }} className="job-card">
                    <span className="job-card-head">
                      <strong>{projectName(job)}</strong>
                      <Status job={job} />
                    </span>
                    {activeJob(job) ? (
                      <span className="job-card-progress">
                        <span>{jobProgressText(job)}</span>
                        {job.status === "running" && (
                          <progress max={100} value={progressPercent(job.progress)} aria-label={t(`Progress ${progressPercent(job.progress)}%`, `Tiến độ ${progressPercent(job.progress)}%`)} />
                        )}
                      </span>
                    ) : (
                      <span className={job.status === "failed" ? "job-outcome is-failed" : "job-outcome"}>{jobProgressText(job)}</span>
                    )}
                    <span className="job-card-meta">{date(job.created_at)}</span>
                  </Link>
                </li>
              ))}
            </ul>
            {rows.length === 0 && (
              <div className="empty-state compact">
                <h3>{t("No matching cases", "Không có phiên phù hợp")}</h3>
                <p>{t("Try another search term or filter.", "Thử tên khác hoặc đổi bộ lọc.")}</p>
                {(queryText || filter !== "all") && (
                  <Button variant="outline" size="sm" onClick={() => updateSearch({ q: undefined, status: undefined })}>
                    {t("Clear filters", "Xóa bộ lọc")}
                  </Button>
                )}
              </div>
            )}
            <div className="table-footer">
              <span>
                {t(`${rows.length} / ${items.length} cases`, `${rows.length} / ${items.length} phiên`)}
              </span>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
