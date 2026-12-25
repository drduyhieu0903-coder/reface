import { reconstructionKeys } from "@/features/reconstruction/keys";
import { lazy, Suspense } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "@tanstack/react-router";
import { ArrowLeft, ArrowUpRight, Ban, Trash2, FileBox } from "lucide-react";
import { json, request } from "@/shared/api/client";
import { jobsPath, activeJob } from "@/shared/api/jobs";
import { type JobDetail, type OutputFile } from "@/shared/api/types";
import { RunPanel, useRunWatch } from "./run-panel";
import { bytes, date, engineLabel, projectName } from "@/shared/lib/utils";
import { translateApiError, useLocale } from "@/shared/i18n/locale";
import {
  PageHeader,
  Loading,
  ErrorMessage,
  Status,
  DownloadButton,
} from "@/shared/components/common";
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
// three.js is heavy: load it only when a finished case opens.
const MeshViewer = lazy(() => import("@/features/viewer3d").then((m) => ({ default: m.MeshViewer })));
export function JobDetailPage() {
  const { locale, t } = useLocale();
  const { jobId } = useParams({ strict: false }) as { jobId: string };
  const navigate = useNavigate();
  const client = useQueryClient();
  const query = useQuery({
    queryKey: reconstructionKeys.job(jobId),
    queryFn: () => json<JobDetail>(`${jobsPath}/${encodeURIComponent(jobId)}`),
    refetchInterval: (q) =>
      q.state.data && activeJob(q.state.data) ? 2000 : false,
  });
  const job = query.data;
  useRunWatch(job);
  const files = useQuery({
    queryKey: reconstructionKeys.files(jobId),
    queryFn: () =>
      json<{ items: OutputFile[] }>(
        `${jobsPath}/${encodeURIComponent(jobId)}/files`,
      ),
    enabled: job?.status === "succeeded",
  });
  const remove = useMutation({
    mutationFn: () =>
      request(`${jobsPath}/${encodeURIComponent(jobId)}`, { method: "DELETE" }),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: reconstructionKeys.jobs });
      client.removeQueries({ queryKey: reconstructionKeys.job(jobId) });
      navigate({ to: "/history" });
    },
  });
  const cancel = useMutation({
    mutationFn: () =>
      request(`${jobsPath}/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
    onSuccess: async () => {
      await Promise.all([
        client.invalidateQueries({ queryKey: reconstructionKeys.job(jobId) }),
        client.invalidateQueries({ queryKey: reconstructionKeys.jobs }),
      ]);
    },
  });
  if (query.isLoading) return <Loading />;
  if (query.isError)
    return <ErrorMessage error={query.error} retry={() => query.refetch()} />;
  if (!job) return null;
  return (
    <div className="job-detail">
      <Link to="/history" className="back-link">
        <ArrowLeft size={16} />
        {t("Activity", "Hoạt động xử lý")}
      </Link>
      <PageHeader
        title={projectName(job)}
        description={t(`Created ${date(job.created_at)}`, `Tạo lúc ${date(job.created_at)}`)}
        action={
          <div className="flex flex-wrap gap-2">
            {job.can_delete && activeJob(job) && <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant="outline" disabled={cancel.isPending || remove.isPending}>
                  <Ban />
                  {t("Cancel", "Hủy xử lý")}
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogTitle className="text-xl font-semibold">{t("Cancel this case?", "Hủy xử lý phiên này?")}</AlertDialogTitle>
                <AlertDialogDescription className="text-muted-foreground">
                  {t(
                    `Processing will stop, while the case and source file ${job.input_filename} remain in your list.`,
                    `Tác vụ sẽ dừng lại nhưng phiên và video ${job.input_filename} vẫn được giữ trong danh sách.`,
                  )}
                </AlertDialogDescription>
                <div className="flex justify-end gap-2">
                  <AlertDialogCancel>{t("Keep running", "Tiếp tục xử lý")}</AlertDialogCancel>
                  <AlertDialogAction onClick={() => cancel.mutate()}>{t("Cancel", "Hủy xử lý")}</AlertDialogAction>
                </div>
              </AlertDialogContent>
            </AlertDialog>}
            {job.can_delete && <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant={activeJob(job) ? "ghost" : "outline"} className={activeJob(job) ? "text-destructive" : undefined} disabled={remove.isPending}>
                  <Trash2 />
                  {t("Delete case", "Xóa phiên")}
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogTitle className="text-xl font-semibold">
                  {activeJob(job)
                    ? t("Cancel and delete case?", "Hủy xử lý và xóa phiên?")
                    : t("Delete this case permanently?", "Xóa vĩnh viễn phiên này?")}
                </AlertDialogTitle>
                <AlertDialogDescription className="text-muted-foreground">
                  {activeJob(job)
                    ? t("Any queued or running job will stop. ", "Tác vụ đang chờ hoặc đang chạy sẽ bị dừng. ")
                    : ""}
                  {t(
                    `The source file and all outputs for ${job.input_filename} will be deleted. This cannot be undone.`,
                    `Video và toàn bộ kết quả của ${job.input_filename} sẽ bị xóa. Thao tác không thể hoàn tác.`,
                  )}
                </AlertDialogDescription>
                <div className="flex justify-end gap-2">
                  <AlertDialogCancel>{t("Keep", "Giữ lại")}</AlertDialogCancel>
                  <AlertDialogAction onClick={() => remove.mutate()}>
                    {t("Delete", "Xác nhận xóa")}
                  </AlertDialogAction>
                </div>
              </AlertDialogContent>
            </AlertDialog>}
          </div>
        }
      />
      {job.status !== "succeeded" && <dl className="case-meta">
        {job.patient_name && (
          <div><dt>{t("Patient", "Bệnh nhân")}</dt><dd>{job.patient_name}</dd></div>
        )}
        <div><dt>{t("Source", "Video nguồn")}</dt><dd>{job.input_filename}</dd></div>
        <div><dt>{t("Config", "Cấu hình")}</dt><dd className="mono">{engineLabel(job.options)}</dd></div>
        <div><dt>{t("Case ID", "Mã phiên")}</dt><dd className="mono">{job.id}</dd></div>
      </dl>}
      {remove.isError && <ErrorMessage error={remove.error} />}
      {cancel.isError && <ErrorMessage error={cancel.error} />}
      {!activeJob(job) && job.status !== "succeeded" && <div className="job-status-band">
        <Status job={job} />
        {job.finished_at && <span>{t(`Finished ${date(job.finished_at)}`, `Hoàn thành lúc ${date(job.finished_at)}`)}</span>}
      </div>}
      {activeJob(job) && <RunPanel job={job} />}
      {job.error && (
        <div className="mb-6">
          <ErrorMessage error={new Error(translateApiError(job.error.code, job.error.message, locale))} />
          <details className="technical-error">
            <summary>{t("Technical details", "Chi tiết kỹ thuật")} · {job.error.code}</summary>
            <pre>{JSON.stringify(job.error.detail, null, 2)}</pre>
          </details>
        </div>
      )}
      {job.status === "cancelled" && (
        <p className="clinical-note">
          {t("This case was cancelled; no final output is available.", "Phiên này đã bị hủy; không có kết quả hoàn chỉnh.")}
        </p>
      )}
      {job.status === "succeeded" && (
        <div className="case-layout">
          <section className="case-viewport" aria-label={t("3D Model", "Mô hình 3D")}>
            {files.isLoading ? (
              <div className="case-viewport-state"><Loading text={t("Loading model…", "Đang tải mô hình…")} /></div>
            ) : files.isError ? (
              <div className="case-viewport-state"><ErrorMessage error={files.error} retry={() => files.refetch()} /></div>
            ) : files.data?.items.length ? (
              <Suspense fallback={<div className="case-viewport-state"><Loading text={t("Opening 3D viewer…", "Đang mở trình xem 3D…")} /></div>}>
                <MeshViewer jobId={jobId} files={files.data.items} />
              </Suspense>
            ) : (
              <div className="case-viewport-state"><p>{t("No model available to display.", "Không có mô hình để hiển thị.")}</p></div>
            )}
          </section>
          <aside className="case-rail" aria-label={t("Case info", "Thông tin ca")}>
            <div className="case-rail-status">
              <Status job={job} />
              {job.finished_at && <span className="hint">{date(job.finished_at)}</span>}
            </div>
            <dl className="case-facts">
              {job.patient_name && (
                <div><dt>{t("Patient", "Bệnh nhân")}</dt><dd>{job.patient_name}</dd></div>
              )}
              <div><dt>{t("Source", "Video nguồn")}</dt><dd>{job.input_filename}</dd></div>
              <div><dt>{t("Config", "Cấu hình")}</dt><dd className="mono">{engineLabel(job.options)}</dd></div>
              <div><dt>{t("Case ID", "Mã phiên")}</dt><dd className="mono">{job.id}</dd></div>
            </dl>
            <div className="case-rail-actions">
              <DownloadButton
                path={`${jobsPath}/${jobId}/archive`}
                name={`aruco_${jobId.slice(0, 8)}.zip`}
                variant="default"
              >
                {t("Download ZIP", "Tải kết quả ZIP")}
              </DownloadButton>
              <Button asChild variant="outline">
                <Link to="/studio/$jobId" params={{ jobId }}>
                  {t("Open in 3D Studio", "Mở trong 3D Studio")} <ArrowUpRight aria-hidden="true" />
                </Link>
              </Button>
            </div>
            <div className="case-files">
              <h2>{t("Output files", "Tệp kết quả")}</h2>
              {files.isLoading ? (
                <Loading />
              ) : files.data?.items.length ? (
                <ul className="file-list">
                  {files.data.items.map((file) => (
                    <li key={file.name}>
                      <FileBox size={18} aria-hidden="true" />
                      <div>
                        <strong>{file.name}</strong>
                        <span className="mono">{bytes(file.size_bytes)}</span>
                      </div>
                      <DownloadButton
                        path={`${jobsPath}/${jobId}/files/${encodeURIComponent(file.name)}`}
                        name={file.name}
                      >
                        {t("Download", "Tải xuống")}
                      </DownloadButton>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="hint">{t("No output files.", "Không có tệp kết quả.")}</p>
              )}
            </div>
          </aside>
        </div>
      )}
      {job.status === "failed" && (
        <section className="surface case-recovery">
          <div className="viewfinder case-recovery-frame is-dashed" aria-hidden="true"><FileBox size={28} /></div>
          <div>
            <h2>{t("How to record again for best results", "Cách quay lại video để thử lần nữa")}</h2>
            <ul>
              <li>{t("Record in bright, even light; avoid backlight and harsh facial shadows.", "Quay ở nơi đủ sáng, tránh ngược sáng và bóng đổ lên mặt.")}</li>
              <li>{t("Place the marker board beside the face and keep it fully inside the frame.", "Đặt bảng marker cạnh khuôn mặt, luôn nằm trọn trong khung hình.")}</li>
              <li>{t("Move the camera slowly from left to right around the face.", "Di chuyển camera chậm, quanh mặt từ trái sang phải.")}</li>
            </ul>
            <div className="case-recovery-actions">
              <Button asChild><Link to="/studio">{t("Upload another video", "Tải video khác")}</Link></Button>
              <Button asChild variant="outline"><Link to="/markers">{t("Marker print guide", "Xem hướng dẫn in marker")}</Link></Button>
            </div>
          </div>
        </section>
      )}
      {job.status === "cancelled" && (
        <div className="surface empty-state">
          <FileBox size={30} />
          <h3>{t("No results to display", "Chưa có kết quả để hiển thị")}</h3>
          <p>{t("This case was cancelled. Upload a new video to run again.", "Phiên đã bị hủy. Tải một video mới để tạo lại.")}</p>
          <Button asChild><Link to="/studio">{t("Back to cases", "Về danh sách ca bệnh")}</Link></Button>
        </div>
      )}
    </div>
  );
}
