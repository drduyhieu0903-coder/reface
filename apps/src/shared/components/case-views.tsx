import type { ReactNode } from "react";
import { Link } from "@tanstack/react-router";
import type { Job } from "@/shared/api/types";
import { useLocale } from "@/shared/i18n/locale";

/** One object, two lenses: projects (3D library) and activity (processing table). */
export function CaseViews({ current }: { current: "projects" | "activity" }) {
  const { t } = useLocale();
  const items = [
    { to: "/studio", id: "projects", label: t("3D Projects", "Dự án 3D") },
    { to: "/history", id: "activity", label: t("Activity", "Hoạt động") },
  ] as const;
  return (
    <nav className="case-views" aria-label={t("Case views", "Chế độ xem ca bệnh")}>
      {items.map(({ to, id, label }) => (
        <Link key={id} to={to} aria-current={current === id ? "page" : undefined} className={current === id ? "is-current" : undefined}>
          {label}
        </Link>
      ))}
    </nav>
  );
}

/**
 * Both lenses share one heading, so switching tabs reads as changing the view of
 * the same cases rather than moving to another page.
 */
export function CaseHeader({ jobs, action }: { jobs?: Job[]; action?: ReactNode }) {
  const { t } = useLocale();
  return (
    <header className="studio-library-heading">
      <div>
        <h1>{t("Cases", "Ca bệnh")}</h1>
        {jobs && <CaseSummary jobs={jobs} />}
      </div>
      {action}
    </header>
  );
}

function CaseSummary({ jobs }: { jobs: Job[] }) {
  const { t } = useLocale();
  const count = (status: Job["status"]) => jobs.filter((job) => job.status === status).length;
  const completed = count("succeeded");
  const running = count("running");
  const queued = count("queued");
  const active = [
    running && t(`${running} processing`, `${running} đang tái tạo`),
    queued && t(`${queued} queued`, `${queued} đang chờ`),
  ].filter(Boolean).join(", ");
  const failed = count("failed");
  return (
    <p>
      {completed
        ? t(`${completed} completed`, `${completed} dự án đã tái tạo`)
        : t("No completed projects yet", "Chưa có dự án hoàn tất")}
      {active && ` · ${active}`}
      {failed > 0 && (
        <>
          {" · "}
          <Link to="/history" search={{ status: "failed" }} className="case-summary-failed">
            {t(`${failed} failed`, `${failed} ca thất bại`)}
          </Link>
        </>
      )}
    </p>
  );
}
