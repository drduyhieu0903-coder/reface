import type { ReactNode } from "react";
import { Link } from "@tanstack/react-router";
import type { Job } from "@/shared/api/types";

/** One object, two lenses: projects (3D library) and activity (processing table). */
export function CaseViews({ current }: { current: "projects" | "activity" }) {
  const items = [
    { to: "/studio", id: "projects", label: "Dự án 3D" },
    { to: "/history", id: "activity", label: "Hoạt động" },
  ] as const;
  return (
    <nav className="case-views" aria-label="Chế độ xem ca bệnh">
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
  return (
    <header className="studio-library-heading">
      <div>
        <h1>Ca bệnh</h1>
        {jobs && <CaseSummary jobs={jobs} />}
      </div>
      {action}
    </header>
  );
}

function CaseSummary({ jobs }: { jobs: Job[] }) {
  const count = (status: Job["status"]) => jobs.filter((job) => job.status === status).length;
  const completed = count("succeeded");
  const active = [
    count("running") && `${count("running")} đang tái tạo`,
    count("queued") && `${count("queued")} đang chờ`,
  ].filter(Boolean).join(", ");
  const failed = count("failed");
  return (
    <p>
      {completed ? `${completed} dự án đã tái tạo` : "Chưa có dự án hoàn tất"}
      {active && ` · ${active}`}
      {failed > 0 && (
        <>
          {" · "}
          <Link to="/history" search={{ status: "failed" }} className="case-summary-failed">
            {failed} ca thất bại
          </Link>
        </>
      )}
    </p>
  );
}
