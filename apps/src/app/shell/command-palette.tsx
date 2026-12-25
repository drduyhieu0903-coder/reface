import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { Search } from "lucide-react";
import { reconstructionKeys } from "@/features/reconstruction/keys";
import { json } from "@/shared/api/client";
import { jobsPath } from "@/shared/api/jobs";
import { type Job } from "@/shared/api/types";
import { projectName } from "@/shared/lib/utils";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/shared/ui/dialog";
import { useLocale } from "@/shared/i18n/locale";

type Entry = { id: string; label: string; hint?: string; go: () => void };

function fold(value: string) {
  return value.toLocaleLowerCase("vi-VN").normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/g, "d");
}

/** Ctrl/Cmd+K: jump to a page or a case without touching the mouse. */
export function CommandPalette({ admin }: { admin: boolean }) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [active, setActive] = useState(0);
  const navigate = useNavigate();
  const jobs = useQuery({
    queryKey: reconstructionKeys.jobs,
    queryFn: () => json<{ items: Job[] }>(jobsPath),
    enabled: open,
  });
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setOpen((value) => !value);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const entries = useMemo<Entry[]>(() => {
    const close = () => { setOpen(false); setText(""); setActive(0); };
    const to = (path: string) => () => { close(); void navigate({ to: path }); };
    const pageHint = t("Page", "Trang");
    const pages: Entry[] = [
      { id: "p-cases", label: t("Cases", "Ca bệnh"), hint: pageHint, go: to("/studio") },
      { id: "p-activity", label: t("Activity", "Hoạt động xử lý"), hint: pageHint, go: to("/history") },
      { id: "p-markers", label: t("Markers & Print", "Marker & bản in"), hint: pageHint, go: to("/markers") },
      ...(admin ? [{ id: "p-admin", label: t("Users", "Quản lý tài khoản"), hint: pageHint, go: to("/admin/users") }] : []),
    ];
    const cases: Entry[] = (jobs.data?.items ?? []).map((job) => ({
      id: job.id,
      label: projectName(job),
      hint: job.patient_name || job.input_filename,
      go: () => { close(); void navigate({ to: "/reconstructions/$jobId", params: { jobId: job.id } }); },
    }));
    const query = fold(text.trim());
    return [...pages, ...cases]
      .filter((entry) => !query || fold(`${entry.label} ${entry.hint ?? ""}`).includes(query))
      .slice(0, 8);
  }, [admin, jobs.data, navigate, text, t]);
  return (
    <Dialog open={open} onOpenChange={(value) => { setOpen(value); if (!value) { setText(""); setActive(0); } }}>
      <DialogContent className="command-palette max-w-xl" aria-describedby="command-palette-hint">
        <DialogTitle className="sr-only">{t("Quick search", "Tìm nhanh")}</DialogTitle>
        <DialogDescription id="command-palette-hint" className="sr-only">
          {t("Type to filter pages or cases, use arrow keys to select, Enter to open.", "Gõ để lọc trang hoặc ca bệnh, dùng mũi tên để chọn, Enter để mở.")}
        </DialogDescription>
        <div className="command-input">
          <Search size={17} aria-hidden="true" />
          <input
            autoFocus
            role="combobox"
            aria-expanded="true"
            aria-controls="command-list"
            aria-activedescendant={entries[active] ? `cmd-${entries[active].id}` : undefined}
            aria-label={t("Search pages or cases", "Tìm trang hoặc ca bệnh")}
            placeholder={t("Jump to page or case…", "Tìm trang hoặc ca bệnh…")}
            value={text}
            onChange={(event) => { setText(event.target.value); setActive(0); }}
            onKeyDown={(event) => {
              if (event.key === "ArrowDown") { event.preventDefault(); setActive((i) => Math.min(entries.length - 1, i + 1)); }
              if (event.key === "ArrowUp") { event.preventDefault(); setActive((i) => Math.max(0, i - 1)); }
              if (event.key === "Enter") { event.preventDefault(); entries[active]?.go(); }
            }}
          />
        </div>
        <ul id="command-list" role="listbox" aria-label={t("Results", "Kết quả")}>
          {entries.map((entry, index) => (
            <li
              key={entry.id}
              id={`cmd-${entry.id}`}
              role="option"
              aria-selected={index === active}
              className={index === active ? "is-active" : undefined}
              onMouseEnter={() => setActive(index)}
              onClick={entry.go}
            >
              <span>{entry.label}</span>
              {entry.hint && <small className="mono">{entry.hint}</small>}
            </li>
          ))}
          {entries.length === 0 && <li role="presentation" className="command-empty">{t("No matching results.", "Không có kết quả phù hợp.")}</li>}
        </ul>
      </DialogContent>
    </Dialog>
  );
}
