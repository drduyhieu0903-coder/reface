import { useState, type ReactNode } from "react";
import { AlertTriangle, Download, Loader2, RefreshCw } from "lucide-react";
import { Button } from "@/shared/ui/button";
import { Label } from "@/shared/ui/label";
import { download } from "@/shared/api/client";
import { statusText } from "@/shared/i18n/vi";
import { type Job } from "@/shared/api/types";
export function PageHeader({
  title,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <header className="page-heading">
      <div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {action}
    </header>
  );
}
export function Field({
  label,
  id,
  hint,
  children,
}: {
  label: string;
  id: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <div className="field">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {hint && (
        <p id={`${id}-hint`} className="hint">
          {hint}
        </p>
      )}
    </div>
  );
}
export function ErrorMessage({
  error,
  retry,
}: {
  error: unknown;
  retry?: () => void;
}) {
  return (
    <div role="alert" className="error-box">
      <AlertTriangle size={18} />
      <div>
        <strong>Không thể hoàn thành yêu cầu</strong>
        <p>{error instanceof Error ? error.message : String(error)}</p>
        {retry && (
          <Button variant="outline" size="sm" onClick={retry}>
            <RefreshCw />
            Thử lại
          </Button>
        )}
      </div>
    </div>
  );
}
export function Loading({ text = "Đang tải dữ liệu…" }: { text?: string }) {
  return (
    <div role="status" className="loading">
      <Loader2 className="animate-spin" size={18} />
      {text}
    </div>
  );
}
export function Status({ job }: { job: Pick<Job, "status"> }) {
  return (
    <span className={`status status-${job.status}`}>
      <span />
      {statusText[job.status]}
    </span>
  );
}
export function DownloadButton({
  path,
  name,
  children,
  init,
  variant = "outline",
}: {
  path: string;
  name: string;
  children: ReactNode;
  init?: () => RequestInit;
  variant?: "outline" | "default" | "ghost";
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  return (
    <div className="download-action">
      <Button
        variant={variant}
        disabled={busy}
        onClick={async () => {
          setError(undefined);
          setBusy(true);
          try {
            await download(path, name, init?.());
          } catch (e) {
            setError(e);
          } finally {
            setBusy(false);
          }
        }}
      >
        {busy ? <Loader2 className="animate-spin" /> : <Download />}
        {children}
      </Button>
      {!!error && (
        <span role="alert" className="text-destructive text-sm">
          {error instanceof Error ? error.message : "Tải thất bại"}
        </span>
      )}
    </div>
  );
}
