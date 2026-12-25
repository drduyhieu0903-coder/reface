import { studioKeys } from "@/features/studio/keys";
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft } from "lucide-react";
import { ErrorMessage, Loading } from "@/shared/components/common";
import { Button } from "@/shared/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/shared/ui/dialog";
import {
  AlertDialog, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogTitle,
} from "@/shared/ui/alert-dialog";
import { ApiError, request } from "@/shared/api/client";
import { canvasVersionsPath, listCanvasVersions, restoreCanvasVersion, versionLabel } from "@/features/studio/api";
import { type CanvasRole } from "@/shared/api/types";
import { STUDIO_MESSAGES } from "@/features/collab";
import { date } from "@/shared/lib/utils";
import { tx, useLocale } from "@/shared/i18n/locale";

function restoreMessage(error: unknown) {
  if (error instanceof ApiError && error.status === 423) {
    const detail = error.detail as { by?: { name?: string } } | undefined;
    const who = detail?.by?.name || tx("Another clinician", "Người khác");
    return tx(`${who} is editing the mesh. Try again shortly.`, `${who} đang chỉnh lưới, thử lại sau.`);
  }
  return error instanceof Error ? error.message : String(error);
}

export function VersionHistory({ jobId, role, onRestored, open: openProp, onOpenChange, showTrigger = true }: {
  jobId: string; role: CanvasRole; onRestored(version: number): void;
  /** Controlled from outside, e.g. the phone action sheet; uncontrolled otherwise. */
  open?: boolean; onOpenChange?(open: boolean): void; showTrigger?: boolean;
}) {
  const { t } = useLocale();
  const [ownOpen, setOwnOpen] = useState(false);
  const open = openProp ?? ownOpen;
  const setOpen = (next: boolean) => { setOwnOpen(next); onOpenChange?.(next); };
  const [preview, setPreview] = useState<number | null>(null);
  const [target, setTarget] = useState<number | null>(null);
  const client = useQueryClient();
  const history = useQuery({
    queryKey: studioKeys.versions(jobId),
    queryFn: ({ signal }) => listCanvasVersions(jobId, signal),
    enabled: open,
  });
  const previewPage = useQuery({
    queryKey: [...studioKeys.versions(jobId), preview, "studio"],
    queryFn: async ({ signal }) =>
      (await request(`${canvasVersionsPath(jobId)}/${preview}/studio`, { signal })).text(),
    enabled: open && preview !== null,
    staleTime: Infinity,
    gcTime: 0,
    refetchOnWindowFocus: false,
  });
  const restore = useMutation({
    mutationFn: (version: number) => restoreCanvasVersion(jobId, version),
    onSuccess: ({ version }) => {
      setTarget(null);
      setPreview(null);
      setOpen(false);
      void client.invalidateQueries({ queryKey: studioKeys.versions(jobId) });
      void client.invalidateQueries({ queryKey: studioKeys.audit(jobId) });
      onRestored(version);
    },
  });

  return (
    <Dialog open={open} onOpenChange={next => {
      if (restore.isPending && !next) return;
      setOpen(next);
      if (!next) { setPreview(null); setTarget(null); }
    }}>
      {showTrigger && <DialogTrigger asChild>
        <Button variant="outline" size="sm">{t("Version history", "Lịch sử phiên bản")}</Button>
      </DialogTrigger>}
      <DialogContent className={preview !== null ? "is-preview max-w-5xl" : "max-w-3xl"}>
        <div className="grid gap-1 pr-8">
          <DialogTitle className="text-lg font-semibold">{t("Version history", "Lịch sử phiên bản")}</DialogTitle>
          <DialogDescription className="sr-only">{t("View saved versions of this canvas.", "Xem các phiên bản đã lưu của canvas.")}</DialogDescription>
        </div>
        {preview !== null ? (
          <div className="grid gap-3">
            <Button variant="ghost" size="sm" className="justify-self-start" onClick={() => setPreview(null)}>
              <ArrowLeft /> {t("All versions", "Danh sách phiên bản")}
            </Button>
            {previewPage.isError ? <ErrorMessage error={previewPage.error} retry={() => previewPage.refetch()} />
              : !previewPage.data ? <Loading text={t("Loading version…", "Đang tải phiên bản…")} /> : (
              // The page is fetched and passed as srcDoc: the server forbids framing
              // its responses (X-Frame-Options DENY), so a direct src would be blocked.
              <iframe
                key={preview}
                title={t(`Version v${preview}`, `Phiên bản v${preview}`)}
                srcDoc={previewPage.data}
                sandbox="allow-scripts allow-downloads allow-modals allow-popups"
                className="version-preview-frame min-h-72 w-full border-0 bg-viewport"
                onLoad={event => event.currentTarget.contentWindow?.postMessage(
                  { type: STUDIO_MESSAGES.MODE, role: "viewer", live: false, preview: true }, "*",
                )}
              />
            )}
          </div>
        ) : history.isError ? <ErrorMessage error={history.error} retry={() => history.refetch()} /> : !history.data ? <Loading /> : (
          <ol className="divide-y divide-border border-y border-border">
            {history.data.items.map(version => (
              <li key={version.version} className="flex flex-wrap items-center justify-between gap-3 py-3 sm:flex-nowrap">
                <div className="min-w-0 flex-1 break-words">
                  <div className="flex flex-wrap items-baseline gap-x-2 text-sm font-semibold">
                    <span className="text-muted-foreground">v{version.version}</span>
                    <span>{versionLabel(version)}</span>
                  </div>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    {date(version.created_at)} · {version.created_by_name}
                  </p>
                </div>
                <div className="flex shrink-0 flex-wrap items-center gap-1">
                  <Button variant="ghost" size="sm" aria-label={t(`Preview v${version.version}`, `Xem v${version.version}`)}
                    onClick={() => setPreview(version.version)}>{t("Preview", "Xem")}</Button>
                  {role !== "viewer" && (
                    <Button variant="outline" size="sm" aria-label={t(`Restore v${version.version}`, `Khôi phục v${version.version}`)}
                      onClick={() => { restore.reset(); setTarget(version.version); }}>{t("Restore", "Khôi phục")}</Button>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}
        <AlertDialog open={target !== null && role !== "viewer"} onOpenChange={next => {
          if (!next && !restore.isPending) setTarget(null);
        }}>
          <AlertDialogContent>
            <AlertDialogTitle className="text-lg font-semibold">{t(`Restore v${target}?`, `Khôi phục v${target}?`)}</AlertDialogTitle>
            <AlertDialogDescription className="text-sm text-muted-foreground">
              {t("The current canvas stays preserved in version history.", "Canvas hiện tại vẫn được giữ trong lịch sử.")}
            </AlertDialogDescription>
            {restore.isError && <p role="alert" className="text-sm text-destructive">{restoreMessage(restore.error)}</p>}
            <div className="flex justify-end gap-2">
              <AlertDialogCancel disabled={restore.isPending}>{t("Cancel", "Hủy")}</AlertDialogCancel>
              <Button disabled={restore.isPending} onClick={() => target !== null && restore.mutate(target)}>
                {restore.isPending ? t("Restoring…", "Đang khôi phục…") : t("Restore", "Khôi phục")}
              </Button>
            </div>
          </AlertDialogContent>
        </AlertDialog>
      </DialogContent>
    </Dialog>
  );
}
