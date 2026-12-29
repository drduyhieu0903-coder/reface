import { studioKeys } from "@/features/studio/keys";
import { useId, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Globe2, Link2, LockKeyhole, QrCode, UserMinus } from "lucide-react";
import { QRCodeSVG } from "qrcode.react";
import { ErrorMessage, Loading } from "@/shared/components/common";
import { Button } from "@/shared/ui/button";
import { Input } from "@/shared/ui/input";
import { Label } from "@/shared/ui/label";
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/shared/ui/dialog";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/shared/ui/tabs";
import { canvasesPath, type AuditEvent, type CanvasShare } from "@/features/studio/api";
import { json, request } from "@/shared/api/client";
import { roleText } from "@/shared/i18n/vi";
import { tx, useLocale } from "@/shared/i18n/locale";
import { type ShareRole } from "@/shared/api/types";
import { date } from "@/shared/lib/utils";
import { appPath } from "@/shared/lib/basepath";

const auditLabels: Record<string, string> = {
  get canvas_opened() { return tx("Opened canvas", "Mở canvas"); },
  get share_granted() { return tx("Shared access", "Chia sẻ"); },
  get share_role_changed() { return tx("Changed permission", "Đổi quyền"); },
  get share_revoked() { return tx("Revoked access", "Thu hồi quyền"); },
  get studio_saved() { return tx("Saved in Studio", "Lưu Studio"); },
  get mesh_snapshot() { return tx("Mesh snapshot", "Lưu phiên bản lưới"); },
  get version_restored() { return tx("Restored version", "Khôi phục phiên bản"); },
  get public_link_enabled() { return tx("Enabled view link", "Bật liên kết xem"); },
  get public_link_revoked() { return tx("Revoked view link", "Tắt liên kết xem"); },
};
const selectClass = "h-10 w-full min-w-0 rounded-md px-3 text-sm";
type PublicLink = { token: string | null };

export function ShareDialog({ jobId, projectTitle }: { jobId: string; projectTitle: string }) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState("shares");
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<ShareRole>("viewer");
  const [copyStatus, setCopyStatus] = useState<"idle" | "copied" | "manual">("idle");
  const emailId = useId();
  const roleId = useId();
  const path = `${canvasesPath}/${encodeURIComponent(jobId)}`;
  const client = useQueryClient();
  const linkKey = studioKeys.publicLink(jobId);
  const link = useQuery({
    queryKey: linkKey,
    queryFn: ({ signal }) => json<PublicLink>(`${path}/public-link`, { signal }),
    enabled: open,
  });
  const token = link.data?.token;
  const projectUrl = link.data && !link.isError ? new URL(
    token ? `${appPath("/view")}#${token}` : appPath(`/studio/${encodeURIComponent(jobId)}`), window.location.origin,
  ).href : undefined;
  const updateLink = useMutation({
    mutationFn: (enabled: boolean) => json<PublicLink>(`${path}/public-link`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled }),
    }),
    onMutate: () => client.cancelQueries({ queryKey: linkKey }),
    onSuccess: (data) => {
      client.setQueryData(linkKey, data);
      void client.invalidateQueries({ queryKey: studioKeys.audit(jobId) });
    },
  });
  const shares = useQuery({
    queryKey: studioKeys.shares(jobId),
    queryFn: () => json<{ items: CanvasShare[] }>(`${path}/shares`),
    enabled: open,
  });
  const audit = useQuery({
    queryKey: studioKeys.audit(jobId),
    queryFn: () => json<{ items: AuditEvent[] }>(`${path}/audit`),
    enabled: open && tab === "audit",
  });
  const change = useMutation({
    mutationFn: async (input: { email: string; role?: ShareRole }) => {
      const response = await request(`${path}/shares${input.role ? "" : "/revoke"}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input),
      });
      await response.text();
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: studioKeys.shares(jobId) });
      void client.invalidateQueries({ queryKey: studioKeys.audit(jobId) });
    },
  });

  async function copyProjectLink() {
    if (!projectUrl || updateLink.isPending) return;
    try {
      await navigator.clipboard.writeText(projectUrl);
      setCopyStatus("copied");
    } catch {
      setCopyStatus("manual");
    }
  }

  const copyLink = projectUrl && (
    <div className="min-w-0 space-y-2">
      <Button type="button" variant="outline" disabled={updateLink.isPending} onClick={copyProjectLink}>
        {copyStatus === "copied" ? <Check aria-hidden="true" /> : <Link2 aria-hidden="true" />}
        {t("Copy link", "Sao chép liên kết")}
      </Button>
      <div role="status" className="text-sm text-muted-foreground empty:sr-only">
        {copyStatus === "copied" && t("Link copied", "Đã sao chép liên kết")}
        {copyStatus === "manual" && t("Copy the link below.", "Hãy sao chép liên kết bên dưới.")}
      </div>
      {copyStatus === "manual" && <Input aria-label={t("Project link", "Liên kết dự án")} readOnly
        value={projectUrl} onFocus={(event) => event.currentTarget.select()} />}
    </div>
  );

  return (
    <Dialog open={open} onOpenChange={(value) => {
      setOpen(value);
      if (!value) setCopyStatus("idle");
    }}>
      <DialogTrigger asChild><Button variant="outline">{t("Share", "Chia sẻ")}</Button></DialogTrigger>
      <DialogContent className="max-w-xl gap-0 p-0" aria-describedby={undefined}>
        <header className="min-w-0 px-4 pb-4 pt-5 pr-12 sm:px-6 sm:pr-14">
          <DialogTitle className="line-clamp-2 [overflow-wrap:anywhere] text-xl font-semibold leading-tight" title={projectTitle}>
            {projectTitle}
          </DialogTitle>
        </header>
        <Tabs className="min-w-0 px-4 pb-5 sm:px-6" value={tab} onValueChange={(value) => {
          setTab(value);
          setCopyStatus("idle");
        }}>
          <TabsList aria-label={t("Share canvas", "Chia sẻ canvas")}>
            <TabsTrigger className="px-2 sm:px-3.5" value="shares">{t("Access", "Truy cập")}</TabsTrigger>
            <TabsTrigger className="px-2 sm:px-3.5" value="audit">{t("Activity", "Nhật ký")}</TabsTrigger>
            <TabsTrigger className="gap-1.5 px-2 sm:px-3.5" value="qr">
              <QrCode className="size-4" aria-hidden="true" /> {t("QR Code", "Mã QR")}
            </TabsTrigger>
          </TabsList>
          <TabsContent className="mt-4" value="shares">
            <form className="grid grid-cols-[minmax(0,1fr)_7rem] items-end gap-3 sm:grid-cols-[minmax(0,1fr)_8rem_7rem]"
              aria-busy={change.isPending} onSubmit={(event) => {
              event.preventDefault();
              change.mutate({ email: email.trim(), role }, { onSuccess: () => setEmail("") });
            }}>
              <div className="col-span-2 grid min-w-0 gap-1.5 sm:col-span-1">
                <Label htmlFor={emailId}>Email</Label>
                <Input className="h-10" id={emailId} type="email" required autoComplete="email" disabled={change.isPending}
                  value={email} onChange={(event) => setEmail(event.target.value)} />
              </div>
              <div className="grid min-w-0 gap-1.5">
                <Label htmlFor={roleId}>{t("Role", "Quyền")}</Label>
                <select id={roleId} className={selectClass} value={role} disabled={change.isPending}
                  onChange={(event) => setRole(event.target.value as ShareRole)}>
                  <option value="viewer">{roleText.viewer}</option><option value="editor">{roleText.editor}</option>
                </select>
              </div>
              <Button className="h-10" type="submit" disabled={change.isPending}>{t("Grant", "Cấp quyền")}</Button>
            </form>
            {change.isError && <div className="mt-3"><ErrorMessage error={change.error} /></div>}
            <section className="mt-6 border-t border-border pt-4" aria-labelledby={`${roleId}-members`}>
              <h3 id={`${roleId}-members`} className="text-sm font-semibold">{t("People with access", "Người có quyền truy cập")}</h3>
              {shares.isError ? <ErrorMessage error={shares.error} retry={() => shares.refetch()} /> : !shares.data ? <Loading /> :
              shares.data.items.length === 0 ? <p className="mt-2 text-sm text-muted-foreground">{t("Not shared with anyone yet.", "Chưa chia sẻ với ai.")}</p> : (
              <ul className="mt-2 divide-y divide-border">
                {shares.data.items.map((share) => (
                  <li key={share.email} className="grid grid-cols-[minmax(0,1fr)_7rem] items-center gap-x-3 gap-y-2 py-2.5 sm:grid-cols-[minmax(0,1fr)_8rem_7rem]">
                    <span className="col-span-2 min-w-0 [overflow-wrap:anywhere] text-sm font-medium sm:col-span-1">{share.email}</span>
                    <select aria-label={t(`Permission for ${share.email}`, `Quyền của ${share.email}`)} className={selectClass} value={share.role}
                      disabled={change.isPending} onChange={(event) => change.mutate({ email: share.email, role: event.target.value as ShareRole })}>
                      <option value="viewer">{roleText.viewer}</option><option value="editor">{roleText.editor}</option>
                    </select>
                    <Button className="h-10 text-muted-foreground hover:bg-destructive-muted hover:text-destructive"
                      variant="ghost" disabled={change.isPending} aria-label={t(`Revoke access for ${share.email}`, `Thu hồi quyền của ${share.email}`)}
                      onClick={() => change.mutate({ email: share.email })}>
                      <UserMinus aria-hidden="true" /> {t("Revoke", "Thu hồi")}
                    </Button>
                  </li>
                ))}
              </ul>
              )}
            </section>
            <section className="mt-5 border-t border-border pt-4" aria-labelledby={`${roleId}-general`}>
              <h3 id={`${roleId}-general`} className="text-sm font-semibold">{t("General access", "Quyền truy cập chung")}</h3>
              {link.isError ? <ErrorMessage error={link.error} retry={() => link.refetch()} /> : !link.data ? <Loading /> : (
                <div className="mt-3 flex items-start gap-3">
                  <span className={`mt-0.5 grid size-10 shrink-0 place-items-center rounded-full ${token ? "bg-secondary text-secondary-foreground" : "bg-muted text-muted-foreground"}`}>
                    {token ? <Globe2 size={18} aria-hidden="true" /> : <LockKeyhole size={18} aria-hidden="true" />}
                  </span>
                  <div className="min-w-0 grow space-y-2">
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
                      <select aria-label={t("General access", "Quyền truy cập chung")} className={`${selectClass} max-w-[17rem]`} value={token ? "public" : "restricted"}
                        disabled={updateLink.isPending} onChange={(event) => {
                          setCopyStatus("idle");
                          updateLink.mutate(event.target.value === "public");
                        }}>
                        <option value="restricted">{t("Restricted", "Bị hạn chế")}</option>
                        <option value="public">{t("Anyone with the link", "Ai có liên kết")}</option>
                      </select>
                      {token && <span className="text-sm font-medium text-muted-foreground">{roleText.viewer}</span>}
                    </div>
                    <p className="text-sm text-muted-foreground">
                      {token
                        ? t("Guests can view the 3D model and live updates without signing in.", "Khách xem được mô hình và các thay đổi trực tiếp mà không cần đăng nhập.")
                        : t("Only invited accounts can open this project. Enable the link to share with guests.", "Chỉ những tài khoản được cấp quyền mới mở được dự án. Bật liên kết để chia sẻ mô hình và chú thích với khách.")}
                    </p>
                    {updateLink.isPending && <p role="status" className="text-sm text-muted-foreground">{t("Updating access…", "Đang cập nhật quyền…")}</p>}
                  </div>
                </div>
              )}
              {updateLink.isError && <ErrorMessage error={updateLink.error} />}
              {projectUrl && <div className="mt-4">{copyLink}</div>}
            </section>
          </TabsContent>
          <TabsContent value="audit">
            {audit.isError ? <ErrorMessage error={audit.error} retry={() => audit.refetch()} /> : !audit.data ? <Loading /> :
              audit.data.items.length === 0 ? <p className="text-sm text-muted-foreground">{t("No activity yet.", "Chưa có thao tác nào.")}</p> : (
              <ul className="divide-y divide-border">
                {audit.data.items.map((event, index) => (
                  <li key={`${event.at}-${index}`} className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 py-3 text-sm">
                    <div className="min-w-0 [overflow-wrap:anywhere]">
                      <p className="font-medium">{auditLabels[event.action] ?? event.action}</p>
                      <p className="text-muted-foreground">{event.actor_email}</p>
                    </div>
                    <time className="text-xs tabular-nums text-muted-foreground" dateTime={event.at}>{date(event.at)}</time>
                  </li>
                ))}
              </ul>
            )}
          </TabsContent>
          <TabsContent value="qr" className="mt-4">
            {link.isError ? <ErrorMessage error={link.error} retry={() => link.refetch()} /> : !projectUrl || updateLink.isPending ? <Loading /> : (
              <div className="grid justify-items-center gap-4 border-t border-border pt-5 text-center sm:grid-cols-[auto_minmax(0,1fr)] sm:items-center sm:gap-5 sm:text-left">
                <QRCodeSVG className="h-auto max-w-full rounded-md border border-border" value={projectUrl}
                  size={176} marginSize={4} level="M" title={t("QR code to open project", "Mã QR mở dự án")} />
                <div className="min-w-0 space-y-2 sm:justify-self-start">
                  <h3 className="text-sm font-semibold">{t("Scan to open project", "Quét để mở dự án")}</h3>
                  <p className="text-sm text-muted-foreground">
                    {token
                      ? t("View only · No sign-in required", "Chỉ xem · Không cần đăng nhập")
                      : t("Sign-in required with an invited account.", "Cần đăng nhập bằng tài khoản đã được cấp quyền.")}
                  </p>
                  {copyLink}
                </div>
              </div>
            )}
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
