import { adminKeys } from "@/features/admin/keys";
import { useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { CheckCircle2, Eye, EyeOff, UserPlus } from "lucide-react";
import { useAuth } from "@/features/auth";
import { ErrorMessage, Field, Loading, PageHeader } from "@/shared/components/common";
import { Button } from "@/shared/ui/button";
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/shared/ui/dialog";
import { Input } from "@/shared/ui/input";
import { json } from "@/shared/api/client";
import { type Role, type User } from "@/shared/api/types";
import { tx, useLocale } from "@/shared/i18n/locale";

export const roleLabels: Record<Role, string> = {
  get admin() { return tx("Admin", "Quản trị viên"); },
  get doctor() { return tx("Doctor", "Bác sĩ"); },
  get patient() { return tx("Patient", "Bệnh nhân"); },
};
const roles: Role[] = ["admin", "doctor", "patient"];
function RoleOptions() {
  useLocale();
  return roles.map((role) => <option key={role} value={role}>{roleLabels[role]}</option>);
}
function UserRoleForm({ user }: { user: User }) {
  const auth = useAuth();
  const { t } = useLocale();
  const client = useQueryClient();
  const [role, setRole] = useState(user.role);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [saved, setSaved] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setError(undefined); setSaved(false);
    try {
      await json<User>(`/api/admin/users/${encodeURIComponent(user.id)}/role`, {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ role }),
      });
      if (user.id === auth.user?.id) await auth.hydrate();
      else await client.invalidateQueries({ queryKey: adminKeys.users });
      setSaved(true);
    } catch (value) { setError(value); }
    finally { setBusy(false); }
  }
  return <form onSubmit={submit} className="role-form">
    <label className="sr-only" htmlFor={`role-${user.id}`}>{t(`Role for ${user.email}`, `Vai trò của ${user.email}`)}</label>
    <select id={`role-${user.id}`} value={role} disabled={busy} onChange={(event) => { setRole(event.target.value as Role); setSaved(false); }}><RoleOptions /></select>
    <Button size="sm" variant="outline" disabled={busy || role === user.role} type="submit">{busy ? t("Saving…", "Đang lưu…") : t("Save role", "Lưu vai trò")}</Button>
    {saved && <span role="status" className="success-note">{t("Saved", "Đã lưu")}</span>}
    {!!error && <ErrorMessage error={error} />}
  </form>;
}
function AdminUserManagement() {
  const { isEn, t } = useLocale();
  const client = useQueryClient();
  const [offset, setOffset] = useState(0);
  const limit = 50;
  const users = useQuery({ queryKey: adminKeys.usersPage(offset), queryFn: () => json<{ items: User[]; total: number; limit: number; offset: number }>(`/api/admin/users?limit=${limit}&offset=${offset}`) });
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [role, setRole] = useState<Role>("doctor");
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [created, setCreated] = useState("");
  function closeCreateDialog() {
    setOpen(false);
    setName("");
    setEmail("");
    setPassword("");
    setShowPassword(false);
    setRole("doctor");
    setError(undefined);
  }
  async function create(event: FormEvent) {
    event.preventDefault();
    const trimmedName = name.trim();
    if (!trimmedName) {
      setError(new Error(t("Please enter a user name.", "Vui lòng nhập tên tài khoản.")));
      return;
    }
    setShowPassword(false);
    setBusy(true); setError(undefined); setCreated("");
    try {
      const user = await json<User>("/api/admin/users", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: trimmedName, email: email.trim(), password, role }) });
      setCreated(t(`Created account ${user.email}.`, `Đã tạo tài khoản ${user.email}.`));
      closeCreateDialog();
      void client.invalidateQueries({ queryKey: adminKeys.users });
    } catch (value) { setError(value); }
    finally { setPassword(""); setBusy(false); }
  }
  return <>
    <Dialog open={open} onOpenChange={(nextOpen) => {
      if (busy) return;
      if (nextOpen) setOpen(true);
      else closeCreateDialog();
    }}>
      <PageHeader
        title={t("User Management", "Quản lý tài khoản")}
        action={<DialogTrigger asChild><Button disabled={busy}><UserPlus aria-hidden="true" />{t("Create account", "Tạo tài khoản")}</Button></DialogTrigger>}
      />
      <DialogContent className="max-w-md gap-0 overscroll-contain">
        <div className="pr-8">
          <DialogTitle className="text-xl font-semibold">{t("Create account", "Tạo tài khoản")}</DialogTitle>
          <DialogDescription className="hint mt-2">{t("Users can sign in immediately after their account is created.", "Người dùng có thể đăng nhập ngay sau khi tạo tài khoản.")}</DialogDescription>
        </div>
        <form className="admin-create-form" onSubmit={create}>
          <Field label={t("Name", "Tên")} id="new-name">
            <Input id="new-name" autoComplete="off" maxLength={120} required disabled={busy} value={name} onChange={(event) => setName(event.target.value)} />
          </Field>
          <Field label={t("Account email", "Email tài khoản")} id="new-email">
            <Input id="new-email" type="email" autoComplete="off" maxLength={320} required disabled={busy} value={email} onChange={(event) => setEmail(event.target.value)} />
          </Field>
          <Field label={t("Initial password", "Mật khẩu ban đầu")} id="new-password" hint={t("At least 12 characters.", "Ít nhất 12 ký tự.")}>
            <div className="admin-password">
              <Input
                id="new-password"
                type={showPassword ? "text" : "password"}
                aria-describedby="new-password-hint"
                autoComplete="new-password"
                autoCapitalize="none"
                spellCheck={false}
                minLength={12}
                maxLength={1024}
                required
                disabled={busy}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
              <button
                className="admin-password-toggle"
                type="button"
                aria-controls="new-password"
                aria-label={showPassword ? t("Hide password", "Ẩn mật khẩu") : t("Show password", "Hiện mật khẩu")}
                disabled={busy}
                onClick={() => setShowPassword((visible) => !visible)}
              >
                {showPassword ? <EyeOff size={16} absoluteStrokeWidth aria-hidden="true" /> : <Eye size={16} absoluteStrokeWidth aria-hidden="true" />}
                {showPassword ? t("Hide", "Ẩn") : t("Show", "Hiện")}
              </button>
            </div>
          </Field>
          <Field label={t("Role", "Vai trò")} id="new-role">
            <select id="new-role" disabled={busy} value={role} onChange={(event) => setRole(event.target.value as Role)}><RoleOptions /></select>
          </Field>
          {!!error && <ErrorMessage error={error} />}
          <div className="admin-create-actions">
            <DialogClose asChild><Button variant="outline" type="button" disabled={busy}>{t("Cancel", "Hủy")}</Button></DialogClose>
            <Button type="submit" disabled={busy}>{busy ? t("Creating…", "Đang tạo…") : t("Create account", "Tạo tài khoản")}</Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
    {created && <p role="status" className="success-note admin-create-feedback mb-4"><CheckCircle2 size={17} aria-hidden="true" /><span>{created}</span></p>}
    <section className="surface p-6" aria-labelledby="users-heading">
      <h2 id="users-heading">{t("Users", "Danh sách người dùng")}</h2>
      <p className="hint mt-3">{t("Changing a role revokes active sessions for that account, including your own. The last administrator cannot be demoted.", "Đổi vai trò sẽ thu hồi các phiên đăng nhập của tài khoản đó, kể cả phiên của bạn. Không thể hạ vai trò quản trị viên cuối cùng.")}</p>
      {users.isPending && <Loading />}
      {users.isError && <ErrorMessage error={users.error} retry={() => void users.refetch()} />}
      {users.data && <>
        <div className="table-scroll mt-6"><table className="users-table"><thead><tr><th>{t("Name", "Tên")}</th><th>Email</th><th>{t("Status", "Trạng thái")}</th><th>{t("Created", "Ngày tạo")}</th><th>{t("Role", "Vai trò")}</th></tr></thead><tbody>
          {users.data.items.map((user) => <tr key={user.id}><td className="user-name">{user.name || "—"}</td><td>{user.email}</td><td>{user.is_active ? t("Active", "Hoạt động") : t("Locked", "Đã khóa")}</td><td>{new Date(user.created_at).toLocaleDateString(isEn ? "en-GB" : "vi-VN")}</td><td><UserRoleForm key={`${user.id}-${user.role}`} user={user} /></td></tr>)}
        </tbody></table></div>
        {!users.data.items.length && <p className="hint mt-6">{t("No accounts on this page.", "Chưa có tài khoản trong trang này.")}</p>}
        <div className="flex flex-wrap items-center justify-between gap-3 mt-6"><span className="hint">{t(`${users.data.total} accounts · Page ${Math.floor(offset / limit) + 1}`, `${users.data.total} tài khoản · Trang ${Math.floor(offset / limit) + 1}`)}</span><div className="flex gap-3"><Button variant="outline" disabled={offset === 0 || users.isFetching} onClick={() => setOffset(Math.max(0, offset - limit))}>{t("Previous", "Trang trước")}</Button><Button variant="outline" disabled={offset + limit >= users.data.total || users.isFetching} onClick={() => setOffset(offset + limit)}>{t("Next", "Trang sau")}</Button></div></div>
      </>}
    </section>
  </>;
}
export function AdminUsersPage() {
  const { user } = useAuth();
  const { t } = useLocale();
  if (user?.role !== "admin") return <section className="empty-state" role="alert"><h1>{t("Access denied", "Không có quyền truy cập")}</h1><p>{t("Only administrators can manage accounts.", "Chỉ quản trị viên được quản lý tài khoản.")}</p><Link to="/studio">{t("Back to cases", "Quay về danh sách ca bệnh")}</Link></section>;
  return <AdminUserManagement />;
}
