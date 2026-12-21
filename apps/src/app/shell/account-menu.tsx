import { useState } from "react";
import { ChevronsUpDown, LogOut } from "lucide-react";
import { ErrorMessage } from "@/shared/components/common";
import { useAuth } from "@/features/auth";
import { roleLabels } from "@/features/admin";

function initials(name: string | null | undefined, email: string | undefined) {
  const source = name?.trim() || email?.split("@")[0] || "";
  const parts = source.split(/[\s._-]+/).filter(Boolean);
  const letters = parts.length > 1 ? parts[0][0] + parts.at(-1)![0] : source.slice(0, 2);
  return letters.toUpperCase() || "?";
}

export function AccountMenu() {
  const auth = useAuth();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  async function logout() {
    setBusy(true);
    setError(undefined);
    try {
      await auth.logout();
    } catch (value) {
      setError(value);
    } finally {
      setBusy(false);
    }
  }
  const user = auth.user;
  const role = user && roleLabels[user.role];
  return (
    <details className="account-menu">
      <summary aria-label="Tài khoản">
        <span className="account-avatar" aria-hidden="true">{initials(user?.name, user?.email)}</span>
        <span className="account-text">
          <b className="account-email" title={user?.email}>{user?.email}</b>
          <span className="account-role">{role}</span>
        </span>
        <ChevronsUpDown size={16} aria-hidden="true" className="account-chevron" />
      </summary>
      <div className="account-dropdown">
        <div className="account-dropdown-head">
          {user?.name && <strong>{user.name}</strong>}
          <span>{user?.email}</span>
        </div>
        <button type="button" className="account-action" disabled={busy} onClick={logout}>
          <LogOut size={16} aria-hidden="true" />
          {busy ? "Đang đăng xuất…" : "Đăng xuất"}
        </button>
        {!!error && <ErrorMessage error={error} />}
      </div>
    </details>
  );
}
