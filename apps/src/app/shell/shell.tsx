import { Link, Outlet, useRouterState } from "@tanstack/react-router";
import { Activity, Layers3, ScanLine, Users } from "lucide-react";
import { useAuth } from "@/features/auth";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { ThemeToggle } from "@/shared/components/theme-toggle";
import { useLocale } from "@/shared/i18n/locale";
import { appPath } from "@/shared/lib/basepath";
import { SidebarLayout } from "./sidebar-layout";
import { AccountMenu } from "./account-menu";
import { CommandPalette } from "./command-palette";

export function Shell() {
  const auth = useAuth();
  const { t } = useLocale();
  const path = useRouterState({ select: (state) => state.location.pathname });
  const inStudioOrCase = /^(?:\/app)?\/(studio|reconstructions)(\/|$)/.test(path);
  return (
    <SidebarLayout
      sidebar={
        <>
          <Link to="/studio" className="brand">
            <img className="brand-mark" src={appPath("/brand/reco-monogram.webp")} alt="RECO" width={44} height={44} />
            <div>
              <strong>RECO</strong>
              <span className="brand-tagline">{t("3D Clinical Platform", "Nền tảng Hội chẩn 3D")}</span>
            </div>
          </Link>
          <nav aria-label={t("Main navigation", "Điều hướng chính")}>
            {[
              { to: "/studio", icon: Layers3, label: t("3D Library & Cases", "Thư viện 3D & Ca bệnh") },
              { to: "/history", icon: Activity, label: t("Case Activity", "Tiến trình xử lý") },
              { to: "/markers", icon: ScanLine, label: t("Markers & Print", "Marker & bản in") },
              ...(auth.user?.role === "admin" ? [{ to: "/admin/users", icon: Users, label: t("Team & Accounts", "Quản lý tài khoản") }] : []),
            ].map(({ to, icon: Icon, label }) => (
              <Link
                to={to}
                key={to}
                className={to === "/studio" && inStudioOrCase ? "nav-active" : undefined}
                activeProps={{ className: "nav-active" }}
              >
                <Icon size={19} />
                {label}
              </Link>
            ))}
          </nav>

          <div className="sidebar-footer">
            <div className="mb-2.5 flex items-center justify-between gap-2 px-1">
              <ThemeToggle variant="surface" compact />
              <LanguageToggle variant="surface" />
            </div>
            <AccountMenu />
          </div>
        </>
      }
    >
      <Outlet />
      <CommandPalette admin={auth.user?.role === "admin"} />
    </SidebarLayout>
  );
}
