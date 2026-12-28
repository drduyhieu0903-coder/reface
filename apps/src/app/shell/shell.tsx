import { Link, Outlet, useRouterState } from "@tanstack/react-router";
import { Activity, Layers3, ScanLine, Users } from "lucide-react";
import { useAuth } from "@/features/auth";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { useLocale } from "@/shared/i18n/locale";
import { SidebarLayout } from "./sidebar-layout";
import { AccountMenu } from "./account-menu";
import { CommandPalette } from "./command-palette";

export function Shell() {
  const auth = useAuth();
  const { t } = useLocale();
  const path = useRouterState({ select: (state) => state.location.pathname });
  const inStudioOrCase = /^\/(studio|reconstructions)(\/|$)/.test(path);
  return (
    <SidebarLayout
      sidebar={
        <>
          <Link to="/studio" className="brand">
            <img className="brand-mark" src="/brand/reco-monogram.webp" alt="RECO" width={44} height={44} />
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

          <div className="mt-6 hidden rounded-xl border border-sky-500/20 bg-slate-900/55 p-3 sm:block">
            <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              <img src="/brand/reco-consult.webp" alt="" width={20} height={20} className="size-5 object-contain" />
              <span>RECO Consult</span>
            </div>
            <p className="mt-1 text-[11.5px] leading-relaxed text-slate-300/85">
              {t(
                "Open any 3D case to start live multi-doctor consultation with QR invite.",
                "Mở ca 3D bất kỳ để hội chẩn trực tuyến kèm mã QR mời bác sĩ.",
              )}
            </p>
          </div>

          <div className="sidebar-footer">
            <div className="mb-2.5 flex items-center justify-between px-1">
              <span className="text-[11px] font-medium text-slate-400">{t("Language", "Ngôn ngữ")}</span>
              <LanguageToggle variant="dark" />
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
