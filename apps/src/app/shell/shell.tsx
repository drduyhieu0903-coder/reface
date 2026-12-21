import { Link, Outlet, useRouterState } from "@tanstack/react-router";
import { Layers3, ScanLine, Users } from "lucide-react";
import { useAuth } from "@/features/auth";
import { SidebarLayout } from "./sidebar-layout";
import { AccountMenu } from "./account-menu";
import { CommandPalette } from "./command-palette";

export function Shell() {
  const auth = useAuth();
  const path = useRouterState({ select: (state) => state.location.pathname });
  // Projects, activity and a case's detail page are one object: keep its entry lit across all three.
  const inCases = /^\/(studio|history|reconstructions)(\/|$)/.test(path);
  return (
    <SidebarLayout
      sidebar={
        <>
          <Link to="/studio" className="brand">
            <img className="brand-mark" src="/icon.svg" alt="" width={38} height={38} />
            <div>
              <strong>Reface</strong>
            </div>
          </Link>
          <nav aria-label="Điều hướng chính">
            {[
              { to: "/studio", icon: Layers3, label: "Ca bệnh" },
              { to: "/markers", icon: ScanLine, label: "Marker & bản in" },
              ...(auth.user?.role === "admin" ? [{ to: "/admin/users", icon: Users, label: "Quản lý tài khoản" }] : []),
            ].map(({ to, icon: Icon, label }) => (
              <Link to={to} key={to} className={to === "/studio" && inCases ? "nav-active" : undefined} activeProps={{ className: "nav-active" }}>
                <Icon size={19} />
                {label}
              </Link>
            ))}
          </nav>
          <div className="sidebar-footer">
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
