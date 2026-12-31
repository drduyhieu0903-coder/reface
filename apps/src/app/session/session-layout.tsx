import { useEffect, useState } from "react";
import { Outlet } from "@tanstack/react-router";
import { Button } from "@/shared/ui/button";
import { Loading } from "@/shared/components/common";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { useLocale } from "@/shared/i18n/locale";
import { appPath } from "@/shared/lib/basepath";
import { useTheme } from "@/shared/theme/theme";
import { AuthProvider, useAuth } from "@/features/auth";

/** Pathless layout `_session`: provides auth state to /login and every protected page. */
export function SessionLayout() {
  return <AuthProvider><SessionGate /></AuthProvider>;
}

function SessionGate() {
  const auth = useAuth();
  const { t } = useLocale();
  const { isDark } = useTheme();
  const [retryCount, setRetryCount] = useState(0);
  const [retrying, setRetrying] = useState(false);

  useEffect(() => {
    if (auth.status !== "error") {
      setRetryCount(0);
      setRetrying(false);
      return;
    }
    let cancelled = false;
    const attempt = async () => {
      if (cancelled || document.visibilityState === "hidden") return;
      setRetrying(true);
      setRetryCount((n) => n + 1);
      try {
        await auth.hydrate();
      } finally {
        if (!cancelled) setRetrying(false);
      }
    };
    const timer = window.setInterval(() => void attempt(), 3000);
    const onOnline = () => void attempt();
    const onVisible = () => {
      if (document.visibilityState === "visible") void attempt();
    };
    window.addEventListener("online", onOnline);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      window.removeEventListener("online", onOnline);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [auth.status, auth.hydrate]);

  if (auth.status === "checking") {
    return <main className="auth-page"><Loading text={t("Checking session…", "Đang kiểm tra phiên đăng nhập…")} /></main>;
  }
  if (auth.status === "error") {
    return (
      <main className="auth-page">
        <section className="surface auth-panel">
          <div className="mb-4 flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <img src={appPath("/brand/reco-monogram.webp")} alt="RECO" width={34} height={34} className="object-contain" />
              <span className="font-display text-lg font-extrabold tracking-wider text-foreground">RECO</span>
            </div>
            <LanguageToggle variant={isDark ? "dark" : "surface"} />
          </div>
          <h1>{t("API Server Disconnected", "Chưa kết nối máy chủ API")}</h1>
          <p className="hint mt-3">
            {t(
              "RECO backend is waking up or syncing its live tunnel. Reconnecting automatically every 3 seconds",
              "Máy chủ RECO đang khởi động hoặc đồng bộ đường truyền trực tiếp. Tự động kết nối lại mỗi 3 giây",
            )}
            {retryCount > 0 ? t(` (attempt ${retryCount})`, ` (đã thử ${retryCount} lần)`) : ""}
            {t(" — the workspace will open automatically once connected.", " — trang sẽ tự mở ngay khi kết nối thông suốt.")}
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button
              disabled={retrying}
              onClick={() => {
                setRetrying(true);
                setRetryCount((n) => n + 1);
                void auth.hydrate().finally(() => setRetrying(false));
              }}
            >
              {retrying ? t("Reconnecting…", "Đang kết nối lại…") : t("Retry now", "Thử lại ngay")}
            </Button>
            <Button variant="outline" asChild>
              <a href={appPath("/about")}>{t("About RECO", "Giới thiệu RECO")}</a>
            </Button>
          </div>
        </section>
      </main>
    );
  }
  return <Outlet />;
}
