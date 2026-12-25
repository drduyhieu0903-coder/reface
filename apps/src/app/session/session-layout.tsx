import { useEffect, useState } from "react";
import { Outlet } from "@tanstack/react-router";
import { Button } from "@/shared/ui/button";
import { Loading } from "@/shared/components/common";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { useLocale } from "@/shared/i18n/locale";
import { AuthProvider, useAuth } from "@/features/auth";

/** Pathless layout `_session`: provides auth state to /login and every protected page. */
export function SessionLayout() {
  return <AuthProvider><SessionGate /></AuthProvider>;
}

function SessionGate() {
  const auth = useAuth();
  const { t } = useLocale();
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
    const timer = window.setInterval(() => void attempt(), 4000);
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
          <div className="flex items-start justify-between gap-3">
            <h1>{t("API Server Disconnected", "Chưa kết nối máy chủ API")}</h1>
            <LanguageToggle />
          </div>
          <p className="hint mt-3">
            {t(
              "Server is restarting or syncing its tunnel. Reconnecting automatically every 4 seconds",
              "Máy chủ đang khởi động lại hoặc đồng bộ đường truyền mới. Hệ thống đang tự động kết nối lại mỗi 4 giây",
            )}
            {retryCount > 0 ? t(` (attempt ${retryCount})`, ` (đã thử ${retryCount} lần)`) : ""}
            {t(" — the page will open automatically once connected.", " — trang sẽ tự mở ngay khi kết nối thông suốt.")}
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
              <a href="/about">{t("About Reface", "Xem trang giới thiệu")}</a>
            </Button>
          </div>
        </section>
      </main>
    );
  }
  return <Outlet />;
}
