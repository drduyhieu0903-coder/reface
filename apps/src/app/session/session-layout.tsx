import { useEffect, useState } from "react";
import { Outlet } from "@tanstack/react-router";
import { Button } from "@/shared/ui/button";
import { Loading } from "@/shared/components/common";
import { AuthProvider, useAuth } from "@/features/auth";

/** Pathless layout `_session`: provides auth state to /login and every protected page. */
export function SessionLayout() {
  return <AuthProvider><SessionGate /></AuthProvider>;
}

function SessionGate() {
  const auth = useAuth();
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
    return <main className="auth-page"><Loading text="Đang kiểm tra phiên đăng nhập…" /></main>;
  }
  if (auth.status === "error") {
    return (
      <main className="auth-page">
        <section className="surface auth-panel">
          <h1>Chưa kết nối máy chủ API</h1>
          <p className="hint mt-3">
            Máy chủ đang khởi động lại hoặc đồng bộ đường truyền mới. Hệ thống đang <strong>tự động kết nối lại mỗi 4 giây</strong>{retryCount > 0 ? ` (đã thử ${retryCount} lần)` : ""} — trang sẽ tự mở ngay khi kết nối thông suốt.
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
              {retrying ? "Đang kết nối lại…" : "Thử lại ngay"}
            </Button>
            <Button variant="outline" asChild>
              <a href="/about">Xem trang giới thiệu</a>
            </Button>
          </div>
        </section>
      </main>
    );
  }
  return <Outlet />;
}
