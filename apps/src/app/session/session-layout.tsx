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
  if (auth.status === "checking") {
    return <main className="auth-page"><Loading text="Đang kiểm tra phiên đăng nhập…" /></main>;
  }
  if (auth.status === "error") {
    return (
      <main className="auth-page">
        <section className="surface auth-panel">
          <h1>Chưa kết nối máy chủ API</h1>
          <p className="hint mt-3">
            Không thể liên hệ dịch vụ xác thực (/api/auth/me). Vui lòng kiểm tra backend FastAPI đang chạy và đã cấu hình proxy <code>/api/*</code> trên Vercel.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button onClick={() => void auth.hydrate()}>Thử lại</Button>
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
