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
          <h1>Không thể kiểm tra phiên</h1>
          <p className="hint mt-3">Không thể liên hệ máy chủ. Vui lòng thử lại sau.</p>
          <Button className="mt-6" onClick={() => void auth.hydrate()}>Thử lại</Button>
        </section>
      </main>
    );
  }
  return <Outlet />;
}
