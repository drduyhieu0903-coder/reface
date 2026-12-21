import { useAuth } from "@/features/auth";
import { Button } from "@/shared/ui/button";

export function CanvasUnavailable() {
  const auth = useAuth();
  return (
    <section className="surface p-6">
      <h1>Không tìm thấy dự án hoặc bạn không có quyền</h1>
      <p className="my-4">Đang đăng nhập: {auth.user?.email}</p>
      <Button onClick={() => void auth.logout()}>Đổi tài khoản</Button>
    </section>
  );
}
