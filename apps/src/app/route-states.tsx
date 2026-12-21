import { useEffect } from "react";
import { Link } from "@tanstack/react-router";
import { Button } from "@/shared/ui/button";

export function NotFoundPage() {
  return (
    <section className="empty-state">
      <h1>Không tìm thấy trang</h1>
      <p>Địa chỉ này không tồn tại hoặc đã được chuyển đi.</p>
      <Button asChild><Link to="/studio">Quay về danh sách ca bệnh</Link></Button>
    </section>
  );
}

export function RouteError({ error, reset }: { error: unknown; reset: () => void }) {
  // The raw message is for developers; users get Vietnamese copy.
  useEffect(() => { console.error(error); }, [error]);
  return (
    <section className="empty-state" role="alert">
      <h1>Không thể mở trang</h1>
      <p>Trang gặp sự cố khi hiển thị dữ liệu. Bạn có thể thử lại hoặc quay về danh sách ca bệnh.</p>
      <div className="flex flex-wrap justify-center gap-2">
        <Button onClick={reset}>Thử lại</Button>
        <Button asChild variant="outline"><Link to="/studio">Quay về danh sách ca bệnh</Link></Button>
      </div>
    </section>
  );
}
