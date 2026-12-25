import { useEffect } from "react";
import { Link } from "@tanstack/react-router";
import { Button } from "@/shared/ui/button";
import { useLocale } from "@/shared/i18n/locale";

export function NotFoundPage() {
  const { t } = useLocale();
  return (
    <section className="empty-state">
      <h1>{t("Page not found", "Không tìm thấy trang")}</h1>
      <p>{t("This address does not exist or has moved.", "Địa chỉ này không tồn tại hoặc đã được chuyển đi.")}</p>
      <Button asChild><Link to="/studio">{t("Back to cases", "Quay về danh sách ca bệnh")}</Link></Button>
    </section>
  );
}

export function RouteError({ error, reset }: { error: unknown; reset: () => void }) {
  const { t } = useLocale();
  // The raw message is for developers; users get localized copy.
  useEffect(() => { console.error(error); }, [error]);
  return (
    <section className="empty-state" role="alert">
      <h1>{t("Unable to load page", "Không thể mở trang")}</h1>
      <p>{t("Something went wrong while displaying this page. Retry or return to cases.", "Trang gặp sự cố khi hiển thị dữ liệu. Bạn có thể thử lại hoặc quay về danh sách ca bệnh.")}</p>
      <div className="flex flex-wrap justify-center gap-2">
        <Button onClick={reset}>{t("Retry", "Thử lại")}</Button>
        <Button asChild variant="outline"><Link to="/studio">{t("Back to cases", "Quay về danh sách ca bệnh")}</Link></Button>
      </div>
    </section>
  );
}
