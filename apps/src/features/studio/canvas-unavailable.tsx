import { useAuth } from "@/features/auth";
import { Button } from "@/shared/ui/button";
import { useLocale } from "@/shared/i18n/locale";

export function CanvasUnavailable() {
  const auth = useAuth();
  const { t } = useLocale();
  return (
    <section className="surface p-6">
      <h1>{t("Project not found or access denied", "Không tìm thấy dự án hoặc bạn không có quyền")}</h1>
      <p className="my-4">{t("Signed in as:", "Đang đăng nhập:")} {auth.user?.email}</p>
      <Button onClick={() => void auth.logout()}>{t("Switch account", "Đổi tài khoản")}</Button>
    </section>
  );
}
