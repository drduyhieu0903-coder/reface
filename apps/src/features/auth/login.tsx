import { useState, type FormEvent } from "react";
import { AlertCircle, Eye, EyeOff, Loader2, X } from "lucide-react";
import { useAuth } from "@/features/auth/auth";
import { Field } from "@/shared/components/common";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { ThemeToggle } from "@/shared/components/theme-toggle";
import { useLocale } from "@/shared/i18n/locale";
import { Button } from "@/shared/ui/button";
import { Input } from "@/shared/ui/input";
import { ApiError } from "@/shared/api/client";
import { appPath } from "@/shared/lib/basepath";
import { LoginScanPanel } from "./login-scan-panel";

type LoginNotice = {
  message: string;
  field?: "email" | "password";
};

export function LoginPage() {
  const { login } = useAuth();
  const { t } = useLocale();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<LoginNotice | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const invalidInput = event.currentTarget.querySelector<HTMLInputElement>("input:invalid");
    if (invalidInput) {
      const field = invalidInput.name === "email" ? "email" : "password";
      const message = invalidInput.validity.typeMismatch
        ? t("Invalid email format.", "Email chưa đúng định dạng.")
        : field === "email"
          ? t("Please enter your email.", "Vui lòng nhập email.")
          : t("Please enter your password.", "Vui lòng nhập mật khẩu.");
      setNotice({ field, message });
      invalidInput.focus();
      return;
    }

    setBusy(true);
    setNotice(null);
    setShowPassword(false);
    try {
      await login(email.trim(), password);
    } catch (error) {
      setNotice({
        message: error instanceof ApiError && error.status === 401
          ? t("Incorrect email or password.", "Email hoặc mật khẩu không đúng.")
          : t("Please try again later.", "Vui lòng thử lại sau."),
      });
    } finally {
      setPassword("");
      setBusy(false);
    }
  }

  return (
    <main className="login-layout" id="main-content">
      <LoginScanPanel />

      <section className="login-side" aria-labelledby="login-heading">
        <div className="flex items-center justify-between gap-3">
          <div className="login-brand">
            <img src={appPath("/brand/reco-monogram.webp")} alt="" width={36} height={36} className="object-contain" />
            <div className="leading-tight">
              <span className="block font-display text-xl font-extrabold tracking-wider text-foreground">RECO</span>
              <span className="block text-[10px] font-semibold uppercase tracking-[0.14em] text-primary">
                Reconstruction &amp; Collaboration
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <ThemeToggle variant="surface" compact />
            <LanguageToggle variant="surface" />
          </div>
        </div>

        <div className="login-form-wrap">
          <h1 id="login-heading">{t("Sign in", "Đăng nhập")}</h1>
          <p className="login-promise">
            {t(
              "From Reconstruction to Collaboration — 3D surgical planning & live remote consultation.",
              "Từ Tái tạo 3D đến Hội chẩn trực tuyến — nền tảng lập kế hoạch phẫu thuật số.",
            )}
          </p>
          <div className="mt-4 flex flex-wrap gap-2" aria-hidden="true">
            {[
              { icon: appPath("/brand/reco-3d.webp"), name: "RECO 3D" },
              { icon: appPath("/brand/reco-consult.webp"), name: "RECO Consult" },
              { icon: appPath("/brand/reco-connect.webp"), name: "RECO Connect" },
            ].map((mod) => (
              <span
                key={mod.name}
                className="inline-flex items-center gap-1.5 rounded-full border border-border bg-secondary/70 px-2.5 py-1 text-[11px] font-semibold text-foreground"
              >
                <img src={mod.icon} alt="" width={15} height={15} className="size-3.5 object-contain" />
                {mod.name}
              </span>
            ))}
          </div>

          <form className="mt-8 space-y-5" noValidate onSubmit={submit}>
            <Field label="Email" id="login-email">
              <Input
                id="login-email"
                name="email"
                type="email"
                autoComplete="username"
                autoCapitalize="none"
                spellCheck={false}
                aria-invalid={notice?.field === "email" || undefined}
                aria-describedby={notice?.field === "email" ? "login-notice-message" : undefined}
                required
                value={email}
                onChange={(event) => {
                  setEmail(event.target.value);
                  setNotice(null);
                }}
                disabled={busy}
                className="min-h-11 text-base aria-[invalid=true]:border-destructive"
              />
            </Field>
            <Field label={t("Password", "Mật khẩu")} id="login-password">
              <div className="relative">
                <Input
                  id="login-password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  autoCapitalize="none"
                  spellCheck={false}
                  aria-invalid={notice?.field === "password" || undefined}
                  aria-describedby={notice?.field === "password" ? "login-notice-message" : undefined}
                  required
                  value={password}
                  onChange={(event) => {
                    setPassword(event.target.value);
                    setNotice(null);
                  }}
                  disabled={busy}
                  className="min-h-11 pe-12 text-base aria-[invalid=true]:border-destructive"
                />
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  disabled={busy}
                  aria-controls="login-password"
                  aria-label={showPassword ? t("Hide password", "Ẩn mật khẩu") : t("Show password", "Hiện mật khẩu")}
                  className="absolute inset-y-0 end-0 h-full w-11 text-muted-foreground hover:bg-transparent hover:text-foreground focus-visible:ring-inset focus-visible:ring-offset-0"
                  onClick={() => setShowPassword((visible) => !visible)}
                >
                  {showPassword ? <EyeOff aria-hidden="true" /> : <Eye aria-hidden="true" />}
                </Button>
              </div>
            </Field>

            <Button
              type="submit"
              size="lg"
              disabled={busy}
              className="w-full text-sm"
            >
              {busy && (
                <Loader2 aria-hidden="true" className="animate-spin motion-reduce:animate-none" />
              )}
              {busy ? t("Signing in…", "Đang đăng nhập…") : t("Sign in", "Đăng nhập")}
            </Button>
          </form>
        </div>

        <p className="login-help">
          {t(
            "Need an account? Your clinic administrator will create and share your login credentials.",
            "Chưa có tài khoản? Quản trị viên phòng khám sẽ tạo và gửi thông tin đăng nhập cho bạn.",
          )}
        </p>
      </section>
      <div className={notice ? "login-toast" : "sr-only"}>
        <div role="alert" aria-atomic="true" className="flex min-w-0 items-start gap-3">
          {notice && (
            <>
              <AlertCircle size={18} className="mt-0.5 shrink-0 text-destructive" aria-hidden="true" />
              <div>
                <strong className="block text-sm font-semibold">{t("Unable to sign in", "Không thể đăng nhập")}</strong>
                <p id="login-notice-message" className="mt-1 text-sm text-muted-foreground">{notice.message}</p>
              </div>
            </>
          )}
        </div>
        {notice && (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label={t("Dismiss notice", "Đóng thông báo")}
            className="-my-1 -me-1 h-11 w-11 shrink-0 text-muted-foreground"
            onClick={() => setNotice(null)}
          >
            <X aria-hidden="true" />
          </Button>
        )}
      </div>
    </main>
  );
}
