import { cn } from "@/shared/lib/utils";
import { useLocale } from "@/shared/i18n/locale";

export function LanguageToggle({
  variant = "surface",
  className,
}: {
  variant?: "surface" | "dark";
  className?: string;
}) {
  const { locale, setLocale, t } = useLocale();
  const isDark = variant === "dark";

  return (
    <div
      role="group"
      aria-label={t("Language", "Ngôn ngữ")}
      className={cn(
        "inline-flex shrink-0 items-center rounded-full border p-0.5 text-[11px] font-semibold leading-none",
        isDark
          ? "border-slate-700/80 bg-slate-900/90 text-slate-300"
          : "border-border bg-muted/60 text-muted-foreground",
        className,
      )}
    >
      {(["en", "vi"] as const).map((code) => {
        const active = locale === code;
        return (
          <button
            key={code}
            type="button"
            aria-pressed={active}
            onClick={() => setLocale(code)}
            className={cn(
              "rounded-full px-2 py-1 uppercase transition-colors",
              active
                ? isDark
                  ? "bg-sky-500 text-white shadow-sm"
                  : "bg-primary text-primary-foreground shadow-sm"
                : isDark
                  ? "hover:text-white"
                  : "hover:text-foreground",
            )}
          >
            {code.toUpperCase()}
          </button>
        );
      })}
    </div>
  );
}
