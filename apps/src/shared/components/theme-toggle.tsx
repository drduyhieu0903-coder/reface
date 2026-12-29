import { Moon, Sun } from "lucide-react";
import { useLocale } from "@/shared/i18n/locale";
import { cn } from "@/shared/lib/utils";
import { useTheme } from "@/shared/theme/theme";

export function ThemeToggle({
  variant = "surface",
  compact = false,
  className,
}: {
  variant?: "surface" | "dark";
  compact?: boolean;
  className?: string;
}) {
  const { theme, setTheme } = useTheme();
  const { t } = useLocale();
  const isDarkVariant = variant === "dark";

  return (
    <div
      role="group"
      aria-label={t("Theme", "Giao diện")}
      className={cn(
        "inline-flex shrink-0 items-center rounded-full border p-0.5 text-[11px] font-semibold leading-none",
        isDarkVariant
          ? "border-slate-700/80 bg-slate-900/90 text-slate-300"
          : "border-border bg-muted/60 text-muted-foreground",
        className,
      )}
    >
      {(
        [
          { value: "light" as const, icon: Sun, label: t("Light", "Sáng"), title: t("Light mode", "Chế độ sáng") },
          { value: "dark" as const, icon: Moon, label: t("Dark", "Tối"), title: t("Dark mode", "Chế độ tối") },
        ]
      ).map(({ value, icon: Icon, label, title }) => {
        const active = theme === value;
        return (
          <button
            key={value}
            type="button"
            title={title}
            aria-label={title}
            aria-pressed={active}
            onClick={() => setTheme(value)}
            className={cn(
              "inline-flex items-center gap-1 rounded-full transition-colors",
              compact ? "p-1.5" : "px-2 py-1",
              active
                ? isDarkVariant
                  ? "bg-sky-500 text-white shadow-sm"
                  : "bg-primary text-primary-foreground shadow-sm"
                : isDarkVariant
                  ? "hover:text-white"
                  : "hover:text-foreground",
            )}
          >
            <Icon className="size-3.5" aria-hidden="true" />
            {!compact && <span>{label}</span>}
          </button>
        );
      })}
    </div>
  );
}
