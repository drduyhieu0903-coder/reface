import { useSyncExternalStore } from "react";

export type Theme = "dark" | "light";

export const THEME_STORAGE_KEY = "reco.theme";

const listeners = new Set<() => void>();

export function readStoredTheme(): Theme {
  try {
    const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
    return raw === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

let currentTheme: Theme = typeof window !== "undefined" ? readStoredTheme() : "dark";

function syncHtmlTheme(theme: Theme) {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.classList.toggle("light", theme === "light");
  root.classList.toggle("dark", theme === "dark");
  root.dataset.theme = theme;
  const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  if (meta) {
    meta.content = theme === "light" ? "#F4F7FC" : "#0A1128";
  }
}

syncHtmlTheme(currentTheme);

export function getTheme(): Theme {
  return currentTheme;
}

export function setTheme(next: Theme, persist = true): void {
  const normalized: Theme = next === "light" ? "light" : "dark";
  if (persist) {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, normalized);
    } catch {
      /* ignore storage errors in private/restricted browsers */
    }
  }
  syncHtmlTheme(normalized);
  if (currentTheme === normalized) return;
  currentTheme = normalized;
  listeners.forEach((listener) => listener());
}

export function subscribeTheme(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useTheme() {
  const theme = useSyncExternalStore<Theme>(subscribeTheme, getTheme, () => "dark");
  const isDark = theme === "dark";
  const isLight = theme === "light";
  const toggleTheme = () => setTheme(theme === "dark" ? "light" : "dark");
  return { theme, isDark, isLight, setTheme, toggleTheme };
}
