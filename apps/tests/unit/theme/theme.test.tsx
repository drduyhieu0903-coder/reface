import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it } from "vitest";
import { ThemeToggle } from "@/shared/components/theme-toggle";
import { setLocale } from "@/shared/i18n/locale";
import { readStoredTheme, setTheme, THEME_STORAGE_KEY } from "@/shared/theme/theme";

beforeEach(() => {
  localStorage.clear();
  setLocale("en", false);
  setTheme("dark", false);
});

it("defaults readStoredTheme to dark and persists light/dark changes", () => {
  expect(readStoredTheme()).toBe("dark");
  localStorage.setItem(THEME_STORAGE_KEY, "invalid");
  expect(readStoredTheme()).toBe("dark");

  setTheme("light");
  expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
  expect(document.documentElement.classList.contains("light")).toBe(true);
  expect(document.documentElement.classList.contains("dark")).toBe(false);
  expect(document.documentElement.dataset.theme).toBe("light");

  setTheme("dark");
  expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
  expect(document.documentElement.classList.contains("dark")).toBe(true);
  expect(document.documentElement.classList.contains("light")).toBe(false);
  expect(document.documentElement.dataset.theme).toBe("dark");
});

it("switches theme and updates aria-pressed via ThemeToggle", async () => {
  const user = userEvent.setup();
  render(<ThemeToggle />);

  const lightBtn = screen.getByRole("button", { name: "Light mode" });
  const darkBtn = screen.getByRole("button", { name: "Dark mode" });
  expect(darkBtn).toHaveAttribute("aria-pressed", "true");
  expect(lightBtn).toHaveAttribute("aria-pressed", "false");

  await user.click(lightBtn);
  expect(lightBtn).toHaveAttribute("aria-pressed", "true");
  expect(darkBtn).toHaveAttribute("aria-pressed", "false");
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");

  await user.click(darkBtn);
  expect(darkBtn).toHaveAttribute("aria-pressed", "true");
  expect(lightBtn).toHaveAttribute("aria-pressed", "false");
  expect(document.documentElement.dataset.theme).toBe("dark");
});
