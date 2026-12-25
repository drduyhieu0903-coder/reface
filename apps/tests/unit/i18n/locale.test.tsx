import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { readStoredLocale, setLocale } from "@/shared/i18n/locale";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { CaseHeader, CaseViews } from "@/shared/components/case-views";
import { LoginPage } from "@/features/auth/login";

vi.mock("@tanstack/react-router", () => ({
  Link: ({ children, to, ...props }: { children: React.ReactNode; to: string; [k: string]: unknown }) => (
    <a href={to} {...props}>{children}</a>
  ),
}));

vi.mock("@/features/auth/auth", () => ({
  useAuth: () => ({
    status: "anonymous",
    user: null,
    expiresAt: null,
    version: 0,
    login: vi.fn(),
    logout: vi.fn(),
    hydrate: vi.fn(),
  }),
}));

beforeEach(() => {
  localStorage.clear();
  setLocale("en", false);
});

it("defaults readStoredLocale to English when storage is empty or unrecognized", () => {
  expect(readStoredLocale()).toBe("en");
  localStorage.setItem("reface.lang", "fr");
  expect(readStoredLocale()).toBe("en");
  localStorage.setItem("reface.lang", "vi");
  expect(readStoredLocale()).toBe("vi");
});

it("renders LoginPage in English by default and switches live via EN/VI toggle", async () => {
  const user = userEvent.setup();
  render(<LoginPage />);

  expect(screen.getByRole("heading", { name: "Sign in" })).toBeInTheDocument();
  expect(document.documentElement.lang).toBe("en");

  await user.click(screen.getByRole("button", { name: "VI" }));
  expect(screen.getByRole("heading", { name: "Đăng nhập" })).toBeInTheDocument();
  expect(document.documentElement.lang).toBe("vi");
  expect(localStorage.getItem("reface.lang")).toBe("vi");

  await user.click(screen.getByRole("button", { name: "EN" }));
  expect(screen.getByRole("heading", { name: "Sign in" })).toBeInTheDocument();
  expect(document.documentElement.lang).toBe("en");
  expect(localStorage.getItem("reface.lang")).toBe("en");
});

it("renders CaseHeader and CaseViews in English and toggles cleanly with LanguageToggle", async () => {
  const user = userEvent.setup();
  render(
    <div>
      <LanguageToggle />
      <CaseHeader />
      <CaseViews current="projects" />
    </div>,
  );

  expect(screen.getByRole("heading", { name: "Cases" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "3D Projects" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Activity" })).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "VI" }));
  expect(screen.getByRole("heading", { name: "Ca bệnh" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Dự án 3D" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Hoạt động" })).toBeInTheDocument();
});
