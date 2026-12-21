import { describe, it, expect, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { AuthProvider, useAuth } from "@/features/auth/auth";
import { LoginPage } from "@/features/auth/login";
import { AdminUsersPage } from "@/features/admin/admin-users";
import { request } from "@/shared/api/client";
import { type Role } from "@/shared/api/types";
vi.mock("@tanstack/react-router", () => ({ Link: ({ children }: { children: ReactNode }) => <a>{children}</a> }));
const user = { id: "fixture-admin", email: "admin@fixture.invalid", name: null, role: "admin" as Role, is_active: true, created_at: "2026-01-01T00:00:00Z" };
const session = (role: Role = "admin", id = user.id) => ({ user: { ...user, id, role }, csrf_token: "fixture-csrf", expires_at: new Date(Date.now() + 3600000).toISOString() });
function Probe({ children }: { children?: ReactNode }) {
  const auth = useAuth();
  return <><span data-testid="status">{auth.status}</span><span data-testid="identity">{auth.user?.id}:{auth.user?.role}:{auth.version}</span><button onClick={() => void auth.logout()}>Logout fixture</button><button onClick={() => void auth.hydrate()}>Hydrate fixture</button>{auth.status === "anonymous" ? <LoginPage /> : auth.status === "authenticated" ? children : null}</>;
}
function mount(children?: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  const view = render(<QueryClientProvider client={client}><AuthProvider><Probe>{children}</Probe></AuthProvider></QueryClientProvider>);
  return { client, ...view };
}
describe("cookie authentication — deterministic transport fixtures", () => {
  it("hydrates through me without token persistence and revokes logout with CSRF, dropping patient caches", async () => {
    const mock = vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => String(url).endsWith("logout") ? new Response(null, { status: 204 }) : new Response(JSON.stringify(session())));
    const { client } = mount();
    await waitFor(() => expect(screen.getByTestId("status")).toHaveTextContent("authenticated"));
    client.setQueryData(["job", "patient-a"], { name: "private" });
    await userEvent.click(screen.getByText("Logout fixture"));
    await waitFor(() => expect(screen.getByTestId("status")).toHaveTextContent("anonymous"));
    const [, init] = mock.mock.calls.find(([url]) => String(url).endsWith("logout"))!;
    expect(init?.credentials).toBe("include");
    expect(new Headers(init?.headers).get("X-CSRF-Token")).toBe("fixture-csrf");
    expect(client.getQueryCache().getAll()).toHaveLength(0);
    expect(sessionStorage.length).toBe(0); expect(localStorage.length).toBe(0);
    await request("/api/v1/test", { method: "POST" });
    expect(new Headers(mock.mock.lastCall?.[1]?.headers).has("X-CSRF-Token")).toBe(false);
  });
  it("login uses email/password, clears password on failure and gives a generic error", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify({ error: { message: "account does not exist" } }), { status: 401 }));
    mount();
    const input = await screen.findByLabelText("Mật khẩu");
    expect(input).toHaveAttribute("autocomplete", "current-password");
    await userEvent.type(screen.getByLabelText("Email"), "nobody@fixture.invalid");
    await userEvent.type(input, "fixture-password");
    await userEvent.click(screen.getByRole("button", { name: "Đăng nhập" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Email hoặc mật khẩu không đúng.");
    expect(screen.queryByText("account does not exist")).not.toBeInTheDocument();
    expect(input).toHaveValue("");
  });
  it("shows a toast and focuses the first invalid login field before sending any credentials", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}", { status: 401 }));
    mount();
    const email = await screen.findByLabelText("Email");
    await userEvent.type(email, "admin@");
    await userEvent.keyboard("{Enter}");
    expect(screen.getByRole("alert")).toHaveTextContent("Email chưa đúng định dạng.");
    expect(email).toHaveFocus();
    expect(email).toHaveAccessibleDescription("Email chưa đúng định dạng.");

    await userEvent.type(email, "fixture.invalid");
    await userEvent.keyboard("{Enter}");
    const password = screen.getByLabelText("Mật khẩu", { exact: true });
    expect(screen.getByRole("alert")).toHaveTextContent("Vui lòng nhập mật khẩu.");
    expect(password).toHaveFocus();
    expect(fetchMock.mock.calls.some(([url]) => url === "/api/auth/login")).toBe(false);

    await userEvent.click(screen.getByRole("button", { name: "Đóng thông báo" }));
    expect(screen.getByRole("alert")).toBeEmptyDOMElement();
  });
  it("isolates old owner data and local clinical state across login, expiry and account changes", async () => {
    let authenticated = false;
    let owner = "owner-a";
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
      if (String(url).endsWith("login")) { authenticated = true; return new Response(JSON.stringify({ ...session("doctor", owner), access_token: "must-not-be-persisted", token_type: "bearer" })); }
      return authenticated ? new Response(JSON.stringify(session("doctor", owner))) : new Response("{}", { status: 401 });
    });
    const { client } = mount();
    await screen.findByLabelText("Email");
    client.setQueryData(["jobs"], { items: ["old owner private data"] });
    await userEvent.type(screen.getByLabelText("Email"), "doctor@fixture.invalid");
    await userEvent.type(screen.getByLabelText("Mật khẩu"), "fixture-password");
    await userEvent.click(screen.getByRole("button", { name: "Đăng nhập" }));
    await waitFor(() => expect(screen.getByTestId("identity")).toHaveTextContent("owner-a:doctor"));
    expect(client.getQueryData(["jobs"])).toBeUndefined();
    client.setQueryData(["analysis"], "owner-a-only");
    act(() => window.dispatchEvent(new Event("auth-expired")));
    expect(screen.getByTestId("status")).toHaveTextContent("anonymous");
    expect(client.getQueryData(["analysis"])).toBeUndefined();
    owner = "owner-b";
    await userEvent.click(screen.getByText("Hydrate fixture"));
    await waitFor(() => expect(screen.getByTestId("identity")).toHaveTextContent("owner-b:doctor"));
    expect(sessionStorage.length).toBe(0); expect(localStorage.length).toBe(0);
  });
  it("rehydrates an existing cookie session after provider remount", async () => {
    const mock = vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify(session("patient"))));
    const first = mount();
    await waitFor(() => expect(screen.getByTestId("status")).toHaveTextContent("authenticated"));
    first.unmount();
    mount();
    await waitFor(() => expect(screen.getByTestId("identity")).toHaveTextContent("fixture-admin:patient"));
    expect(mock.mock.calls.every(([url, init]) => url === "/api/auth/me" && init?.credentials === "include")).toBe(true);
  });
  it("blocks doctor admin controls and makes no admin request", async () => {
    const mock = vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify(session("doctor"))));
    mount(<AdminUsersPage />);
    expect(await screen.findByRole("heading", { name: "Không có quyền truy cập" })).toBeVisible();
    expect(screen.queryByLabelText("Mật khẩu ban đầu")).not.toBeInTheDocument();
    expect(mock.mock.calls.some(([url]) => String(url).includes("/admin/"))).toBe(false);
  });
  it("allows only admin create/grant forms, clears creation passwords and rehydrates on self role change", async () => {
    let selfChanged = false;
    let created: Record<string, unknown> | undefined;
    const mock = vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
      if (String(url).endsWith("/me")) return selfChanged ? new Response("{}", { status: 401 }) : new Response(JSON.stringify(session()));
      if (init?.method === "POST") { created = JSON.parse(String(init.body)); return new Response(JSON.stringify({ ...user, id: "new-user", name: created?.name, email: created?.email, role: created?.role }), { status: 201 }); }
      if (init?.method === "PATCH") { selfChanged = true; return new Response(JSON.stringify({ ...user, role: "doctor" })); }
      return new Response(JSON.stringify({ items: [user], total: 1, limit: 50, offset: 0 }));
    });
    const { client } = mount(<AdminUsersPage />);
    const createTrigger = await screen.findByRole("button", { name: "Tạo tài khoản" });
    await userEvent.click(createTrigger);
    const dialog = within(screen.getByRole("dialog", { name: "Tạo tài khoản" }));
    const password = dialog.getByLabelText("Mật khẩu ban đầu");
    expect(password).toHaveAttribute("autocomplete", "new-password");
    await userEvent.type(dialog.getByLabelText("Tên", { exact: true }), "  Nguyễn Minh An  ");
    await userEvent.type(screen.getByLabelText("Email tài khoản"), "new@fixture.invalid");
    await userEvent.type(password, "new-fixture-password");
    await userEvent.click(dialog.getByRole("button", { name: "Tạo tài khoản" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(created).toEqual({ name: "Nguyễn Minh An", email: "new@fixture.invalid", password: "new-fixture-password", role: "doctor" });
    await userEvent.click(createTrigger);
    expect(screen.getByLabelText("Mật khẩu ban đầu")).toHaveValue("");
    await userEvent.keyboard("{Escape}");
    client.setQueryData(["jobs"], "private");
    await userEvent.selectOptions(screen.getByLabelText(`Vai trò của ${user.email}`), "doctor");
    fireEvent.submit(screen.getByRole("button", { name: "Lưu vai trò" }).closest("form")!);
    await waitFor(() => expect(screen.getByTestId("status")).toHaveTextContent("anonymous"));
    expect(client.getQueryData(["jobs"])).toBeUndefined();
    const patch = mock.mock.calls.find(([, init]) => init?.method === "PATCH");
    expect(new Headers(patch?.[1]?.headers).get("X-CSRF-Token")).toBe("fixture-csrf");
  });
  it("keeps authenticated state on forbidden responses", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => String(url).endsWith("/me") ? new Response(JSON.stringify(session("doctor"))) : new Response("{}", { status: 403 }));
    mount();
    await waitFor(() => expect(screen.getByTestId("status")).toHaveTextContent("authenticated"));
    await expect(request("/api/admin/users")).rejects.toMatchObject({ status: 403 });
    expect(screen.getByTestId("status")).toHaveTextContent("authenticated");
  });
});
