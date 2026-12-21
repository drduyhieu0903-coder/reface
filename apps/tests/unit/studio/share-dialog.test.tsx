import { it, expect, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ShareDialog } from "@/features/studio/share-dialog";

function mount({ fail = false } = {}) {
  const calls: { url: string; method: string; body: unknown }[] = [];
  let token: string | null = null;
  let items = [{ email: "b@example.com", role: "viewer", created_at: "2026-11-19T00:00:00Z" }];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : null;
    calls.push({ url, method, body });
    if (url.endsWith("/public-link")) {
      if (method === "PUT") token = body.enabled ? "a".repeat(43) : null;
      return new Response(JSON.stringify({ token }));
    }
    if (method === "POST") {
      if (fail) return new Response(JSON.stringify({ error: { code: "share_limit", message: "Mỗi canvas chỉ chia sẻ tối đa 50 email." } }), { status: 409 });
      if (url.endsWith("/revoke")) {
        items = items.filter((item) => item.email !== body.email);
        return new Response(null, { status: 204 });
      }
      const item = { ...body, created_at: "2026-11-19T00:00:00Z" };
      items = [...items.filter((old) => old.email !== body.email), item];
      return new Response(JSON.stringify(item));
    }
    if (url.endsWith("/shares")) return new Response(JSON.stringify({ items }));
    if (url.endsWith("/audit")) return new Response(JSON.stringify({ items: [{ at: "2026-11-19T00:00:00Z", actor_email: "a@example.com", action: "share_revoked", detail: null }] }));
    throw new Error(`Unexpected URL ${url}`);
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(<QueryClientProvider client={client}><ShareDialog jobId="job-1" projectTitle="Khuôn mặt mẫu" /></QueryClientProvider>);
  return calls;
}

it("adds a share with the chosen role", async () => {
  const user = userEvent.setup();
  const calls = mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  expect(screen.getByRole("dialog", { name: "Khuôn mặt mẫu" })).toBeVisible();
  expect(screen.queryByText(/xem được mọi nét vẽ/)).not.toBeInTheDocument();
  await user.type(screen.getByLabelText("Email"), "b@example.com");
  await user.selectOptions(screen.getByLabelText("Quyền"), "editor");
  await user.click(screen.getByRole("button", { name: "Cấp quyền" }));
  await waitFor(() => expect(calls).toContainEqual({ url: "/api/v1/canvases/job-1/shares", method: "POST", body: { email: "b@example.com", role: "editor" } }));
});

it("revokes a share", async () => {
  const user = userEvent.setup();
  const calls = mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  await user.click(await screen.findByRole("button", { name: "Thu hồi quyền của b@example.com" }));
  await waitFor(() => expect(calls).toContainEqual({ url: "/api/v1/canvases/job-1/shares/revoke", method: "POST", body: { email: "b@example.com" } }));
  await waitFor(() => expect(screen.queryByText("b@example.com")).not.toBeInTheDocument());
});

it("changes an existing share role", async () => {
  const user = userEvent.setup();
  const calls = mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  await user.selectOptions(await screen.findByLabelText("Quyền của b@example.com"), "editor");
  await waitFor(() => expect(calls).toContainEqual({ url: "/api/v1/canvases/job-1/shares", method: "POST", body: { email: "b@example.com", role: "editor" } }));
});

it("shows a QR code and copies the project link", async () => {
  const user = userEvent.setup();
  const calls = mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  await user.click(screen.getByRole("tab", { name: "Mã QR" }));
  expect(screen.getByRole("img", { name: "Mã QR mở dự án" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Quét để mở dự án" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Sao chép liên kết" }));
  expect(await screen.findByText("Đã sao chép liên kết")).toBeVisible();
  expect(await navigator.clipboard.readText()).toBe(`${location.origin}/studio/job-1`);
  expect(calls.every((call) => call.method === "GET")).toBe(true);
});

it("shows a selectable project link when clipboard access fails", async () => {
  const user = userEvent.setup();
  vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(new Error("Clipboard unavailable"));
  mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  await user.click(screen.getByRole("tab", { name: "Mã QR" }));
  await user.click(screen.getByRole("button", { name: "Sao chép liên kết" }));
  const link = await screen.findByRole("textbox", { name: "Liên kết dự án" });
  expect(link).toHaveValue(`${location.origin}/studio/job-1`);
  expect(link).toHaveAttribute("readonly");
});

it("uses the guest URL for the QR and restores the account link after restricting access", async () => {
  const user = userEvent.setup();
  const calls = mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  const access = await screen.findByRole("combobox", { name: "Quyền truy cập chung" });
  expect(access).toHaveValue("restricted");
  await user.selectOptions(access, "public");
  await waitFor(() => expect(access).toHaveValue("public"));
  await user.click(screen.getByRole("tab", { name: "Mã QR" }));
  expect(screen.getByRole("img", { name: "Mã QR mở dự án" })).toBeVisible();
  expect(screen.getByText("Chỉ xem · Không cần đăng nhập")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Sao chép liên kết" }));
  expect(await navigator.clipboard.readText()).toBe(`${location.origin}/view#${"a".repeat(43)}`);
  await user.click(screen.getByRole("tab", { name: "Truy cập" }));
  const reopenedAccess = screen.getByRole("combobox", { name: "Quyền truy cập chung" });
  await user.selectOptions(reopenedAccess, "restricted");
  await waitFor(() => expect(reopenedAccess).toHaveValue("restricted"));
  await user.click(screen.getByRole("button", { name: "Sao chép liên kết" }));
  expect(await navigator.clipboard.readText()).toBe(`${location.origin}/studio/job-1`);
  expect(calls.filter(call => call.method === "PUT").map(call => call.body)).toEqual([{ enabled: true }, { enabled: false }]);
});

it("shows audit labels", async () => {
  const user = userEvent.setup();
  mount();
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  await user.click(screen.getByRole("tab", { name: "Nhật ký" }));
  expect(await screen.findByText("Thu hồi quyền")).toBeVisible();
  expect(screen.getByText("a@example.com")).toBeVisible();
});

it("shows the API error message", async () => {
  const user = userEvent.setup();
  mount({ fail: true });
  await user.click(screen.getByRole("button", { name: "Chia sẻ" }));
  await user.type(screen.getByLabelText("Email"), "c@example.com");
  await user.click(screen.getByRole("button", { name: "Cấp quyền" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Mỗi canvas chỉ chia sẻ tối đa 50 email.");
});
