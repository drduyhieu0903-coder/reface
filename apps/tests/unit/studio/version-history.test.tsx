import { expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { CanvasRole } from "@/shared/api/types";
import { VersionHistory } from "@/features/studio/version-history";

const path = "/api/v1/canvases/job-1/versions";
function mount(role: CanvasRole, locked = false) {
  const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    if (String(url) === path) return Response.json({ items: [
      { version: 2, reason: "restore", detail: { from: 0, undo: true }, created_by_name: "BS An", created_at: "2026-11-14T06:40:00Z", files_version: 0, mine: true },
      { version: 0, reason: "original", detail: null, created_by_name: "Hệ thống", created_at: "2026-11-14T06:39:00Z", files_version: 0, mine: false },
    ] });
    if (String(url) === `${path}/0/studio`) return new Response("<html>v0</html>");
    if (init?.method === "POST" && String(url) === `${path}/0/restore`) {
      return locked ? Response.json({ error: { code: "canvas_locked", message: "Bận", detail: { by: { name: "BS An" } } } }, { status: 423 })
        : Response.json({ version: 3 });
    }
    throw new Error(`Unexpected URL ${String(url)}`);
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  const onRestored = vi.fn();
  render(<QueryClientProvider client={client}><VersionHistory jobId="job-1" role={role} onRestored={onRestored} /></QueryClientProvider>);
  return { fetch, onRestored };
}

it("lists versions with reason labels and restores after confirmation", async () => {
  const { fetch, onRestored } = mount("editor");
  await userEvent.click(screen.getByRole("button", { name: "Lịch sử phiên bản" }));
  expect(await screen.findByText("Hoàn tác chỉnh lưới về v0")).toBeVisible();
  expect(screen.getByText("Bản tái tạo gốc")).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Khôi phục v0" }));
  const confirmation = await screen.findByRole("alertdialog", { name: "Khôi phục v0?" });
  expect(fetch.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expect(confirmation).toHaveTextContent("Canvas hiện tại vẫn được giữ trong lịch sử.");
  await userEvent.click(within(confirmation).getByRole("button", { name: "Khôi phục" }));
  await waitFor(() => expect(onRestored).toHaveBeenCalledWith(3));
});

it("hides restore for viewers and opens a read-only preview", async () => {
  mount("viewer");
  await userEvent.click(screen.getByRole("button", { name: "Lịch sử phiên bản" }));
  await userEvent.click(await screen.findByRole("button", { name: "Xem v0" }));
  expect(screen.queryByRole("button", { name: /Khôi phục/ })).toBeNull();
  // Fetched into srcDoc: a direct src would hit the server's X-Frame-Options DENY.
  const frame = await screen.findByTitle("Phiên bản v0") as HTMLIFrameElement;
  expect(frame.getAttribute("src")).toBeNull();
  expect(frame.getAttribute("srcdoc")).toBe("<html>v0</html>");
  const post = vi.spyOn(frame.contentWindow!, "postMessage");
  fireEvent.load(frame);
  expect(post).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_MODE", role: "viewer", live: false, preview: true }, "*");
});

it("names the colleague holding the lock if restore is blocked", async () => {
  mount("editor", true);
  await userEvent.click(screen.getByRole("button", { name: "Lịch sử phiên bản" }));
  await userEvent.click(await screen.findByRole("button", { name: "Khôi phục v0" }));
  await userEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Khôi phục" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("BS An đang chỉnh lưới, thử lại sau.");
});
