import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { StudioHomePage, StudioProjectPage } from "@/features/studio/studio-home";

const navigate = vi.hoisted(() => vi.fn());
vi.mock("@tanstack/react-router", () => ({
  useParams: () => ({ jobId: "shared-1" }),
  useNavigate: () => navigate,
  Link: ({ children, to, params, ...props }: { children: ReactNode; to: string; params?: { jobId: string } }) => (
    <a href={to.replace("$jobId", params?.jobId ?? "")} {...props}>{children}</a>
  ),
}));

const live = vi.hoisted(() => ({ events: null as import("@/features/collab/collab-client").CollabEvents | null }));
vi.mock("@/features/collab/collab-client", () => ({ liveUrl: () => "ws://test", CollabClient: class {
  constructor(_url: string, events: import("@/features/collab/collab-client").CollabEvents) { live.events = events; }
  connect() {} close() {} marks() { return []; }
  async requestLock() { return { token: "lease" }; }
  releaseLock() {}
} }));
const logout = vi.fn();
vi.mock("@/features/auth/auth", () => ({ useAuth: () => ({ user: { email: "b@example.com" }, logout }) }));

function showStudio(items: unknown[], shared: unknown[] = []) {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => new Response(
    JSON.stringify(String(url).endsWith("/capabilities") ? { engines: [] } : String(url).endsWith("/canvases/shared-with-me") ? { items: shared } : { items }),
  ));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><StudioHomePage /></QueryClientProvider>);
}

it("shows the upload form before the first project is submitted", async () => {
  showStudio([]);
  expect(await screen.findByLabelText("Video quét khuôn mặt")).toBeVisible();
  expect(screen.getByRole("button", { name: /^Tái tạo$/ })).toBeVisible();
});

it("focuses the workspace on the first pending project instead of showing a second form", async () => {
  showStudio([{ id: "queued-scan", status: "queued", project_name: "Dự án đang chờ" }]);

  const card = await screen.findByRole("link", { name: "Dự án đang chờ" });
  expect(card).toHaveAttribute("href", "/reconstructions/queued-scan");
  expect(within(screen.getByRole("list", { name: "Dự án" })).getByText("Đang chờ xử lý")).toBeVisible();
  expect(screen.getByRole("button", { name: "Tạo dự án" })).toBeVisible();
  expect(screen.queryByLabelText("Video quét khuôn mặt")).not.toBeInTheDocument();
});

it("shows running and queued cases as cards ahead of finished projects", async () => {
  showStudio([
    { id: "done", status: "succeeded", project_name: "Ca hoàn tất", created_at: "2026-11-27T05:32:00Z" },
    { id: "queued", status: "queued", queue_position: 2, project_name: "Ca chờ", created_at: "2026-11-27T06:00:00Z" },
    { id: "running", status: "running", stage: "sfm", progress: 0.45, project_name: "Ca chạy", created_at: "2026-11-27T04:00:00Z" },
  ]);

  const list = await screen.findByRole("list", { name: "Dự án" });
  const names = within(list).getAllByRole("heading").map((heading) => heading.textContent);
  expect(names).toEqual(["Ca chạy", "Ca chờ", "Ca hoàn tất"]);
  expect(screen.getByText("1 dự án đã tái tạo · 1 đang tái tạo, 1 đang chờ")).toBeVisible();
  expect(within(list).getByText("Bước 3/7 · Tái tạo hình học")).toBeVisible();
  expect(within(list).getByRole("progressbar", { name: "Tiến độ Ca chạy" })).toHaveAttribute("value", "0.45");
  expect(within(list).getByText("Đang chờ · vị trí 2")).toBeVisible();
  expect(within(list).queryByRole("button", { name: /Ẩn thông báo/ })).not.toBeInTheDocument();
});

it("shows previews and links for completed projects without loading an editor", async () => {
  const first = { id: "new-model", status: "succeeded", project_name: "Dự án mới", input_filename: "new.mp4", created_at: "2026-01-02T00:00:00Z" };
  const second = { ...first, id: "old-model", project_name: null, input_filename: "old.mp4", created_at: "2026-01-01T00:00:00Z" };
  showStudio([{ id: "failed-scan", status: "failed" }, first, second]);

  const newProject = await screen.findByRole("link", { name: "Dự án mới" });
  expect(newProject).toHaveAttribute("href", "/studio/new-model");
  const preview = newProject.querySelector("img")!;
  expect(preview).toHaveAttribute("src", "/api/v1/reconstructions/new-model/files/preview_frontal.png");
  fireEvent.error(preview);
  expect(screen.getByText("Chưa có ảnh xem trước")).toBeVisible();
  expect(screen.getByRole("link", { name: "Bản quét 01/01 · OLD-MODE" })).toHaveAttribute("href", "/studio/old-model");
  expect(screen.getAllByRole("listitem")).toHaveLength(2);
  expect(document.querySelector("iframe")).not.toBeInTheDocument();
  expect(screen.queryByLabelText("Video quét khuôn mặt")).not.toBeInTheDocument();
});


function showProject(status: number, body: unknown, deleteStatus = 204) {
  const calls: string[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    calls.push(String(url));
    if (String(url) === "/api/v1/canvases/shared-1" && init?.method === "DELETE") {
      return deleteStatus === 204 ? new Response(null, { status: 204 }) : new Response(
        JSON.stringify({ error: { code: "storage_unavailable", message: "Không truy cập được kho lưu trữ tệp." } }),
        { status: deleteStatus },
      );
    }
    if (String(url) === "/api/v1/canvases/shared-1") return new Response(JSON.stringify(body), { status });
    if (String(url).includes("/studio?")) return new Response("<html>Studio</html>");
    throw new Error(`Unexpected URL: ${url}`);
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><StudioProjectPage /></QueryClientProvider>);
  return calls;
}

it("shows the unavailable screen with the signed-in email on 404", async () => {
  showProject(404, { error: { code: "job_not_found", message: "Không tìm thấy job tái tạo." } });
  expect(await screen.findByRole("heading", { name: "Không tìm thấy dự án hoặc bạn không có quyền" })).toBeVisible();
  expect(screen.getByText("Đang đăng nhập: b@example.com")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Đổi tài khoản" }));
  expect(logout).toHaveBeenCalledOnce();
});

it.each([["viewer", "Chỉ xem"], ["editor", "Có thể sửa"]])("opens a shared canvas for a %s without a badge in the header", async (role, label) => {
  const calls = showProject(200, { id: "shared-1", project_name: "Canvas chia sẻ", status: "succeeded", role, owner_name: "BS. An", created_at: "2026-11-19T00:00:00Z" });
  const heading = await screen.findByRole("heading", { name: "Canvas chia sẻ" });
  expect(heading).toBeVisible();
  expect(heading.closest("header")).not.toHaveTextContent(label);
  expect(calls).toContain("/api/v1/canvases/shared-1");
  expect(calls).not.toContain("/api/v1/reconstructions/shared-1");
  expect(screen.queryByRole("button", { name: "Xóa dự án" })).not.toBeInTheDocument();
});

const studioProject = { id: "shared-1", project_name: "Mô hình mẫu", status: "succeeded", role: "owner", created_at: "2026-11-19T00:00:00Z" };

it("hides deletion when an administrator can manage but did not create the project", async () => {
  showProject(200, { ...studioProject, can_delete: false });
  expect(await screen.findByRole("button", { name: "Chia sẻ" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Xóa dự án" })).not.toBeInTheDocument();
});

it("deletes through the canvas API only after confirmation and returns to the gallery", async () => {
  navigate.mockClear();
  showProject(200, { ...studioProject, can_delete: true });
  const trigger = await screen.findByRole("button", { name: "Xóa dự án" });
  const deletes = () => vi.mocked(fetch).mock.calls.filter(([, init]) => init?.method === "DELETE");
  fireEvent.click(trigger);
  let dialog = await screen.findByRole("alertdialog");
  expect(dialog).toHaveTextContent("Mô hình mẫu");
  fireEvent.click(within(dialog).getByRole("button", { name: "Giữ lại" }));
  expect(deletes()).toHaveLength(0);

  fireEvent.click(trigger);
  dialog = await screen.findByRole("alertdialog");
  fireEvent.click(within(dialog).getByRole("button", { name: "Xóa dự án" }));
  await waitFor(() => expect(navigate).toHaveBeenCalledWith({ to: "/studio", replace: true }));
  expect(deletes()).toHaveLength(1);
  expect(deletes()[0][0]).toBe("/api/v1/canvases/shared-1");
});

it("keeps the delete confirmation open if storage deletion fails", async () => {
  navigate.mockClear();
  showProject(200, { ...studioProject, can_delete: true }, 503);
  fireEvent.click(await screen.findByRole("button", { name: "Xóa dự án" }));
  const dialog = await screen.findByRole("alertdialog");
  fireEvent.click(within(dialog).getByRole("button", { name: "Xóa dự án" }));
  expect(await within(dialog).findByRole("alert")).toHaveTextContent("Không truy cập được kho lưu trữ tệp.");
  expect(within(dialog).getByRole("button", { name: "Xóa dự án" })).toBeEnabled();
  expect(navigate).not.toHaveBeenCalled();
});


const sharedCanvas = { id: "shared-1", project_name: "Canvas chung", owner_name: "BS. An", role: "viewer", created_at: "2026-11-19T00:00:00Z", shared_at: "2026-11-19T01:00:00Z" };

it("lists canvases shared with me with owner and role", async () => {
  showStudio([], [sharedCanvas]);
  const section = await screen.findByRole("region", { name: "Được chia sẻ với tôi" });
  expect(section).toBeVisible();
  const link = screen.getByRole("link", { name: "Canvas chung" });
  expect(link).toHaveAttribute("href", "/studio/shared-1");
  expect(screen.getByText("BS. An · Chỉ xem")).toBeVisible();
  expect(link.querySelector("img")).toHaveAttribute("src", "/api/v1/canvases/shared-1/preview");
});

it("filters shared canvases by owner name", async () => {
  showStudio([], [sharedCanvas, { ...sharedCanvas, id: "shared-2", project_name: "Canvas khác", owner_name: "BS. Bình" }]);
  const input = await screen.findByRole("searchbox", { name: "Tìm dự án" });
  fireEvent.change(input, { target: { value: "binh" } });
  expect(screen.getByRole("link", { name: "Canvas khác" })).toBeVisible();
  expect(screen.queryByRole("link", { name: "Canvas chung" })).not.toBeInTheDocument();
});


it("shows the unavailable screen when revoked", async () => {
  showProject(200, { id: "shared-1", status: "succeeded", role: "editor", created_at: "2026-11-19T00:00:00Z" });
  fireEvent.load(await screen.findByTitle(/Studio 3D/));
  act(() => live.events!.onClosed("revoked"));
  expect(await screen.findByRole("heading", { name: "Không tìm thấy dự án hoặc bạn không có quyền" })).toBeVisible();
  expect(screen.queryByTitle(/Studio 3D/)).toBeNull();
});
it("shows the unavailable screen when a save returns 404", async () => {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
    if (init?.method === "PUT") return new Response(JSON.stringify({ error: { code: "job_not_found", message: "Không tìm thấy job tái tạo." } }), { status: 404 });
    if (String(_url).includes("/studio?")) return new Response("<html>Studio</html>");
    if (String(_url).endsWith("/versions")) return Response.json({ items: [] });
    return new Response(JSON.stringify({ id: "shared-1", status: "succeeded", role: "editor", created_at: "2026-11-19T00:00:00Z" }));
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(<QueryClientProvider client={client}><StudioProjectPage /></QueryClientProvider>);
  const frame = await screen.findByTitle(/Studio 3D/) as HTMLIFrameElement;
  const post = vi.spyOn(frame.contentWindow!, "postMessage");
  fireEvent.load(frame);
  act(() => live.events!.onStatus("live"));
  const fromFrame = (data: object) => act(() => {
    window.dispatchEvent(new MessageEvent("message", { source: frame.contentWindow, data }));
  });
  fromFrame({ type: "ARUCO_COLLAB_LOCK_REQUEST", kind: "mesh", reason: "refine" });
  await waitFor(() => expect(post).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_LOCK_RESULT", granted: true }, "*"));
  fromFrame({ type: "ARUCO_STUDIO_PROJECT", project: "{}", reason: "refine" });
  expect(await screen.findByRole("heading", { name: "Không tìm thấy dự án hoặc bạn không có quyền" })).toBeVisible();
  expect(screen.queryByTitle(/Studio 3D/)).toBeNull();
});

it("displays 3D file type badges, edits type with color filter, and deletes from gallery", async () => {
  let jobs = [
    { id: "j-cbct", status: "succeeded", project_name: "Xương hàm CT", input_filename: "skull.stl", model_type: "cbct", can_delete: true, created_at: "2026-12-24T04:00:00Z" },
    { id: "j-face", status: "succeeded", project_name: "Quét mặt", input_filename: "face.mp4", model_type: "facial", can_delete: true, created_at: "2026-12-23T04:00:00Z" },
  ];
  let patchBody: Record<string, unknown> | undefined;
  let deletedUrl = "";
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    const u = String(url);
    if (u.endsWith("/capabilities")) return Response.json({ engines: [] });
    if (u.endsWith("/canvases/shared-with-me")) return Response.json({ items: [] });
    if (u === "/api/v1/canvases/j-cbct" && init?.method === "PATCH") {
      patchBody = JSON.parse(String(init.body));
      jobs = jobs.map((j) => j.id === "j-cbct" ? { ...j, project_name: String(patchBody?.project_name), model_type: String(patchBody?.model_type) } : j);
      return Response.json({
        id: "j-cbct",
        project_name: patchBody?.project_name,
        patient_name: patchBody?.patient_name ?? null,
        status: "succeeded",
        role: "owner",
        owner_name: "Admin",
        model_type: patchBody?.model_type,
        created_at: "2026-12-24T04:00:00Z",
        can_delete: true,
      });
    }
    if (u === "/api/v1/canvases/j-face" && init?.method === "DELETE") {
      deletedUrl = u;
      jobs = jobs.filter((j) => j.id !== "j-face");
      return new Response(null, { status: 204 });
    }
    return Response.json({ items: jobs });
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><StudioHomePage /></QueryClientProvider>);

  expect(await screen.findByText("CT Conebeam", { selector: "span" })).toBeVisible();
  expect(screen.getByText("Facial Scan", { selector: "span" })).toBeVisible();

  // Edit j-cbct -> switch to IOS with color filter applied
  fireEvent.click(screen.getByRole("button", { name: "Sửa Xương hàm CT" }));
  const dialog = await screen.findByRole("dialog");
  fireEvent.click(within(dialog).getByRole("button", { name: /IOS/i }));
  fireEvent.change(within(dialog).getByLabelText("Tên dự án"), { target: { value: "Cung răng dưới IOS" } });
  fireEvent.click(within(dialog).getByRole("button", { name: "Lưu & áp màu" }));

  await waitFor(() => expect(patchBody).toEqual({
    project_name: "Cung răng dưới IOS",
    patient_name: null,
    model_type: "ios",
    apply_color_filter: true,
  }));
  expect(await screen.findByRole("link", { name: "Cung răng dưới IOS" })).toBeVisible();

  // Delete j-face directly from gallery
  fireEvent.click(screen.getByRole("button", { name: "Xóa Quét mặt" }));
  const confirm = await screen.findByRole("alertdialog");
  fireEvent.click(within(confirm).getByRole("button", { name: "Xóa dự án" }));
  await waitFor(() => expect(deletedUrl).toBe("/api/v1/canvases/j-face"));
  expect(screen.queryByRole("link", { name: "Quét mặt" })).not.toBeInTheDocument();
});
