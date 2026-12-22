import { it, expect, vi } from "vitest";
import { render, screen, waitFor, act, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { CanvasRole } from "@/shared/api/types";
import type { CanvasVersion } from "@/features/studio/api";
import { StudioViewer, studioPath } from "@/features/studio/studio-viewer";

const collab = vi.hoisted(() => ({
  events: null as import("@/features/collab/collab-client").CollabEvents | null,
  send: vi.fn(), cursor: vi.fn(), undo: vi.fn(), close: vi.fn(), connect: vi.fn(),
  marks: vi.fn(), requestLock: vi.fn(), releaseLock: vi.fn(),
}));
vi.mock("@/features/collab/collab-client", () => ({
  liveUrl: (id: string) => `ws://localhost/api/v1/canvases/${id}/live`,
  CollabClient: class {
    constructor(_url: string, events: import("@/features/collab/collab-client").CollabEvents) { collab.events = events; }
    send = collab.send; cursor = collab.cursor; undo = collab.undo; close = collab.close; connect = collab.connect;
    marks = collab.marks; requestLock = collab.requestLock; releaseLock = collab.releaseLock;
  },
}));

const JOB = "job-1";
const VERSIONS = `/api/v1/canvases/${JOB}/versions`;
const SAVED_AT = "2026-11-14T06:40:00Z";
const peer = { conn: "a", name: "BS An", color: "#2349F0", role: "owner" as const };
const colleague = { conn: "b", name: "BS Bình", color: "#E5484D", role: "editor" as const };
const liveMark = { id: "id", kind: "stroke" as const, data: { points: [] } };
const original: CanvasVersion = {
  version: 0, reason: "original", files_version: 0, detail: null, created_by_name: "Hệ thống",
  created_at: SAVED_AT, mine: false,
};

function mount(role: CanvasRole = "owner") {
  vi.clearAllMocks();
  collab.marks.mockReturnValue([]);
  collab.requestLock.mockResolvedValue({ token: "lease" });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(<QueryClientProvider client={client}><StudioViewer jobId={JOB} role={role} /></QueryClientProvider>);
}

type Call = { url: string; method: string; body?: BodyInit | null; headers: Headers };
function mockApi({ saveStatus = 200, versions = [original], restoreStatus = 200, filesVersion = 0 } = {}) {
  const calls: Call[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    const method = (init?.method || "GET").toUpperCase();
    calls.push({ url, method, body: init?.body, headers: new Headers(init?.headers) });
    if (method === "PUT") {
      return saveStatus === 200
        ? Response.json({ version: 1, saved_at: SAVED_AT, vertices: 3, faces: 1, has_texture: true, files: [] })
        : Response.json({ error: { code: "invalid_mesh", message: "Project không có lưới 3D." } }, { status: saveStatus });
    }
    if (method === "POST")
      return restoreStatus === 200 ? Response.json({ version: 4 })
        : Response.json({ error: { code: "version_conflict", message: "Canvas đã thay đổi." } }, { status: restoreStatus });
    if (url === VERSIONS) return Response.json({ items: versions });
    return new Response("<html><body>studio auto</body></html>", {
      headers: { "Content-Type": "text/html", "X-Studio-Source": "original", "X-Canvas-Files-Version": String(filesVersion) },
    });
  });
  return calls;
}

async function openFrame() {
  const frame = (await screen.findByTitle(/Studio 3D/)) as HTMLIFrameElement;
  const target = frame.contentWindow!;
  const post = vi.spyOn(target, "postMessage").mockImplementation(() => {});
  return { frame, target, post };
}

function send(source: Window | null, data: unknown) {
  act(() => window.dispatchEvent(new MessageEvent("message", { data, source })));
}

async function liveFrame(role: CanvasRole = "owner") {
  const frame = await openFrame();
  fireEvent.load(frame.frame);
  act(() => {
    collab.events!.onStatus("live");
    collab.events!.onWelcome({ ...peer, role }, [], 0);
  });
  frame.post.mockClear();
  return frame;
}

async function grant(target: Window, post: ReturnType<typeof vi.spyOn>) {
  send(target, { type: "ARUCO_COLLAB_LOCK_REQUEST", kind: "mesh", reason: "refine" });
  await waitFor(() => expect(post).toHaveBeenCalledWith(expect.objectContaining({
    type: "ARUCO_COLLAB_LOCK_RESULT", granted: true,
  }), "*"));
}

it("embeds the API page in a same-origin sandbox at the original height", async () => {
  const calls = mockApi();
  mount();
  const { frame } = await openFrame();
  expect(calls[0].url).toBe(`${studioPath(JOB)}?source=auto&height=780`);
  expect(frame.getAttribute("srcdoc")).toBe("<html><body>studio auto</body></html>");
  expect(frame.getAttribute("sandbox")?.split(" ")).toEqual(
    expect.arrayContaining(["allow-scripts", "allow-same-origin", "allow-downloads", "allow-modals"]),
  );
  expect(frame.style.getPropertyValue("--studio-height")).toBe("780px");
  expect(screen.queryByText("Kết quả tái tạo gốc")).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: /Mở bản đã lưu|Mở kết quả gốc/ })).toBeNull();
});

it("requests the lock and saves with the token only from its own frame", async () => {
  const calls = mockApi();
  mount();
  const { target, post } = await liveFrame();
  const project = '{"version":"2.0","meshData":{"objText":"v 1 2 3"}}';
  send(target, { type: "ARUCO_STUDIO_PROJECT", project, reason: "refine" });
  expect(calls.some(call => call.method === "PUT")).toBe(false);
  await grant(target, post);
  expect(collab.requestLock).toHaveBeenCalledWith("mesh");
  send(null, { type: "ARUCO_STUDIO_PROJECT", project, reason: "refine" });
  send(target, { type: "ARUCO_STUDIO_PROJECT", project: {}, reason: "refine" });
  expect(calls.some(call => call.method === "PUT")).toBe(false);
  send(target, { type: "ARUCO_STUDIO_PROJECT", project, reason: "refine" });
  await waitFor(() => expect(post).toHaveBeenCalledWith(expect.objectContaining({
    type: "ARUCO_STUDIO_SAVE_RESULT", ok: true,
  }), "*"));
  const put = calls.find(call => call.method === "PUT")!;
  expect(put.url).toBe(`${studioPath(JOB)}/project`);
  expect(put.body).toBe(project);
  expect(put.headers.get("X-Canvas-Lock")).toBe("lease");
  expect(put.headers.get("X-Canvas-Reason")).toBe("refine");
  expect(put.headers.has("X-Studio-Base-Saved-At")).toBe(false);
  expect(await screen.findByText("Bản đã lưu từ Studio")).toBeVisible();
  expect(screen.getByRole("button", { name: "Lịch sử phiên bản" })).toBeVisible();
  expect(screen.queryByText(/^Đã lưu lúc /)).toBeNull();
  expect(collab.releaseLock).toHaveBeenCalledWith("lease");
});

it("reports a rejected save and releases the token", async () => {
  mockApi({ saveStatus: 422 });
  mount();
  const { target, post } = await liveFrame();
  await grant(target, post);
  send(target, { type: "ARUCO_STUDIO_PROJECT", project: "{}", reason: "refine" });
  expect(await screen.findByRole("alert")).toHaveTextContent("Project không có lưới 3D.");
  expect(post).toHaveBeenCalledWith(expect.objectContaining({
    type: "ARUCO_STUDIO_SAVE_RESULT", ok: false, message: "Project không có lưới 3D.",
  }), "*");
  expect(collab.releaseLock).toHaveBeenCalledWith("lease");
});

it("refuses save requests for viewers", async () => {
  const calls = mockApi();
  mount("viewer");
  const { target, post } = await liveFrame("viewer");
  send(target, { type: "ARUCO_STUDIO_PROJECT", project: "{}", reason: "refine" });
  expect(post).toHaveBeenCalledWith(expect.objectContaining({
    type: "ARUCO_STUDIO_SAVE_RESULT", ok: false, message: "Bạn chỉ có quyền xem canvas này.",
  }), "*");
  expect(calls.some(call => call.method === "PUT")).toBe(false);
});

it("forwards marks, cursors and per-user mark undo", async () => {
  mockApi(); mount();
  const { target, post } = await liveFrame();
  const op = { type: "mark.add" as const, mark: liveMark };
  send(null, { type: "ARUCO_COLLAB_OP", op });
  expect(collab.send).not.toHaveBeenCalled();
  send(target, { type: "ARUCO_COLLAB_OP", op });
  expect(collab.send).toHaveBeenCalledWith(op);
  act(() => collab.events!.onOp(op, 1, "a", true));
  expect(post).not.toHaveBeenCalledWith({ type: "ARUCO_COLLAB_APPLY", op }, "*");
  const deletion = { type: "mark.delete" as const, id: "id" };
  act(() => collab.events!.onOp(deletion, 2, "b", false));
  expect(post).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_APPLY", op: deletion }, "*");
  send(target, { type: "ARUCO_COLLAB_CURSOR", p: [1, 2, 3] });
  expect(collab.cursor).toHaveBeenCalledWith([1, 2, 3]);
  send(target, { type: "ARUCO_COLLAB_UNDO" }); expect(collab.undo).toHaveBeenCalled();
});

it("resets rejected optimistic marks and applies role changes", async () => {
  mockApi(); mount(); const { post } = await liveFrame();
  act(() => collab.events!.onRejected("cid", "stale"));
  expect(post).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_RESET", marks: [] }, "*");
  act(() => collab.events!.onRole("viewer"));
  expect(post).toHaveBeenCalledWith(expect.objectContaining({ type: "ARUCO_COLLAB_MODE", role: "viewer", live: true }), "*");
});

it("shows who holds the lock", async () => {
  mockApi(); mount();
  const { post } = await liveFrame();
  act(() => collab.events!.onLock(colleague, "mesh"));
  expect(screen.getByText("BS Bình đang chỉnh lưới…")).toBeVisible();
  expect(post).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_LOCK", by: colleague, kind: "mesh", offline: false }, "*");
  act(() => collab.events!.onLock(null, null));
  expect(screen.queryByText("BS Bình đang chỉnh lưới…")).toBeNull();
});

it("disables heavy tools while offline", async () => {
  mockApi(); mount();
  const { target, post } = await liveFrame();
  act(() => { collab.events!.onStatus("offline"); collab.events!.onNotice("Một số thao tác khi mất kết nối không được lưu."); });
  expect(screen.getByText("Mất kết nối — đang thử lại")).toBeVisible();
  expect(screen.getByText("Một số thao tác khi mất kết nối không được lưu.")).toBeVisible();
  expect(post).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_LOCK", by: null, kind: null, offline: true }, "*");
  send(target, { type: "ARUCO_COLLAB_LOCK_REQUEST", kind: "mesh", reason: "refine" });
  expect(collab.requestLock).not.toHaveBeenCalled();
});

it("reloads on a remote snapshot and restores the camera without reconnecting", async () => {
  const calls = mockApi(); mount();
  const before = await liveFrame();
  const camera = { position: [1, 2, 3], target: [4, 5, 6], zoom: 1.5 };
  const marks = [{ ...liveMark, seq: 1, by: "a" }];
  collab.marks.mockReturnValue(marks);
  const getWindow = Object.getOwnPropertyDescriptor(HTMLIFrameElement.prototype, "contentWindow")!.get!;
  const nextPost = vi.fn();
  vi.spyOn(HTMLIFrameElement.prototype, "contentWindow", "get").mockImplementation(function (this: HTMLIFrameElement) {
    const target = getWindow.call(this) as Window | null;
    if (target && this !== before.frame) target.postMessage = nextPost;
    return target;
  });
  act(() => collab.events!.onSnapshot(2, SAVED_AT, colleague.conn));
  expect(before.post).toHaveBeenCalledWith({ type: "ARUCO_CAMERA_GET" }, "*");
  send(before.target, { type: "ARUCO_CAMERA", camera });
  await waitFor(() => expect(screen.getByTitle(/Studio 3D/)).not.toBe(before.frame));
  fireEvent.load(screen.getByTitle(/Studio 3D/));
  expect(nextPost).toHaveBeenCalledWith({ type: "ARUCO_CAMERA_SET", camera }, "*");
  expect(nextPost).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_RESET", marks }, "*");
  expect(collab.connect).toHaveBeenCalledTimes(1);
  expect(calls.filter(call => call.url.startsWith(studioPath(JOB)))).toHaveLength(2);
});

it("blocks heavy edits when the first welcome reports a newer mesh than the HTTP view", async () => {
  const calls = mockApi({ filesVersion: 0 });
  mount();
  const before = await openFrame();
  fireEvent.load(before.frame);
  act(() => {
    collab.events!.onStatus("live");
    collab.events!.onWelcome(peer, [], 0, 1);
  });
  expect(before.post).toHaveBeenCalledWith({ type: "ARUCO_CAMERA_GET" }, "*");
  send(before.target, { type: "ARUCO_COLLAB_LOCK_REQUEST", kind: "mesh", reason: "refine" });
  expect(collab.requestLock).not.toHaveBeenCalled();
  send(before.target, { type: "ARUCO_CAMERA", camera: null });
  await waitFor(() => expect(calls.filter(call => call.url.startsWith(studioPath(JOB)))).toHaveLength(2));
});

it("enables heavy undo only for my current heavy version, including after a marks-only save", async () => {
  const mine = { ...original, version: 1, files_version: 1, reason: "refine", mine: true };
  const periodic = { ...original, version: 2, files_version: 1, reason: "periodic" };
  const versions = [periodic, mine, original];
  const calls = mockApi({ versions, restoreStatus: 409 });
  mount();
  await liveFrame();
  const undo = await screen.findByRole("button", { name: "Hoàn tác chỉnh lưới" });
  await waitFor(() => expect(undo).toBeEnabled());
  await userEvent.click(undo);
  expect(await screen.findByRole("alert")).toHaveTextContent("Đã có thay đổi mới hơn, hãy dùng lịch sử phiên bản.");
  expect(calls.find(call => call.method === "POST")).toMatchObject({
    url: `${VERSIONS}/0/restore?keep_marks=true`,
  });
  expect(calls.find(call => call.method === "POST")?.headers.get("X-Canvas-Expect-Files")).toBe("1");
  versions.unshift({ ...mine, version: 3, files_version: 3, mine: false });
  act(() => collab.events!.onSnapshot(3, SAVED_AT, colleague.conn));
  await waitFor(() => expect(undo).toBeDisabled());
});

it("fullscreens the .studio-shell wrapper instead of the bare iframe so StudioMeet stays visible", async () => {
  mockApi();
  mount();
  const { frame, target, post } = await liveFrame();
  const shell = frame.closest(".studio-shell") as HTMLDivElement;
  const origEnabled = Object.getOwnPropertyDescriptor(document, "fullscreenEnabled");
  Object.defineProperty(document, "fullscreenEnabled", { configurable: true, value: true });
  const shellReq = vi.fn().mockResolvedValue(undefined);
  const frameReq = vi.fn().mockResolvedValue(undefined);
  shell.requestFullscreen = shellReq;
  frame.requestFullscreen = frameReq;
  try {
    send(target, { type: "ARUCO_STUDIO_FOCUS", on: true });
    await waitFor(() => expect(shell).toHaveClass("is-focused"));
    expect(shellReq).toHaveBeenCalledTimes(1);
    expect(frameReq).not.toHaveBeenCalled();
    expect(post).toHaveBeenCalledWith({ type: "ARUCO_STUDIO_FOCUS_STATE", on: true }, "*");
    expect(shell.contains(screen.getByTitle("Voice (Micro)"))).toBe(true);
  } finally {
    if (origEnabled) Object.defineProperty(document, "fullscreenEnabled", origEnabled);
    else delete (document as { fullscreenEnabled?: boolean }).fullscreenEnabled;
  }
});
