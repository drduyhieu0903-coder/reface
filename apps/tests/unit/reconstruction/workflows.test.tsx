import { describe, it, expect, vi } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { CreateJob } from "@/features/reconstruction/create-job";
import { ErrorMessage } from "@/shared/components/common";
function mount(children: ReactNode) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  );
}
describe("clinical workflows", () => {
  it("shows real API error and retry control", async () => {
    const retry = vi.fn();
    mount(
      <ErrorMessage error={new Error("Không thấy marker")} retry={retry} />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Không thấy marker");
    await userEvent.click(screen.getByRole("button", { name: "Thử lại" }));
    expect(retry).toHaveBeenCalledOnce();
  });
  it("disables unavailable GPU and exposes actual upload options", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          engines: [
            { id: "cpu", available: true },
            { id: "gpu", available: false, reason: "Không có CUDA" },
          ],
        }),
      ),
    );
    mount(<CreateJob />);
    await userEvent.click(
      screen.getByRole("button", { name: "Tạo dự án" }),
    );
    expect(await screen.findByRole("dialog")).toBeVisible();
    expect(screen.getByRole("option", { name: /GPU.*không khả dụng/ })).toBeDisabled();
  });
  it("submits the video with automatic marker removal and an optional patient name", async () => {
    let uploaded: FormData | undefined;
    const onCreated = vi.fn();
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(
        JSON.stringify({
          engines: [
            { id: "cpu", available: true },
            { id: "gpu", available: false },
          ],
        }),
      ),
    );
    // The video goes up through XMLHttpRequest, which reports upload progress.
    class UploadRequest {
      upload: { onprogress: ((event: ProgressEvent) => void) | null } = { onprogress: null };
      status = 0;
      responseText = "";
      withCredentials = false;
      responseType = "";
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      onabort: (() => void) | null = null;
      open() {}
      setRequestHeader() {}
      abort() { this.onabort?.(); }
      send(body: FormData) {
        uploaded = body;
        this.status = 202;
        this.responseText = JSON.stringify({ id: "created-job", patient_name: "Tên chỉ có trong chi tiết" });
        setTimeout(() => this.onload?.());
      }
    }
    vi.stubGlobal("XMLHttpRequest", UploadRequest);
    mount(<CreateJob onCreated={onCreated} />);
    await userEvent.click(
      screen.getByRole("button", { name: "Tạo dự án" }),
    );
    await userEvent.type(screen.getByLabelText("Tên dự án"), "  Bản quét thử  ");
    const file = new File(["video-content"], "scan.mp4", { type: "video/mp4" });
    await userEvent.upload(screen.getByLabelText("Video quét khuôn mặt"), file); // jsdom does not recognize user-event's FileList in native required-file validity; real-browser E2E clicks submit normally.
    fireEvent.submit(
      screen
        .getByRole("button", { name: /^Tái tạo$/ })
        .closest("form")!,
    );
    await waitFor(() => expect(uploaded).toBeDefined());
    expect(uploaded?.get("video")).toBe(file);
    expect(uploaded?.get("project_name")).toBe("Bản quét thử");
    expect(uploaded?.has("patient_name")).toBe(false);
    expect(JSON.parse(String(uploaded?.get("options")))).toEqual({
      engine: "cpu",
      preset: "deep",
      inpaint_markers: true,
    });
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith({ id: "created-job" }));
    vi.unstubAllGlobals();
  });
});
