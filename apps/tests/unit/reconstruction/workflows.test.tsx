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

  it("uploads multiple 3D mesh files (STL/PLY) to import-meshes with selected unit", async () => {
    let uploaded: FormData | undefined;
    let targetUrl = "";
    const onCreated = vi.fn();
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(JSON.stringify({ engines: [{ id: "cpu", available: true }, { id: "gpu", available: false }] })),
    );
    class UploadRequest {
      upload: { onprogress: ((event: ProgressEvent) => void) | null } = { onprogress: null };
      status = 0;
      responseText = "";
      withCredentials = false;
      responseType = "";
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      onabort: (() => void) | null = null;
      open(_method: string, url: string) { targetUrl = url; }
      setRequestHeader() {}
      abort() { this.onabort?.(); }
      send(body: FormData) {
        uploaded = body;
        this.status = 201;
        this.responseText = JSON.stringify({ id: "imported-3d", status: "succeeded" });
        setTimeout(() => this.onload?.());
      }
    }
    vi.stubGlobal("XMLHttpRequest", UploadRequest);
    mount(<CreateJob initialMode="meshes" triggerLabel="Tải file 3D" onCreated={onCreated} />);
    await userEvent.click(screen.getByRole("button", { name: "Tải file 3D" }));
    const stl = new File(["solid x"], "cbct_bone.stl", { type: "model/stl" });
    const ply = new File(["ply"], "ios_teeth.ply", { type: "application/octet-stream" });
    await userEvent.upload(screen.getByLabelText("Tệp 3D (CBCT, Facial Scan, IOS, Nội tạng GLB)"), [stl, ply]);
    expect(screen.getByLabelText(/Loại dữ liệu 3D/i)).toHaveValue("auto");
    await userEvent.selectOptions(screen.getByLabelText(/Loại dữ liệu 3D/i), "ios");
    await userEvent.selectOptions(screen.getByLabelText("Đơn vị kích thước"), "mm");
    expect(screen.getByLabelText("Chuẩn hóa hướng xoay")).toHaveValue("auto");
    await userEvent.selectOptions(screen.getByLabelText("Chuẩn hóa hướng xoay"), "dicom_lps");
    fireEvent.submit(screen.getByRole("button", { name: "Mở trong 3D Studio" }).closest("form")!);
    await waitFor(() => expect(uploaded).toBeDefined());
    expect(targetUrl).toBe("/api/v1/reconstructions/import-meshes");
    expect(uploaded?.getAll("files")).toHaveLength(2);
    expect(uploaded?.get("model_type")).toBe("ios");
    expect(uploaded?.get("unit")).toBe("mm");
    expect(uploaded?.get("orientation")).toBe("dicom_lps");
    expect(uploaded?.get("project_name")).toBe("cbct_bone");
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith({ id: "imported-3d", status: "succeeded" }));
    vi.unstubAllGlobals();
  });

  it("uploads GLB visceral organ file and auto-detects organ modality", async () => {
    let uploaded: FormData | undefined;
    let targetUrl = "";
    const onCreated = vi.fn();
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(JSON.stringify({ engines: [{ id: "cpu", available: true }, { id: "gpu", available: false }] })),
    );
    class UploadRequest {
      upload: { onprogress: ((event: ProgressEvent) => void) | null } = { onprogress: null };
      status = 0;
      responseText = "";
      withCredentials = false;
      responseType = "";
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      onabort: (() => void) | null = null;
      open(_method: string, url: string) { targetUrl = url; }
      setRequestHeader() {}
      abort() { this.onabort?.(); }
      send(body: FormData) {
        uploaded = body;
        this.status = 201;
        this.responseText = JSON.stringify({ id: "imported-glb", status: "succeeded", model_type: "organ" });
        setTimeout(() => this.onload?.());
      }
    }
    vi.stubGlobal("XMLHttpRequest", UploadRequest);
    mount(<CreateJob initialMode="meshes" triggerLabel="Tải file 3D" onCreated={onCreated} />);
    await userEvent.click(screen.getByRole("button", { name: "Tải file 3D" }));
    const glb = new File(["glTF"], "heartkidney-nih3d.glb", { type: "model/gltf-binary" });
    await userEvent.upload(screen.getByLabelText("Tệp 3D (CBCT, Facial Scan, IOS, Nội tạng GLB)"), [glb]);
    expect(screen.getByText(/Tự nhận diện:\s*Visceral Organs/i)).toBeVisible();
    await userEvent.selectOptions(screen.getByLabelText(/Loại dữ liệu 3D/i), "organ");
    fireEvent.submit(screen.getByRole("button", { name: "Mở trong 3D Studio" }).closest("form")!);
    await waitFor(() => expect(uploaded).toBeDefined());
    expect(targetUrl).toBe("/api/v1/reconstructions/import-meshes");
    expect(uploaded?.getAll("files")).toHaveLength(1);
    expect(uploaded?.get("model_type")).toBe("organ");
    expect(uploaded?.get("project_name")).toBe("heartkidney-nih3d");
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith({ id: "imported-glb", status: "succeeded", model_type: "organ" }));
    vi.unstubAllGlobals();
  });

  it("uploads a DICOM archive via import-dicom with selected clinical preset", async () => {
    let uploaded: FormData | undefined;
    let targetUrl = "";
    const onCreated = vi.fn();
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response(JSON.stringify({ engines: [{ id: "cpu", available: true }, { id: "gpu", available: false }] })),
    );
    class UploadRequest {
      upload: { onprogress: ((event: ProgressEvent) => void) | null } = { onprogress: null };
      status = 0;
      responseText = "";
      withCredentials = false;
      responseType = "";
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      onabort: (() => void) | null = null;
      open(_method: string, url: string) { targetUrl = url; }
      setRequestHeader() {}
      abort() { this.onabort?.(); }
      send(body: FormData) {
        uploaded = body;
        this.status = 201;
        this.responseText = JSON.stringify({ id: "imported-dicom", status: "succeeded", model_type: "cbct" });
        setTimeout(() => this.onload?.());
      }
    }
    vi.stubGlobal("XMLHttpRequest", UploadRequest);
    mount(<CreateJob initialMode="dicom" triggerLabel="Tải phim DICOM" onCreated={onCreated} />);
    await userEvent.click(screen.getByRole("button", { name: "Tải phim DICOM" }));
    const dcmZip = new File(["PK\x03\x04"], "patient_cbct.zip", { type: "application/zip" });
    await userEvent.upload(screen.getByLabelText(/Dữ liệu phim CT \/ CBCT DICOM/i), [dcmZip]);
    await userEvent.selectOptions(screen.getByLabelText(/Chế độ dựng 3D/i), "airway");
    fireEvent.submit(screen.getByRole("button", { name: "Dựng 3D & Mở MPR" }).closest("form")!);
    await waitFor(() => expect(uploaded).toBeDefined());
    expect(targetUrl).toBe("/api/v1/reconstructions/import-dicom");
    expect(uploaded?.get("preset")).toBe("airway");
    expect(uploaded?.get("project_name")).toBe("patient_cbct");
    expect(uploaded?.get("file")).toBeInstanceOf(File);
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith({ id: "imported-dicom", status: "succeeded", model_type: "cbct" }));
    vi.unstubAllGlobals();
  });
});
