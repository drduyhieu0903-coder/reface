import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { JobDetailPage } from "@/features/reconstruction/job-detail";

vi.mock("@tanstack/react-router", () => ({
  useParams: () => ({ jobId: "completed-job" }),
  useNavigate: () => vi.fn(),
  Link: ({ children, to, params, ...props }: { children: ReactNode; to: string; params?: { jobId: string } }) => (
    <a href={to.replace("$jobId", params?.jobId ?? "")} {...props}>{children}</a>
  ),
}));

vi.mock("@/features/viewer3d", () => ({
  MeshViewer: ({ jobId }: { jobId: string }) => <div data-testid="mesh-viewer">{jobId}</div>,
}));

it("shows the 3D viewport with file downloads beside it without clinical or raw-report tabs and requests", async () => {
  const requests: string[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
    const path = String(url);
    requests.push(path);
    return new Response(JSON.stringify(path.endsWith("/files")
      ? { items: [{ name: "face_model_calibrated.obj", size_bytes: 100 }] }
      : { id: "completed-job", status: "succeeded", progress: 1, input_filename: "scan.mp4",
          options: { engine: "cpu", preset: "deep" }, created_at: "2026-01-01T00:00:00Z" }));
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><JobDetailPage /></QueryClientProvider>);
  expect(await screen.findByTestId("mesh-viewer")).toHaveTextContent("completed-job");
  expect(screen.getByRole("link", { name: "Mở trong 3D Studio" })).toHaveAttribute("href", "/studio/completed-job");
  expect(screen.queryByRole("tab", { name: "Chỉ số lâm sàng" })).not.toBeInTheDocument();
  expect(screen.queryByRole("tab", { name: "Báo cáo gốc" })).not.toBeInTheDocument();
  expect(await screen.findByText("face_model_calibrated.obj")).toBeVisible();
  expect(screen.getByRole("button", { name: "Tải xuống" })).toBeVisible();
  expect(requests.every(path => path.startsWith("/api/v1/reconstructions/completed-job"))).toBe(true);
  client.clear();
});

it("shows a running case as one panel: segmented progress, step timeline and elapsed time", async () => {
  vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify({
    id: "completed-job", status: "running", stage: "sfm", progress: 0.45, input_filename: "scan.mp4",
    options: { engine: "cpu", preset: "balanced" }, created_at: "2026-01-01T00:00:00Z",
    started_at: new Date(Date.now() - 125_000).toISOString(), can_delete: true,
  })));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><JobDetailPage /></QueryClientProvider>);
  const bar = await screen.findByRole("progressbar", { name: "Tiến trình tái tạo" });
  expect(bar).toHaveAttribute("aria-valuenow", "45");
  expect(screen.getByRole("heading", { name: "Tái tạo hình học" })).toBeVisible();
  expect(screen.getByText("Bước 3/7")).toBeVisible();
  const steps = screen.getByRole("list", { name: "Các bước xử lý" }).querySelectorAll("li");
  expect(steps).toHaveLength(7);
  expect(steps[2]).toHaveAttribute("aria-current", "step");
  expect(screen.getAllByText("Hoàn tất")).toHaveLength(2);
  expect(screen.getByText(/2:0\d đã chạy/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Xóa phiên" })).toBeVisible();
  client.clear();
});
