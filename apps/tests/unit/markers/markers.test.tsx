import { afterEach, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MarkersPage } from "@/features/markers/markers";
import { saveBlob } from "@/shared/api/client";

vi.mock("@/shared/api/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/shared/api/client")>(),
  saveBlob: vi.fn(),
}));

afterEach(() => vi.unstubAllGlobals());

it("keeps preview metadata and downloads tied to the generated image when inputs change", async () => {
  const NativeURL = URL;
  const createURL = vi.fn()
    .mockReturnValueOnce("blob:first-marker")
    .mockReturnValueOnce("blob:second-marker");
  const revokeURL = vi.fn();
  vi.stubGlobal("URL", class extends NativeURL {
    static createObjectURL = createURL;
    static revokeObjectURL = revokeURL;
  });
  let complete!: (response: Response) => void;
  const requests: unknown[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    if (String(url).endsWith("/sheets")) {
      return new Response(JSON.stringify({ items: [] }));
    }
    requests.push(JSON.parse(String(init?.body)));
    return new Promise<Response>((resolve) => { complete = resolve; });
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const { unmount } = render(
    <QueryClientProvider client={client}><MarkersPage /></QueryClientProvider>,
  );
  await userEvent.click(screen.getByRole("button", { name: "Tạo marker" }));
  await waitFor(() => expect(requests).toHaveLength(1));
  fireEvent.change(screen.getByLabelText("ID marker"), { target: { value: "7" } });
  fireEvent.change(screen.getByLabelText("Kích thước (mm)"), { target: { value: "15" } });
  fireEvent.change(screen.getByLabelText("Độ phân giải (DPI)"), { target: { value: "600" } });
  await act(async () => complete(new Response("first-png", { headers: { "Content-Type": "image/png" } })));

  const result = await screen.findByRole("region", { name: "Marker đã tạo" });
  expect(within(result).getByText("30 mm")).toBeVisible();
  expect(within(result).getByText("300 DPI")).toBeVisible();
  expect(within(result).getByRole("img")).toHaveAttribute("src", "blob:first-marker");
  await userEvent.click(within(result).getByRole("button", { name: "Tải PNG" }));
  expect(saveBlob).toHaveBeenLastCalledWith(expect.any(Blob), "aruco_DICT_4X4_50_id0_30mm.png");

  await userEvent.click(screen.getByRole("button", { name: "Tạo marker" }));
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]).toEqual({ dictionary: "DICT_4X4_50", marker_id: 7, size_mm: 15, dpi: 600 });
  await act(async () => complete(new Response("second-png", { headers: { "Content-Type": "image/png" } })));
  await waitFor(() => expect(within(result).getByText("600 DPI")).toBeVisible());
  expect(within(result).getByText("15 mm")).toBeVisible();
  expect(revokeURL).toHaveBeenCalledWith("blob:first-marker");
  await userEvent.click(within(result).getByRole("button", { name: "Tải PNG" }));
  expect(saveBlob).toHaveBeenLastCalledWith(expect.any(Blob), "aruco_DICT_4X4_50_id7_15mm.png");
  unmount();
  expect(revokeURL).toHaveBeenCalledWith("blob:second-marker");
});
