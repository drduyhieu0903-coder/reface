import { capturePage } from "./capture";
import { mockCookieAuth } from "./auth-fixture";
// All tests in this file use deterministic network fixtures, not live clinical data.
import { test, expect, type Page } from "@playwright/test";
const job = {
  id: "browser-test-job",
  status: "running",
  stage: "meshing",
  progress: 0.6,
  queue_position: null,
  input_filename: "browser-fixture.mp4",
  created_at: "2026-01-01T10:00:00Z",
  options: { engine: "cpu", preset: "balanced" },
};
async function mockApi(page: Page) {
  await mockCookieAuth(page);
  await page.route("**/health", (r) => r.fulfill({ json: { status: "ok" } }));
  await page.route("**/api/v1/capabilities", (r) =>
    r.fulfill({
      json: {
        engines: [
          { id: "cpu", available: true },
          {
            id: "gpu",
            available: false,
            reason: "CUDA unavailable in browser test",
          },
        ],
      },
    }),
  );
  await page.route("**/api/v1/reconstructions", (r) =>
    r.fulfill({ json: { items: [] } }),
  );
}
test("fixture: retained routes work and retired tools are unavailable", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/v1/markers/sheets", (route) => route.fulfill({ json: { items: [] } }));
  for (const [path, title] of [["/history", "Hoạt động xử lý"], ["/markers", "Marker"]]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { name: title, exact: true })).toBeVisible();
    await expect(page.locator(".app-shell")).toHaveCount(1);
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(page.locator('nav a[href="/workspace"], nav a[href="/analysis"]')).toHaveCount(0);
  }
  for (const path of ["/workspace", "/analysis"]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { name: "Không tìm thấy trang" })).toBeVisible();
  }
});
test("fixture: the current server is used without connection settings or readiness polling", async ({ page }) => {
  await page.addInitScript(() => {
    sessionStorage.setItem("aruco.connection", JSON.stringify({ baseUrl: "https://obsolete-server.invalid" }));
  });
  const requests: string[] = [];
  page.on("request", (request) => requests.push(new URL(request.url()).pathname));
  await mockApi(page);
  await page.goto("/reconstructions");
  await expect(page.getByRole("heading", { name: "Tạo dự án đầu tiên" })).toBeVisible();
  await expect(page.locator(".connection-status")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Cài đặt kết nối" })).toHaveCount(0);
  expect(requests).not.toContain("/health");
  await expect(page.getByLabel("Tài khoản", { exact: true })).toContainText("doctor@fixture.invalid");
  await page.goto("/settings");
  await expect(page.getByRole("heading", { name: "Không tìm thấy trang" })).toBeVisible();
});
test("empty workbench is responsive and accessible", async ({ page }) => {
  await mockApi(page);
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const width of [1440, 768, 390]) {
    await page.setViewportSize({ width, height: 960 });
    await page.goto("/reconstructions");
    await expect(
      page.getByRole("heading", { name: "Tạo dự án đầu tiên" }),
    ).toBeVisible();
    await expect(page.locator(".sidebar .account-menu")).toHaveCount(1);
    await expect(page.locator(".topbar .account-menu")).toHaveCount(0);
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBe(true);
    await capturePage(page, `.taste-skill/inspect/workbench-${width}.png`);
  }
  await expect(page.getByLabel("Video quét khuôn mặt")).toBeVisible();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.getByRole("button", { name: "Mở điều hướng" }).click();
  const account = page.getByLabel("Tài khoản", { exact: true });
  await expect(account).toBeVisible();
  await expect(page.getByRole("button", { name: "Ẩn điều hướng", exact: true })).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(account).toBeFocused();
  await page.keyboard.press("Enter");
  const logout = page.getByRole("button", { name: "Đăng xuất", exact: true });
  await expect(logout).toBeVisible();
  const accountBounds = await page.locator(".account-dropdown").boundingBox();
  expect(accountBounds?.y).toBeGreaterThanOrEqual(0);
  expect((accountBounds?.y || 0) + (accountBounds?.height || 0)).toBeLessThanOrEqual(960);
  await page.keyboard.press("Tab");
  await expect(logout).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Ẩn điều hướng", exact: true })).toBeFocused();
  await page.getByRole("link", { name: "Marker & bản in", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Marker", exact: true }),
  ).toBeVisible();
});
test("inline upload keeps Studio open and links to progress and cancellation", async ({
  page,
}) => {
  await mockApi(page);
  let submitted = "";
  let deleted = false;
  const namedJob = { ...job, project_name: "Bản quét thử", patient_name: "Nguyễn Văn Mẫu" };
  const { patient_name: patientName, ...summary } = namedJob;
  await page.route("**/api/v1/reconstructions", async (r) => {
    if (r.request().method() === "POST") {
      expect(r.request().headers()["x-csrf-token"]).toBe("fixture-csrf");
      submitted = r.request().postData() || "";
      await r.fulfill({ status: 202, json: namedJob });
    } else await r.fulfill({ json: { items: submitted && !deleted ? [summary] : [] } });
  });
  await page.route(`**/api/v1/reconstructions/${job.id}`, (r) => {
    if (r.request().method() === "DELETE") {
      expect(r.request().headers()["x-csrf-token"]).toBe("fixture-csrf");
      deleted = true;
      return r.fulfill({ status: 204 });
    }
    return r.fulfill({ json: namedJob });
  });
  await page.goto("/reconstructions");
  await page.getByLabel("Tên dự án").fill(namedJob.project_name);
  await page.getByLabel("Tên bệnh nhân (tùy chọn)").fill(patientName);
  await page.getByLabel("Video quét khuôn mặt").setInputFiles({
    name: "browser-fixture.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("not real clinical video; transport test only"),
  });
  await page.getByRole("button", { name: "Tái tạo", exact: true }).click();
  await expect(page).toHaveURL(/\/studio$/);
  await expect(
    page.getByRole("heading", { name: namedJob.project_name }),
  ).toBeVisible();
  await expect(page.getByText(patientName, { exact: true })).toHaveCount(0);
  expect(submitted).toContain('name="project_name"');
  expect(submitted).toContain(namedJob.project_name);
  expect(submitted).toContain('name="patient_name"');
  expect(submitted).toContain(patientName);
  expect(submitted).toContain('"engine":"cpu"');
  await expect(page.getByText("60%", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Video quét khuôn mặt")).toHaveCount(0);
  const pendingCard = page.getByRole("link", { name: namedJob.project_name, exact: true });
  await expect(pendingCard).toBeFocused();
  await pendingCard.click();
  await expect(page.getByText(patientName, { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Xóa phiên", exact: true }).click();
  await expect(page.getByRole("alertdialog")).toBeVisible();
  expect(deleted).toBe(false);
  await page.getByRole("button", { name: "Giữ lại" }).click();
  expect(deleted).toBe(false);
  await page.getByRole("button", { name: "Xóa phiên", exact: true }).click();
  await page.getByRole("button", { name: "Xác nhận xóa" }).click();
  await expect(page).toHaveURL(/\/history$/);
  expect(deleted).toBe(true);
});
for (const hasExistingProjects of [false, true]) {
  test(`Studio waits for ${hasExistingProjects ? "an additional" : "the first"} project without opening the editor`, async ({ page }) => {
    await mockApi(page);
    const existing = { ...job, status: "succeeded", id: "existing-model", project_name: "Mô hình trước" };
    const library = hasExistingProjects ? [existing] : [];
    const queued = { ...job, status: "queued", stage: null, progress: 0, queue_position: 1, project_name: "Mô hình mới" };
    const running = { ...queued, status: "running", stage: "meshing", progress: 0.6, queue_position: null };
    const finished = { ...queued, status: "succeeded", progress: 1, queue_position: null };
    let current: typeof queued | typeof running | typeof finished | undefined;
    let listRequests = 0;
    await page.route("**/api/v1/reconstructions", async (route) => {
      if (route.request().method() === "POST") {
        current = queued;
        return route.fulfill({ status: 202, json: queued });
      }
      listRequests += 1;
      return route.fulfill({ json: { items: current ? [current, ...library] : library } });
    });
    await page.route("**/files/preview_frontal.png", (route) => route.fulfill({ status: 404 }));
    await page.goto("/studio");
    if (hasExistingProjects) await page.getByRole("button", { name: "Tạo dự án" }).click();
    const form = hasExistingProjects
      ? page.getByRole("dialog", { name: "Tái tạo từ video" })
      : page.getByRole("region", { name: "Tạo dự án đầu tiên" });
    await form.getByLabel("Tên dự án").fill(queued.project_name);
    await form.getByLabel("Video quét khuôn mặt").setInputFiles({
      name: "fixture.mp4", mimeType: "video/mp4", buffer: Buffer.from("fixture"),
    });
    await form.getByRole("button", { name: "Tái tạo", exact: true }).click();
    await expect(form).toHaveCount(0);
    const gallery = page.getByRole("list", { name: "Dự án" });
    const projectCard = gallery.getByRole("link", { name: queued.project_name, exact: true });
    await expect(projectCard).toHaveAttribute("href", `/reconstructions/${job.id}`);
    await expect(gallery.getByText("Đang chờ · vị trí 1")).toBeVisible();
    await expect(page).toHaveURL(/\/studio$/);

    current = running;
    await expect(gallery.getByText("Bước 4/7 · Tạo lưới bề mặt")).toBeVisible();
    await expect(gallery.getByText("60%")).toBeVisible();

    current = finished;
    await expect(projectCard).toHaveAttribute("href", `/studio/${job.id}`);
    await expect(gallery.getByRole("progressbar")).toHaveCount(0);
    await expect(page.locator("iframe")).toHaveCount(0);
    await expect(page).toHaveURL(/\/studio$/);
    const finalRequestCount = listRequests;
    // Wait longer than a poll interval to catch any request after the terminal status.
    await page.waitForTimeout(2800);
    expect(listRequests).toBe(finalRequestCount);
    await expect(gallery.getByRole("listitem")).toHaveCount(hasExistingProjects ? 2 : 1);
  });
}
test("Studio lists running and queued cases as cards on small screens", async ({ page }) => {
  await mockApi(page);
  const items = [
    { ...job, id: "queued-model", status: "queued", stage: null, progress: 0, queue_position: 1, project_name: "Video đang chờ" },
    { ...job, project_name: "Video chính" },
    { ...job, id: "existing-model", status: "succeeded", project_name: "Mô hình trước" },
  ];
  await page.route("**/api/v1/reconstructions", (route) => route.fulfill({ json: { items } }));
  await page.route("**/files/preview_frontal.png", (route) => route.fulfill({ status: 404 }));
  await page.setViewportSize({ width: 390, height: 796 });
  await page.goto("/studio");
  const gallery = page.getByRole("list", { name: "Dự án" });
  await expect(gallery.getByRole("progressbar", { name: "Tiến độ Video chính" })).toBeVisible();
  await expect(gallery.getByRole("heading")).toHaveText(["Video chính", "Video đang chờ", "Mô hình trước"]);
  await expect.poll(() => page.locator("html").evaluate((node) => node.scrollWidth <= node.clientWidth)).toBe(true);
});
test("gallery uses authenticated previews and opens one editor at its own URL", async ({ page }) => {
  await mockApi(page);
  const completed = {
    ...job, status: "succeeded", stage: null, progress: 1,
    project_name: "Bản quét mẫu", patient_name: "Tên bệnh nhân mẫu",
  };
  const older = { ...completed, id: "older-scan", project_name: null, input_filename: "scan-cu.mp4", created_at: "2025-12-31T10:00:00Z" };
  const previewPng = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 800;
    const context = canvas.getContext("2d")!;
    context.fillStyle = "#1e1e1e";
    context.fillRect(0, 0, 800, 800);
    context.fillStyle = "#7199ff";
    context.fillRect(160, 160, 480, 480);
    return canvas.toDataURL("image/png").split(",")[1];
  });
  await page.route("**/api/v1/reconstructions", (route) =>
    route.fulfill({ json: { items: [completed, older, { ...job, id: "running-scan" }] } }),
  );
  await page.route(`**/api/v1/reconstructions/${completed.id}`, (route) =>
    route.fulfill({ json: completed }),
  );
  const cookies: string[] = [];
  await page.route(`**/api/v1/reconstructions/${completed.id}/files/preview_frontal.png`, (route) => {
    cookies.push(route.request().headers().cookie ?? "");
    return route.fulfill({
      contentType: "image/png",
      headers: { "Content-Disposition": 'attachment; filename="preview_frontal.png"' },
      body: Buffer.from(previewPng, "base64"),
    });
  });
  await page.route(`**/api/v1/reconstructions/${older.id}/files/preview_frontal.png`, (route) =>
    route.fulfill({ status: 404 }),
  );
  let editorsOpened = 0;
  await page.route(`**/api/v1/reconstructions/${completed.id}/studio?*`, (route) => {
    editorsOpened += 1;
    expect(route.request().headers().cookie).toContain("aruco_session=fixture-cookie");
    return route.fulfill({ contentType: "text/html", body: "<h1>Trình sửa mô hình mẫu</h1>" });
  });
  await page.setViewportSize({ width: 800, height: 796 });
  await page.goto("/reconstructions");
  await expect(page).toHaveURL(/\/studio$/);
  const gallery = page.getByRole("list", { name: "Dự án" });
  const card = gallery.getByRole("link", { name: completed.project_name });
  await expect(gallery.getByRole("listitem")).toHaveCount(3);
  await expect(card.locator("img")).toHaveJSProperty("naturalWidth", 800);
  const imageFitsPreview = await card.locator("img").evaluate((image) => {
    const imageBounds = image.getBoundingClientRect();
    const previewBounds = image.parentElement!.getBoundingClientRect();
    return (["x", "y", "width", "height"] as const).every((key) =>
      Math.abs(imageBounds[key] - previewBounds[key]) < 1,
    );
  });
  expect(imageFitsPreview).toBe(true);
  const legacyCard = gallery.getByRole("link", { name: "Bản quét 31/12 · OLDER-SC" });
  await expect(legacyCard).toHaveAttribute("href", "/studio/older-scan");
  await expect(gallery.getByText("Chưa có ảnh xem trước")).toBeVisible();
  expect(cookies[0]).toContain("aruco_session=fixture-cookie");
  await expect(page.getByText(completed.patient_name)).toHaveCount(0);
  expect(editorsOpened).toBe(0);

  await page.getByRole("button", { name: "Tạo dự án" }).click();
  await expect(page.getByRole("dialog", { name: "Tái tạo từ video" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Tạo dự án" })).toBeFocused();

  await page.setViewportSize({ width: 390, height: 850 });
  const cards = await gallery.getByRole("listitem").all();
  expect((await cards[1].boundingBox())!.y).toBeGreaterThan((await cards[0].boundingBox())!.y);
  const search = page.getByRole("searchbox", { name: "Tìm dự án" });
  await search.fill("01/01/2026 ban quet mau");
  await expect(gallery.getByRole("listitem")).toHaveCount(1);
  await expect(card).toBeVisible();
  await search.fill("khong ton tai");
  await expect(page.getByRole("heading", { name: "Không tìm thấy dự án" })).toBeVisible();
  await page.getByRole("button", { name: "Xóa tìm kiếm" }).click();
  await expect(search).toBeFocused();
  await page.getByRole("combobox", { name: "Sắp xếp dự án" }).click();
  await expect(page.getByRole("listbox")).not.toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
  await page.getByRole("option", { name: "Cũ nhất" }).click();
  await expect(gallery.getByRole("link").first()).toHaveAttribute("href", "/studio/older-scan");
  const listView = page.getByRole("button", { name: "Dạng danh sách" });
  await listView.click();
  await expect(listView).toHaveAttribute("aria-pressed", "true");
  await expect(gallery).toHaveClass("studio-project-list");
  await card.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(`/studio/${completed.id}`);
  const editor = page.frameLocator(".studio-frame").getByRole("heading", { name: "Trình sửa mô hình mẫu" });
  await expect(editor).toBeVisible();
  expect(editorsOpened).toBe(1);
  await page.reload();
  await expect(editor).toBeVisible();
  await page.getByRole("link", { name: "Tất cả dự án" }).click();
  await expect(page).toHaveURL(/\/studio$/);
  await expect(gallery).toBeVisible();
  await expect(gallery).toHaveClass("studio-project-list");
  await expect(page.getByRole("combobox", { name: "Sắp xếp dự án" })).toHaveText("Cũ nhất");
  await page.getByRole("button", { name: "Dạng lưới" }).click();
  await expect(gallery).toHaveClass("studio-project-grid");
  await expect(page.locator("iframe")).toHaveCount(0);
});

test("a Studio project link returns to the editor after sign-in", async ({ page }) => {
  await mockCookieAuth(page, { authenticated: false });
  await page.route(`**/api/v1/reconstructions/${job.id}`, (route) =>
    route.fulfill({ json: job }),
  );
  await page.goto(`/studio/${job.id}`);
  await expect(page).toHaveURL(`/login?project=${job.id}`);
  await page.getByLabel("Email").fill("doctor@example.com");
  await page.getByLabel("Mật khẩu").fill("fixture-password");
  await page.getByRole("button", { name: "Đăng nhập" }).click();
  await expect(page).toHaveURL(`/studio/${job.id}`);
  await expect(page.getByRole("link", { name: "Xem chi tiết phiên" }))
    .toHaveAttribute("href", `/reconstructions/${job.id}`);
  await expect(page.locator("iframe")).toHaveCount(0);
});
