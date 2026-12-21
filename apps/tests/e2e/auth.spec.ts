import { test, expect, type Page } from "@playwright/test";
import { fixtureUser, mockClinicalApi, mockCookieAuth } from "./auth-fixture";
import { capturePage } from "./capture";

// Explicit network fixtures: these tests do not claim PostgreSQL/live integration.
async function login(page: Page, email = "doctor@fixture.invalid") {
  await page.getByLabel("Email", { exact: true }).fill(email);
  await page.getByLabel("Mật khẩu", { exact: true }).fill("fixture-password");
  await page.getByRole("button", { name: "Đăng nhập", exact: true }).click();
  await expect(page).toHaveURL(/\/studio$/);
}
async function logout(page: Page) {
  if (!await page.getByLabel("Tài khoản", { exact: true }).isVisible()) {
    await page.getByRole("button", { name: "Mở điều hướng", exact: true }).click();
  }
  await page.getByLabel("Tài khoản", { exact: true }).click();
  await page.getByRole("button", { name: "Đăng xuất", exact: true }).click();
  await expect(page).toHaveURL(/\/login$/);
}
test("fixture: the site root opens login or Studio according to the session", async ({ page }) => {
  await mockCookieAuth(page, { authenticated: false });
  await mockClinicalApi(page);
  await page.route("**/api/v1/canvases/shared-with-me", (route) => route.fulfill({ json: { items: [] } }));
  await page.goto("/");
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByRole("heading", { name: "Đăng nhập" })).toBeVisible();

  await login(page);
  await page.goto("/");
  await expect(page).toHaveURL(/\/studio$/);
  await expect(page.getByRole("heading", { name: "Ca bệnh" })).toBeVisible();
});
test("fixture: protected routes, generic login error, cookie/me reload and logout", async ({ page }) => {
  await mockCookieAuth(page, { authenticated: false }); await mockClinicalApi(page);
  await page.route("**/api/v1/canvases/shared-with-me", (route) => route.fulfill({ json: { items: [] } }));
  await page.goto("/history");
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.locator(".mesh-canvas")).toHaveCount(0);
  await capturePage(page, ".taste-skill/inspect/login-fixture-1280.png");
  await page.getByLabel("Email", { exact: true }).fill("doctor@fixture.invalid");
  const password = page.getByLabel("Mật khẩu", { exact: true });
  await expect(password).toHaveAttribute("autocomplete", "current-password");
  await password.fill("wrong-fixture-password");
  await page.getByRole("button", { name: "Đăng nhập", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Không thể đăng nhập");
  await expect(password).toHaveValue("");
  await login(page);
  const cookies = await page.context().cookies();
  expect(cookies.find((cookie) => cookie.name === "aruco_session")).toMatchObject({ httpOnly: true, path: "/api", sameSite: "Lax" });
  expect(await page.evaluate(() => document.cookie)).not.toContain("aruco_session");
  expect(await page.evaluate(() => JSON.stringify({ ...localStorage, ...sessionStorage }))).not.toMatch(/fixture-token|fixture-csrf|fixture-password/);
  await page.reload();
  await expect(page.getByLabel("Tài khoản", { exact: true })).toContainText("doctor@fixture.invalid");
  await expect(page.getByRole("link", { name: "Quản lý tài khoản" })).toHaveCount(0);
  // Add protected history: auth redirects intentionally replace history entries.
  await page.getByRole("link", { name: "Hoạt động", exact: true }).click();
  await expect(page).toHaveURL(/\/history$/);
  await logout(page);
  await page.goBack();
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.locator(".app-shell")).toHaveCount(0);
});
test("fixture: admin creates users and grants exactly one role with CSRF", async ({ page }) => {
  await mockCookieAuth(page, { role: "admin" }); await mockClinicalApi(page);
  let items = [fixtureUser("admin")];
  let created: Record<string, unknown> | undefined;
  await page.route("**/api/admin/users?*", (route) => route.fulfill({ json: { items, total: items.length, limit: 50, offset: 0 } }));
  await page.route("**/api/admin/users", (route) => {
    expect(route.request().method()).toBe("POST");
    expect(route.request().headers()["x-csrf-token"]).toBe("fixture-csrf");
    created = route.request().postDataJSON();
    const added = { ...fixtureUser(created?.role as "doctor", String(created?.email)), name: String(created?.name) }; items = [...items, added];
    return route.fulfill({ status: 201, json: added });
  });
  await page.route("**/api/admin/users/*/role", (route) => {
    expect(route.request().method()).toBe("PATCH");
    expect(route.request().headers()["x-csrf-token"]).toBe("fixture-csrf");
    const role = route.request().postDataJSON().role;
    items = items.map((item) => item.email === "new@fixture.invalid" ? { ...item, role } : item);
    return route.fulfill({ json: items[1] });
  });
  await page.goto("/reconstructions");
  await page.getByRole("link", { name: "Quản lý tài khoản" }).click();
  await page.getByRole("button", { name: "Tạo tài khoản", exact: true }).click();
  const createDialog = page.getByRole("dialog", { name: "Tạo tài khoản" });
  await createDialog.getByLabel("Tên", { exact: true }).fill("Bác sĩ thử nghiệm");
  await page.getByLabel("Email tài khoản").fill("new@fixture.invalid");
  const password = page.getByLabel("Mật khẩu ban đầu");
  await expect(password).toHaveAttribute("autocomplete", "new-password");
  await password.fill("fixture-initial-password");
  await page.getByLabel("Vai trò", { exact: true }).selectOption("doctor");
  await createDialog.getByRole("button", { name: "Tạo tài khoản", exact: true }).click();
  await expect(createDialog).toBeHidden();
  expect(created).toEqual({ name: "Bác sĩ thử nghiệm", email: "new@fixture.invalid", password: "fixture-initial-password", role: "doctor" });
  const row = page.getByRole("row").filter({ hasText: "new@fixture.invalid" });
  await expect(row.getByRole("cell", { name: "Bác sĩ thử nghiệm" })).toBeVisible();
  await row.getByLabel("Vai trò của new@fixture.invalid").selectOption("patient");
  const granted = page.waitForResponse((response) => response.request().method() === "PATCH" && response.url().endsWith("/role"));
  await row.getByRole("button", { name: "Lưu vai trò" }).click();
  expect((await granted).status()).toBe(200);
  await expect(row.getByLabel("Vai trò của new@fixture.invalid")).toHaveValue("patient");
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 960 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await capturePage(page, `.taste-skill/inspect/admin-users-fixture-${width}.png`);
  }
});
test("fixture: doctor cannot open admin controls; 403 does not end the session", async ({ page }) => {
  await mockCookieAuth(page); await mockClinicalApi(page);
  let adminRequests = 0;
  await page.route("**/api/admin/**", (route) => { adminRequests++; return route.fulfill({ status: 403, json: { error: { code: "forbidden", message: "Admin required" } } }); });
  await page.goto("/admin/users");
  await expect(page.getByRole("heading", { name: "Không có quyền truy cập" })).toBeVisible();
  expect(adminRequests).toBe(0);
  await expect(page.getByLabel("Email tài khoản")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Quản lý tài khoản" })).toHaveCount(0);
  await page.route("**/api/v1/reconstructions", (route) => route.fulfill({ status: 403, json: { error: { code: "forbidden", message: "Forbidden fixture" } } }));
  await page.getByRole("link", { name: "Quay về danh sách ca bệnh" }).click();
  await expect(page.getByRole("alert")).toContainText("Forbidden fixture");
  await expect(page.getByLabel("Tài khoản", { exact: true })).toBeVisible();
  await expect(page).not.toHaveURL(/\/login$/);
});
test("fixture: self role revocation drops admin and patient caches; last-admin conflict remains visible", async ({ page }) => {
  const auth = await mockCookieAuth(page, { role: "admin" }); await mockClinicalApi(page);
  const user = fixtureUser("admin");
  await page.route("**/api/admin/users?*", (route) => route.fulfill({ json: { items: [user], total: 1, limit: 50, offset: 0 } }));
  let conflict = true;
  await page.route("**/api/admin/users/*/role", (route) => {
    if (conflict) return route.fulfill({ status: 409, json: { error: { code: "last_admin", message: "Cannot demote last admin" } } });
    auth.revoke();
    return route.fulfill({ json: { ...user, role: "doctor" } });
  });
  await page.goto("/admin/users");
  await page.getByLabel("Vai trò của admin@fixture.invalid").selectOption("doctor");
  await page.getByRole("button", { name: "Lưu vai trò" }).click();
  await expect(page.getByRole("alert")).toContainText("Cannot demote last admin");
  await expect(page.getByLabel("Tài khoản", { exact: true })).toBeVisible();
  conflict = false;
  await page.getByRole("button", { name: "Lưu vai trò" }).click();
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.locator(".users-table")).toHaveCount(0);
});
test("fixture: account switch and 401 cannot expose the previous owner's clinical view", async ({ page }) => {
  const auth = await mockCookieAuth(page); await mockClinicalApi(page);
  await page.route("**/api/v1/reconstructions", (route) => {
    if (auth.getUser().role === "patient") return route.fulfill({ json: { items: [] } });
    return route.fulfill({ json: { items: [{ id: "old-owner-only", input_filename: "private-owner-a.mp4", created_at: "2026-01-01T00:00:00Z", status: "succeeded", progress: 1, stage: null, queue_position: null, options: { engine: "cpu", preset: "balanced" } }] } });
  });
  await page.goto("/history");
  await expect(page.getByText("private-owner-a.mp4")).toBeVisible();
  await logout(page);
  await login(page, "patient-b@fixture.invalid");
  await expect(page.getByLabel("Video quét khuôn mặt")).toBeVisible();
  await page.goto("/history");
  await expect(page.getByRole("heading", { name: "Chưa có phiên tái tạo" })).toBeVisible();
  await expect(page.getByText("private-owner-a.mp4")).toHaveCount(0);
  await page.route("**/api/v1/reconstructions", (route) => route.fulfill({ status: 401, json: { error: { code: "session_expired", message: "Session expired" } } }));
  await page.getByRole("button", { name: "Làm mới danh sách" }).click();
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.locator(".app-shell")).toHaveCount(0);
});
