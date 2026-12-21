import { randomBytes } from "node:crypto";
import { test, expect, type Page } from "@playwright/test";

// Real backend checks are opt-in. No traces/password files/session snapshots.
test.use({ trace: "off", screenshot: "off", video: "off" });
async function signIn(page: Page, email: string, password: string) {
  await page.goto("/login");
  await page.getByLabel("Email", { exact: true }).fill(email);
  // Evaluate avoids Playwright's failed-fill call logs echoing a live password.
  await page.getByLabel("Mật khẩu", { exact: true }).evaluate((input, value) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, password);
  await page.getByRole("button", { name: "Đăng nhập", exact: true }).click();
  await expect(page).toHaveURL(/\/studio$/);
}
async function signOut(page: Page) {
  if (!await page.getByLabel("Tài khoản", { exact: true }).isVisible()) {
    await page.getByRole("button", { name: "Mở điều hướng", exact: true }).click();
  }
  await page.getByLabel("Tài khoản", { exact: true }).click();
  await page.getByRole("button", { name: "Đăng xuất", exact: true }).click();
  await expect(page).toHaveURL(/\/login$/);
}
test("live PostgreSQL accounts: admin creates/grants, doctor is blocked, revoked cookie clears views", async ({ page, context, browser, baseURL }) => {
  test.skip(process.env.LIVE_API_SMOKE !== "1" || !process.env.LIVE_TEST_EMAIL || !process.env.LIVE_TEST_PASSWORD, "Requires an explicitly provisioned disposable PostgreSQL test backend and admin.");
  const email = `browser-doctor-${Date.now()}-${randomBytes(3).toString("hex")}@example.com`;
  const password = randomBytes(24).toString("base64url");
  await signIn(page, process.env.LIVE_TEST_EMAIL!, process.env.LIVE_TEST_PASSWORD!);
  await page.reload();
  await expect(page.getByLabel("Tài khoản", { exact: true })).toContainText(process.env.LIVE_TEST_EMAIL!);
  const cookie = (await context.cookies()).find((item) => item.name === "aruco_session");
  expect(cookie?.httpOnly).toBe(true);
  expect(cookie?.path).toBe("/api");
  expect(await page.evaluate(() => document.cookie.includes("aruco_session"))).toBe(false);
  await page.getByRole("link", { name: "Quản lý tài khoản", exact: true }).click();
  await page.getByRole("button", { name: "Tạo tài khoản", exact: true }).click();
  const createDialog = page.getByRole("dialog", { name: "Tạo tài khoản" });
  await createDialog.getByLabel("Tên", { exact: true }).fill("Bác sĩ thử nghiệm");
  await page.getByLabel("Email tài khoản").fill(email);
  const passwordInput = page.getByLabel("Mật khẩu ban đầu");
  await passwordInput.evaluate((input, value) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, password);
  await page.getByLabel("Vai trò", { exact: true }).selectOption("doctor");
  await createDialog.getByRole("button", { name: "Tạo tài khoản", exact: true }).click();
  await expect(page.getByRole("status")).toContainText(`Đã tạo tài khoản ${email}.`);
  await expect(createDialog).toBeHidden();
  const doctorContext = await browser.newContext({ baseURL });
  try {
    const doctor = await doctorContext.newPage();
    await signIn(doctor, email, password);
    await doctor.reload();
    await expect(doctor.getByLabel("Tài khoản", { exact: true })).toContainText("Bác sĩ");
    await expect(doctor.getByRole("link", { name: "Quản lý tài khoản", exact: true })).toHaveCount(0);
    await doctor.goto("/admin/users");
    await expect(doctor.getByRole("heading", { name: "Không có quyền truy cập" })).toBeVisible();
    const row = page.getByRole("row").filter({ hasText: email });
    await row.getByLabel(`Vai trò của ${email}`).selectOption("patient");
    const granted = page.waitForResponse((response) => response.request().method() === "PATCH" && response.url().endsWith("/role"));
    await row.getByRole("button", { name: "Lưu vai trò" }).click();
    expect((await granted).status()).toBe(200);
    await expect(row.getByLabel(`Vai trò của ${email}`)).toHaveValue("patient");
    // The old doctor's server session is revoked, not merely hidden in the UI.
    await doctor.reload();
    await expect(doctor).toHaveURL(/\/login$/);
    await expect(doctor.locator(".app-shell")).toHaveCount(0);
    await signIn(doctor, email, password);
    await expect(doctor.getByLabel("Tài khoản", { exact: true })).toContainText("Bệnh nhân");
    expect(await doctor.evaluate(() => JSON.stringify({ ...localStorage, ...sessionStorage }))).toBe("{}");
    await signOut(doctor);
    await doctor.reload();
    await expect(doctor).toHaveURL(/\/login$/);
  } finally {
    await doctorContext.close();
  }
  await signOut(page);
  await page.goto("/history");
  await expect(page).toHaveURL(/\/login$/);
});
