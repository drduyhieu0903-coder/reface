import { capturePage as captureEvidence } from "./capture";
const capturePage = (page: Page, path: string) => captureEvidence(page, path, [page.locator(".account-menu")]);
import { test, expect, type Page } from "@playwright/test";
// Never retain network traces containing live login passwords or session responses.
test.use({ trace: "off" });
async function liveLogin(page: Page) {
  test.skip(!process.env.LIVE_TEST_EMAIL || !process.env.LIVE_TEST_PASSWORD, "Requires an explicitly provisioned PostgreSQL test account.");
  await page.goto("/login");
  await page.getByLabel("Email", { exact: true }).fill(process.env.LIVE_TEST_EMAIL!);
  await page.getByLabel("Mật khẩu", { exact: true }).evaluate((input, value) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, process.env.LIVE_TEST_PASSWORD!);
  await page.getByRole("button", { name: "Đăng nhập", exact: true }).click();
  await expect(page).toHaveURL(/\/studio$/);
}

test("live API authenticates through Vite proxy without patient fixtures", async ({
  page,
}) => {
  test.skip(
    process.env.LIVE_API_SMOKE !== "1",
    "Run only against explicitly started local backend.",
  );
  await page.emulateMedia({ reducedMotion: "reduce" });
  await liveLogin(page);
  await page.reload(); // HttpOnly session cookie + /me restore the account.
  await expect(page.getByRole("heading", { name: "Ca bệnh", exact: true })).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Ca bệnh", exact: true }),
  ).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  for (const width of [1440, 768, 390]) {
    await page.setViewportSize({ width, height: 960 });
    await capturePage(page, `.taste-skill/inspect/live-workbench-${width}.png`);
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
  }
  await page.setViewportSize({ width: 1440, height: 960 });
  await page
    .getByRole("link", { name: "Marker & bản in", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Cách dùng marker" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Tải PDF" }).first(),
  ).toBeVisible();
  await capturePage(page, ".taste-skill/inspect/live-markers-1440.png");
});
