import { test, expect, type Page } from "@playwright/test";
import { capturePage } from "./capture";
import { mockCookieAuth } from "./auth-fixture";
// Screenshot checks use deterministic authenticated transport fixtures.

async function mockEmptyApi(page: Page) {
  await mockCookieAuth(page);
  await page.route("**/health", (r) => r.fulfill({ json: { status: "ok" } }));
  await page.route("**/api/v1/capabilities", (r) =>
    r.fulfill({
      json: {
        engines: [
          { id: "cpu", available: true },
          { id: "gpu", available: false },
        ],
      },
    }),
  );
  await page.route("**/api/v1/reconstructions", (r) =>
    r.fulfill({ json: { items: [] } }),
  );
}
async function repeatedHeaderScore(page: Page, png: Buffer) {
  return page.evaluate(async (base64) => {
    const img = new Image();
    img.src = `data:image/png;base64,${base64}`;
    await img.decode();
    const canvas = document.createElement("canvas");
    canvas.width = img.width;
    canvas.height = img.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(img, 0, 0);
    const pixels = ctx.getImageData(0, 0, img.width, img.height).data;
    const ink: { x: number; y: number }[] = [];
    for (let y = 0; y < Math.min(200, img.height); y += 2)
      for (let x = 0; x < img.width; x += 2) {
        const i = (y * img.width + x) * 4;
        if (
          pixels[i] + pixels[i + 1] + pixels[i + 2] < 500 &&
          pixels[i + 3] === 255
        )
          ink.push({ x, y });
      }
    let best = { score: 0, offset: 0 };
    for (let shift = 250; shift < img.height - 200; shift++) {
      let matches = 0;
      for (const { x, y } of ink) {
        const a = (y * img.width + x) * 4,
          b = ((y + shift) * img.width + x) * 4;
        if (
          Math.abs(pixels[a] - pixels[b]) +
            Math.abs(pixels[a + 1] - pixels[b + 1]) +
            Math.abs(pixels[a + 2] - pixels[b + 2]) <
          12
        )
          matches++;
      }
      const score = matches / Math.max(ink.length, 1);
      if (score > best.score) best = { score, offset: shift };
    }
    return best;
  }, png.toString("base64"));
}

test("captured desktop evidence has no repeated top header strip", async ({
  page,
}) => {
  await mockEmptyApi(page);
  await page.emulateMedia({ reducedMotion: "reduce" });
  // Exercise viewport switching that preceded the original fullPage compositor bug.
  await page.setViewportSize({ width: 390, height: 960 });
  await page.goto("/reconstructions");
  await expect(
    page.getByRole("heading", { name: "Tạo dự án đầu tiên" }),
  ).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 960 });
  const png = await capturePage(
    page,
    ".taste-skill/inspect/capture-regression-1440.png",
  );
  const score = await repeatedHeaderScore(page, png);
  expect(
    score.score,
    "Evidence must not tile the page header into its bottom",
  ).toBeLessThan(0.9);
});

test("actual workbench contains one shell and no footer", async ({
  page,
}) => {
  await mockEmptyApi(page);
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/reconstructions");
  await expect(page.locator(".app-shell")).toHaveCount(1);
  await expect(page.locator(".topbar")).toHaveCount(0);
  await expect(page.locator(".brand")).toHaveCount(1);
  await expect(page.locator(".app-footer")).toHaveCount(0);
  await expect(
    page.getByRole("heading", { name: "Ca bệnh", exact: true }),
  ).toHaveCount(1);
  const geometry = await page.evaluate(() => ({
    mainBottom: document.querySelector("main")!.getBoundingClientRect().bottom,
    viewportHeight: window.innerHeight,
  }));
  expect(geometry.mainBottom).toBeGreaterThanOrEqual(geometry.viewportHeight - 1);
  await capturePage(
    page,
    ".taste-skill/inspect/verified-tall-viewport-1440.png",
  );
});
