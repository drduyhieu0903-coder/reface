import type { Locator, Page } from "@playwright/test";

/** Capture one compositor viewport, not Chrome's fullPage tile stitching.
 * Resizing repeatedly then fullPage-capturing a fixed sidebar produced a
 * pixel-perfect repeated header at y873 even though the DOM had one shell.
 */
export async function capturePage(page: Page, path: string, mask: Locator[] = []) {
  const original = page.viewportSize();
  if (!original) throw new Error("Screenshot requires a fixed viewport.");
  await page.evaluate(async () => {
    await document.fonts.ready;
    window.scrollTo(0, 0);
  });
  const height = await page.evaluate(
    () => document.documentElement.scrollHeight,
  );
  try {
    await page.setViewportSize({
      width: original.width,
      height: Math.max(original.height, height),
    });
    await page.evaluate(
      () =>
        new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)),
        ),
    );
    return await page.screenshot({
      path,
      fullPage: false,
      animations: "disabled",
      mask,
    });
  } finally {
    await page.setViewportSize(original);
  }
}
