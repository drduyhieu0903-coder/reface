import { test, expect, type Page } from "@playwright/test";

// Dedicated, non-patient fixture canvas and two explicitly provisioned accounts.
// Session/password responses must never be retained in traces.
test.use({ trace: "off" });

async function login(page: Page, email: string, password: string) {
  await page.goto("/login");
  await page.getByLabel("Email", { exact: true }).fill(email);
  await page.getByLabel("Mật khẩu", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Đăng nhập", exact: true }).click();
  await expect(page).toHaveURL(/\/studio$/);
}

async function studio(page: Page) {
  const frame = page.frameLocator(".studio-frame");
  await expect(frame.locator("body > canvas")).toBeVisible();
  await expect(page.locator('[aria-label="Người đang mở canvas"]')).toBeVisible();
  return frame;
}

function requireLiveCanvas() {
  test.skip(process.env.LIVE_API_SMOKE !== "1" || !process.env.LIVE_CANVAS_JOB_ID ||
    !process.env.LIVE_TEST_EMAIL || !process.env.LIVE_TEST_PASSWORD ||
    !process.env.LIVE_TEST_EDITOR_EMAIL || !process.env.LIVE_TEST_EDITOR_PASSWORD,
    "Requires a live stack, a disposable completed canvas and distinct owner/editor accounts.");
}

async function shareWithEditor(page: Page, email: string) {
  await page.getByRole("button", { name: "Chia sẻ", exact: true }).click();
  const existing = page.getByLabel("Quyền của " + email, { exact: true });
  if (await existing.count()) await existing.selectOption("editor");
  else {
    await page.getByLabel("Email", { exact: true }).fill(email);
    await page.getByLabel("Quyền", { exact: true }).selectOption("editor");
    await page.getByRole("button", { name: "Cấp quyền", exact: true }).click();
  }
  await expect(existing).toHaveValue("editor");
  await page.keyboard.press("Escape");
}

test("two editors share marks, undo only their own work and revoke live access", async ({ browser }) => {
  requireLiveCanvas();
  const baseURL = process.env.APP_TEST_URL || "http://127.0.0.1:5173";
  // Keep the 780px Studio and the lower brush paths inside the viewport.
  const viewport = { width: 1440, height: 1100 };
  const ownerContext = await browser.newContext({ baseURL, viewport });
  const editorContext = await browser.newContext({ baseURL, viewport });
  const a = await ownerContext.newPage(), b = await editorContext.newPage();
  const id = process.env.LIVE_CANVAS_JOB_ID!;
  const editorEmail = process.env.LIVE_TEST_EDITOR_EMAIL!;
  try {
    await login(a, process.env.LIVE_TEST_EMAIL!, process.env.LIVE_TEST_PASSWORD!);
    await login(b, editorEmail, process.env.LIVE_TEST_EDITOR_PASSWORD!);
    await a.goto(`/studio/${id}`);
    const af = await studio(a);
    await shareWithEditor(a, editorEmail);
    await b.goto(`/studio/${id}`);
    const bf = await studio(b);
    await expect(a.locator('[aria-label="Người đang mở canvas"] > span')).toHaveCount(2);

    // Pick an actual point on the face, rather than assume the model fills the
    // viewport center. Drawing itself uses the ordinary Studio tools/events.
    const canvas = af.locator("body > canvas");
    const box = await canvas.boundingBox();
    expect(box).not.toBeNull();
    await af.locator("#t-annotation").click();
    let noteCreated = false;
    for (const offset of [0, -0.1, 0.1, -0.2, 0.2]) {
      await canvas.click({ position: { x: box!.width * (0.5 + offset), y: box!.height * 0.5 } });
      if (await af.locator(".annotation-input").count()) { noteCreated = true; break; }
    }
    expect(noteCreated).toBe(true);
    const note = af.locator(".annotation-input").last();
    await note.fill("sẹo cũ");
    await note.press("Tab"); // change commits the annotation update
    await expect(bf.locator('.annotation-input').last()).toHaveValue("sẹo cũ", { timeout: 2000 });

    // Read only the public bridge collector to distinguish strokes from mesh
    // triangles. No websocket or iframe operation is injected by this test.
    const marks = (page: Page) => page.locator(".studio-frame").evaluate((iframe) => {
      const w = (iframe as HTMLIFrameElement).contentWindow as Window & { arucoCollectMarks(): { strokes: unknown[]; annotations: unknown[] } };
      return w.arucoCollectMarks();
    });
    const initialStrokes = (await marks(a)).strokes.length;
    async function draw(page: Page, y: number) {
      const before = (await marks(page)).strokes.length;
      const frame = page.frameLocator(".studio-frame");
      const brush = frame.locator("#t-brush");
      await brush.click();
      if (await frame.locator("#p-auto-area").isChecked()) await frame.locator('label.switch:has(#p-auto-area)').click();
      await expect(frame.locator("#p-auto-area")).not.toBeChecked();
      await expect(brush).toHaveClass(/\bactive\b/);
      const renderer = frame.locator("body > canvas");
      const rect = await renderer.boundingBox();
      expect(rect, "The visible Three.js canvas must have a bounding box").not.toBeNull();
      const startIsClear = await renderer.evaluate((canvas, y) => {
        const bounds = canvas.getBoundingClientRect();
        return canvas.ownerDocument.elementFromPoint(bounds.left + bounds.width * 0.48, bounds.top + bounds.height * y) === canvas;
      }, y);
      expect(startIsClear, "The brush drag must start on the renderer, away from annotation labels and panels").toBe(true);
      await page.mouse.move(rect!.x + rect!.width * 0.48, rect!.y + rect!.height * y);
      await page.mouse.down();
      try {
        for (let step = 1; step <= 12; step++) {
          // onMove ignores samples within 16 ms of the preceding sample.
          await page.waitForTimeout(20);
          await page.mouse.move(rect!.x + rect!.width * (0.48 + 0.05 * step / 12),
            rect!.y + rect!.height * (y + 0.02 * step / 12));
        }
      } finally {
        await page.mouse.up();
      }
      await expect.poll(async () => (await marks(page)).strokes.length, {
        timeout: 2000, message: "Local brush stroke was not created: check pointer targeting and mesh hits before testing sync",
      }).toBe(before + 1);
    }
    await draw(a, 0.62);
    await expect.poll(async () => (await marks(b)).strokes.length, { timeout: 2000 }).toBe(initialStrokes + 1);
    const ownStroke = JSON.stringify((await marks(a)).strokes.at(-1));
    await draw(b, 0.70);
    await expect.poll(async () => (await marks(a)).strokes.length, { timeout: 2000 }).toBe(initialStrokes + 2);
    // Focus the iframe without drawing on the face, then undo only A's stroke.
    await canvas.click({ position: { x: 5, y: 5 } });
    await a.keyboard.press("ControlOrMeta+z");
    await expect.poll(async () => (await marks(b)).strokes.length, { timeout: 2000 }).toBe(initialStrokes + 1);
    await expect.poll(async () => (await marks(a)).strokes.length, { timeout: 2000 }).toBe(initialStrokes + 1);
    expect((await marks(a)).strokes.map(stroke => JSON.stringify(stroke))).not.toContain(ownStroke);
    await expect(bf.locator(".annotation-input").last()).toHaveValue("sẹo cũ");

    await a.getByRole("button", { name: "Chia sẻ", exact: true }).click();
    await a.getByRole("button", { name: `Thu hồi quyền của ${editorEmail}` }).click();
    await expect(b.getByRole("heading", { name: "Không tìm thấy dự án hoặc bạn không có quyền" })).toBeVisible();
  } finally {
    await ownerContext.close(); await editorContext.close();
  }
});

type Camera = { position: number[]; target: number[]; zoom: number };

function readCamera(page: Page) {
  return page.locator(".studio-frame").evaluate(frame => {
    const studio = (frame as HTMLIFrameElement).contentWindow as Window & { arucoCameraState(): Camera };
    return studio.arucoCameraState();
  });
}

function facetCount(page: Page) {
  return page.locator(".studio-frame").evaluate(frame => {
    const studio = (frame as HTMLIFrameElement).contentWindow as (Window & { generateCurrentMeshOBJText?(): string | null }) | null;
    const obj = studio?.generateCurrentMeshOBJText?.();
    return obj ? obj.split("\n").filter(line => line.startsWith("f ")).length : 0;
  });
}

test("exclusive refine publishes the mesh, keeps peer camera and restores v0", async ({ browser }) => {
  requireLiveCanvas();
  test.setTimeout(90000);
  const baseURL = process.env.APP_TEST_URL || "http://127.0.0.1:5173";
  const viewport = { width: 1440, height: 1100 };
  const owner = await browser.newContext({ baseURL, viewport });
  const editor = await browser.newContext({ baseURL, viewport });
  const a = await owner.newPage(), b = await editor.newPage();
  const path = "/studio/" + process.env.LIVE_CANVAS_JOB_ID!;
  const editorEmail = process.env.LIVE_TEST_EDITOR_EMAIL!;
  let allowSave = () => {};
  const holdSave = new Promise<void>(resolve => { allowSave = resolve; });
  try {
    await login(a, process.env.LIVE_TEST_EMAIL!, process.env.LIVE_TEST_PASSWORD!);
    await login(b, editorEmail, process.env.LIVE_TEST_EDITOR_PASSWORD!);
    await a.goto(path);
    const af = await studio(a);
    await shareWithEditor(a, editorEmail);
    await b.goto(path);
    const bf = await studio(b);
    await expect(a.locator('[aria-label="Người đang mở canvas"] > span')).toHaveCount(2);
    const ownerTitle = await a.locator('[aria-label="Người đang mở canvas"] [aria-current="true"]').getAttribute("title");
    const ownerName = ownerTitle!.split(" · ")[0];
    const originalFaces = await facetCount(a);
    expect(originalFaces).toBeGreaterThan(0);
    const initialCamera = await readCamera(b);
    await bf.getByTitle("Xoay camera sang trái").click();
    const expectedX = initialCamera.target[0] +
      (initialCamera.position[0] - initialCamera.target[0]) * Math.cos(Math.PI / 8) +
      (initialCamera.position[2] - initialCamera.target[2]) * Math.sin(Math.PI / 8);
    await expect.poll(async () => Math.abs((await readCamera(b)).position[0] - expectedX)).toBeLessThan(0.01);
    const rotated = await readCamera(b);
    expect(Math.abs(rotated.position[0] - initialCamera.position[0])).toBeGreaterThan(1);
    await af.locator("#t-lighting").click();
    await af.locator("#btn-mode-clay").click();
    await bf.locator("#t-lighting").click();
    await bf.locator("#btn-mode-wire").click();
    const brightness = bf.locator("#light-brightness");
    await brightness.press("End");
    const personalBrightness = await brightness.inputValue();

    // Hold the real PUT briefly so the other browser can observe the lease
    // even when the test mesh can be refined in a single animation frame.
    await a.route("**/studio/project", async route => {
      await holdSave;
      await route.continue();
    });
    const save = a.waitForResponse(response => response.request().method() === "PUT" &&
      response.url().endsWith("/studio/project"));
    await af.locator("#t-refine").click();
    await af.locator("#btn-refine-apply").click();
    await expect(b.getByText(ownerName + " đang chỉnh lưới…", { exact: true })).toBeVisible();
    await expect(bf.locator("#t-refine")).toBeDisabled();
    allowSave();
    const response = await save;
    expect(response.ok()).toBe(true);
    const snapshot = await response.json();
    expect(snapshot.version).toBeGreaterThan(0);
    expect(snapshot.faces).toBeGreaterThan(originalFaces);
    await expect(b.getByText("Bản đã lưu từ Studio", { exact: true })).toBeVisible();
    await expect(bf.locator("#t-refine")).toBeEnabled();
    await expect.poll(() => facetCount(b)).toBe(snapshot.faces);
    await bf.locator("#t-lighting").click();
    await expect(bf.locator("#btn-mode-wire")).toHaveClass(/\bactive\b/);
    await expect(bf.locator("#light-brightness")).toHaveValue(personalBrightness);
    await expect.poll(async () => {
      const current = await readCamera(b);
      return Math.max(...current.position.map((value, i) => Math.abs(value - rotated.position[i])),
        ...current.target.map((value, i) => Math.abs(value - rotated.target[i])), Math.abs(current.zoom - rotated.zoom));
    }).toBeLessThan(0.1);

    await a.getByRole("button", { name: "Lịch sử phiên bản" }).click();
    const history = a.getByRole("dialog", { name: "Lịch sử phiên bản" });
    await expect(history.getByText("Làm mịn", { exact: true })).toBeVisible();
    await history.getByRole("button", { name: "Xem v0" }).click();
    const preview = a.frameLocator('iframe[title="Phiên bản v0"]');
    await expect(preview.locator("body")).toHaveClass(/\baruco-readonly\b/);
    await expect(preview.locator("body > canvas")).toBeVisible();
    await history.getByRole("button", { name: "Danh sách phiên bản" }).click();
    await history.getByRole("button", { name: "Khôi phục v0" }).click();
    const confirmation = a.getByRole("alertdialog", { name: "Khôi phục v0?" });
    await confirmation.getByRole("button", { name: "Khôi phục", exact: true }).click();
    for (const page of [a, b]) {
      await expect(page.getByText("Bản đã lưu từ Studio", { exact: true })).toHaveCount(0);
      await expect.poll(() => facetCount(page)).toBe(originalFaces);
    }
  } finally {
    allowSave();
    await owner.close();
    await editor.close();
  }
});
