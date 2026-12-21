// UI-only dev: opens Chrome against the Vite dev server with the API mocked in-browser.
// No backend/Docker. Starts Vite itself if needed. Usage: npm run dev:mock [-- admin|doctor|patient]
import { chromium } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { spawn, execSync } from "node:child_process";

const role = ["admin", "doctor", "patient"].includes(process.argv[2]) ? process.argv[2] : "admin";
const url = process.env.APP_URL || "http://127.0.0.1:5173";
const objPath = fileURLToPath(new URL("../../tests/sample_data/face_model_calibrated.obj", import.meta.url));

const ago = (m) => new Date(Date.now() - m * 60000).toISOString();
const job = (id, status, extra = {}) => ({
  id, status, stage: null, progress: 0, queue_position: null, input_filename: `${id}.mp4`,
  project_name: `Ca mẫu ${id}`, patient_name: "Bệnh nhân mẫu", options: { engine: "cpu", preset: "balanced" }, can_delete: true,
  created_at: ago(120), started_at: ago(110), finished_at: null, error: null, ...extra,
});
const jobs = [
  job("demo-done", "succeeded", { progress: 1, finished_at: ago(90) }),
  job("demo-running", "running", { progress: 0.45, stage: "sfm" }),
  job("demo-queued", "queued", { queue_position: 1, started_at: null }),
  job("demo-failed", "failed", { error: { code: "no_markers", message: "Không phát hiện marker", detail: null }, finished_at: ago(60) }),
];

const user = { id: `${role}@fixture.invalid`, email: `${role}@fixture.invalid`, name: "Người dùng mẫu", role, is_active: true, created_at: ago(9999) };
const session = () => ({ user, csrf_token: "mock-csrf", expires_at: new Date(Date.now() + 36e5).toISOString() });

// Start Vite ourselves unless it is already running.
const up = () => fetch(url).then(() => true, () => false);
let vite = null;
if (!(await up())) {
  vite = spawn("npm run dev", { shell: true, stdio: "inherit", cwd: fileURLToPath(new URL("..", import.meta.url)) });
  for (let i = 0; i < 60 && !(await up()); i++) await new Promise((r) => setTimeout(r, 500));
  if (!(await up())) { console.error("Vite did not start."); process.exit(1); }
}
const stopVite = () => { if (vite?.pid) try { execSync(`taskkill /pid ${vite.pid} /T /F`, { stdio: "ignore" }); } catch {} };
process.on("SIGINT", () => { stopVite(); process.exit(0); });

const browser = await chromium.launch({ channel: "chrome", headless: false });
const page = await (await browser.newContext({ viewport: null })).newPage();

// Playwright checks the LAST registered route first: catch-all goes first.
await page.route("**/api/v1/**", (r) => r.fulfill({ json: { items: [] } }));
await page.route("**/health", (r) => r.fulfill({ json: { status: "ok" } }));
await page.route("**/api/auth/me", (r) => r.fulfill({ json: session() }));
await page.route("**/api/auth/login", (r) => r.fulfill({ json: { ...session(), access_token: "mock", token_type: "bearer" } }));
await page.route("**/api/auth/logout", (r) => r.fulfill({ status: 204 }));
await page.route("**/api/admin/users*", (r) => r.fulfill({ json: { items: [user], total: 1 } }));
await page.route("**/api/v1/capabilities", (r) => r.fulfill({ json: { engines: [{ id: "cpu", available: true }, { id: "gpu", available: false, reason: "Không có GPU (mock)" }] } }));
await page.route(/\/api\/v1\/reconstructions(\?.*)?$/, (r) => r.fulfill({ json: { items: jobs } }));
await page.route(/\/api\/v1\/reconstructions\/([^/?]+)$/, (r) => {
  const id = decodeURIComponent(r.request().url().split("/").pop().split("?")[0]);
  const j = jobs.find((x) => x.id === id);
  return r.fulfill(j ? { json: j } : { status: 404, json: { error: { code: "not_found", message: "Không tìm thấy" } } });
});
await page.route(/\/reconstructions\/[^/]+\/files$/, (r) => r.fulfill({ json: { items: [{ name: "face_model.obj", size_bytes: 1, url: "x" }] } }));
await page.route(/\/reconstructions\/[^/]+\/files\/.+\.obj/, async (r) => r.fulfill({ contentType: "text/plain", body: await readFile(objPath) }));

await page.goto(url);
console.log(`Mock UI open at ${url} as ${role}. Close the Chrome window to exit.`);
await new Promise((res) => browser.on("disconnected", res));
stopVite();
