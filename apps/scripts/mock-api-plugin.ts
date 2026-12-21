// Vite plugin: in-memory fake backend so the UI runs with no API/Docker.
// Enabled by `npm run dev:ui` (vite --mode mock). Any email/password logs in;
// the role comes from the email prefix: admin@… | doctor@… | patient@… (default admin).
import type { Plugin } from "vite";
import type { IncomingMessage, ServerResponse } from "node:http";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const sample = (name: string) => fileURLToPath(new URL(`../../tests/sample_data/${name}`, import.meta.url));
const ago = (m: number) => new Date(Date.now() - m * 60000).toISOString();
type Role = "admin" | "doctor" | "patient";

type MockJob = Record<string, unknown> & { id: string; status: string; progress: number };
const mkJob = (id: string, status: string, extra: Record<string, unknown> = {}): MockJob => ({
  id, status, stage: null, progress: 0, queue_position: null, input_filename: `${id}.mp4`,
  project_name: `Ca mẫu ${id}`, patient_name: "Bệnh nhân mẫu", options: { engine: "cpu", preset: "balanced" },
  can_delete: true, created_at: ago(120), started_at: ago(110), finished_at: null, error: null, ...extra,
});

export function mockApi(): Plugin {
  let jobs: MockJob[] = [
    mkJob("demo-done", "succeeded", { progress: 1, finished_at: ago(90), project_name: "Ca hoàn tất" }),
    mkJob("demo-done-2", "succeeded", { progress: 1, finished_at: ago(300), created_at: ago(360), project_name: "Ca thứ hai" }),
    mkJob("demo-running", "running", { progress: 0.45, stage: "sfm", project_name: "Ca đang chạy" }),
    mkJob("demo-queued", "queued", { queue_position: 1, started_at: null, project_name: "Ca đang chờ" }),
    mkJob("demo-failed", "failed", { error: { code: "no_markers", message: "Không phát hiện marker", detail: null }, finished_at: ago(60), project_name: "Ca lỗi" }),
  ];
  let users = (["admin", "doctor", "patient"] as Role[]).map((r) => ({
    id: `${r}@fixture.invalid`, email: `${r}@fixture.invalid`, name: `Người dùng ${r}`, role: r, is_active: true, created_at: ago(9999),
  }));
  const sheets = [{ name: "aruco_4x4_id0_30mm.png", size_bytes: 20480, url: "x" }];

  const send = (res: ServerResponse, status: number, body?: unknown, type = "application/json") => {
    res.statusCode = status;
    if (body === undefined) return res.end();
    res.setHeader("Content-Type", type);
    res.end(type === "application/json" ? JSON.stringify(body) : (body as Buffer));
  };
  const err = (res: ServerResponse, status: number, code: string, message: string) =>
    send(res, status, { error: { code, message } });
  const readBody = (req: IncomingMessage) =>
    new Promise<string>((ok) => { let s = ""; req.on("data", (c) => (s += c)); req.on("end", () => ok(s)); });
  const cookieRole = (req: IncomingMessage) => /mock_role=(admin|doctor|patient)/.exec(req.headers.cookie || "")?.[1] as Role | undefined;
  const session = (email: string, role: Role) => ({
    user: { id: email, email, name: "Người dùng mẫu", role, is_active: true, created_at: ago(9999) },
    csrf_token: "mock-csrf", expires_at: new Date(Date.now() + 8 * 36e5).toISOString(),
  });

  return {
    name: "mock-api",
    apply: "serve",
    configureServer(server) {
      // Fake worker: running jobs advance and finish so the live states can be watched.
      const tick = setInterval(() => {
        jobs = jobs.map((j) => {
          if (j.status === "running" && j.id !== "demo-running") {
            const p = Math.min(1, j.progress + 0.1);
            return p >= 1 ? { ...j, status: "succeeded", progress: 1, finished_at: ago(0) } : { ...j, progress: p };
          }
          if (j.status === "queued" && j.id !== "demo-queued") return { ...j, status: "running", stage: "sfm", started_at: ago(0), queue_position: null };
          return j;
        });
      }, 2000);
      server.httpServer?.on("close", () => clearInterval(tick));

      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url || "/", "http://x");
        const path = url.pathname;
        const method = (req.method || "GET").toUpperCase();
        if (path === "/health") return send(res, 200, { status: "ok" });
        if (!path.startsWith("/api/")) return next();

        if (path === "/api/auth/login" && method === "POST") {
          const body = JSON.parse((await readBody(req)) || "{}");
          const email = String(body.email || "admin@fixture.invalid");
          const role = (/^(admin|doctor|patient)/.exec(email.toLowerCase())?.[1] || "admin") as Role;
          res.setHeader("Set-Cookie", `mock_role=${role}; Path=/; SameSite=Lax`);
          return send(res, 200, { ...session(email, role), access_token: "mock", token_type: "bearer" });
        }
        if (path === "/api/auth/logout") {
          res.setHeader("Set-Cookie", "mock_role=; Path=/; Max-Age=0");
          return send(res, 204);
        }
        const role = cookieRole(req);
        if (!role) return err(res, 401, "unauthorized", "Chưa đăng nhập");
        if (path === "/api/auth/me") return send(res, 200, session(`${role}@fixture.invalid`, role));

        if (path === "/api/admin/users") {
          if (role !== "admin") return err(res, 403, "forbidden", "Chỉ quản trị viên");
          if (method === "POST") {
            const b = JSON.parse((await readBody(req)) || "{}");
            const u = { id: String(b.email), email: String(b.email), name: b.name ?? null, role: (b.role || "doctor") as Role, is_active: true, created_at: ago(0) };
            users = [...users, u];
            return send(res, 201, u);
          }
          return send(res, 200, { items: users, total: users.length });
        }
        const roleMatch = /^\/api\/admin\/users\/([^/]+)\/role$/.exec(path);
        if (roleMatch) {
          const b = JSON.parse((await readBody(req)) || "{}");
          const id = decodeURIComponent(roleMatch[1]);
          users = users.map((u) => (u.id === id ? { ...u, role: b.role } : u));
          return send(res, 200, users.find((u) => u.id === id));
        }

        if (path === "/api/v1/capabilities")
          return send(res, 200, { engines: [{ id: "cpu", available: true, name: "CPU" }, { id: "gpu", available: false, reason: "Không có GPU (mock)" }] });

        if (path === "/api/v1/markers/sheets") return send(res, 200, { items: sheets });
        if (path.startsWith("/api/v1/markers/sheets/") || (path === "/api/v1/markers" && method === "POST"))
          return send(res, 200, readFileSync(sample("face_model_calibrated_texture.png")), "image/png");

        if (path === "/api/v1/canvases/shared-with-me") return send(res, 200, { items: [] });
        const canvas = /^\/api\/v1\/canvases\/([^/]+)/.exec(path);
        if (canvas) {
          const j = jobs.find((x) => x.id === decodeURIComponent(canvas[1]));
          if (!j) return err(res, 404, "not_found", "Không tìm thấy");
          if (path.endsWith("/versions")) return send(res, 200, { items: [] });
          if (path.endsWith("/shares")) return send(res, 200, { items: [] });
          return send(res, 200, { id: j.id, project_name: j.project_name, status: j.status, role: "owner", owner_name: "Người dùng mẫu", created_at: j.created_at, can_delete: true });
        }

        if (path === "/api/v1/reconstructions") {
          if (method === "POST") {
            await readBody(req);
            const id = `new-${Date.now().toString(36)}`;
            const j = mkJob(id, "queued", { queue_position: 1, started_at: null, project_name: null });
            jobs = [j, ...jobs];
            return send(res, 201, j);
          }
          return send(res, 200, { items: jobs });
        }
        const rec = /^\/api\/v1\/reconstructions\/([^/]+)(?:\/(files|cancel))?(?:\/(.+))?$/.exec(path);
        if (rec) {
          const id = decodeURIComponent(rec[1]);
          const j = jobs.find((x) => x.id === id);
          if (!j) return err(res, 404, "not_found", "Không tìm thấy");
          if (rec[2] === "cancel") {
            jobs = jobs.map((x) => (x.id === id ? { ...x, status: "cancelled", finished_at: ago(0) } : x));
            return send(res, 204);
          }
          if (rec[2] === "files") {
            if (rec[3]) {
              const name = decodeURIComponent(rec[3]);
              if (name.endsWith(".obj")) return send(res, 200, readFileSync(sample("face_model_calibrated.obj")), "text/plain");
              if (name.endsWith(".png")) return send(res, 200, readFileSync(sample("face_model_calibrated_texture.png")), "image/png");
              return send(res, 200, Buffer.from("mock"), "application/octet-stream");
            }
            return send(res, 200, { items: j.status === "succeeded" ? [
              { name: "face_model.obj", size_bytes: 2_400_000, url: "x" },
              { name: "face_model_texture.png", size_bytes: 1_100_000, url: "x" },
              { name: "result.zip", size_bytes: 5_200_000, url: "x" },
            ] : [] });
          }
          if (method === "DELETE") { jobs = jobs.filter((x) => x.id !== id); return send(res, 204); }
          return send(res, 200, j);
        }

        // Anything else: empty list rather than a 502 from a missing proxy target.
        return send(res, 200, { items: [] });
      });
    },
  };
}
