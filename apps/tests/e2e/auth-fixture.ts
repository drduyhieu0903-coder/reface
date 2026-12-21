import { expect, type Page } from "@playwright/test";

// Deterministic network fixtures only. No production fallback or real patient data.
export type FixtureRole = "admin" | "doctor" | "patient";
export function fixtureUser(role: FixtureRole = "doctor", email = `${role}@fixture.invalid`) {
  return { id: email, email, name: null as string | null, role, is_active: true, created_at: "2026-01-01T00:00:00Z" };
}
export async function mockCookieAuth(page: Page, options: { authenticated?: boolean; role?: FixtureRole } = {}) {
  let user = fixtureUser(options.role || "doctor");
  let revoked = false;
  const base = new URL(process.env.APP_TEST_URL || "http://127.0.0.1:5173");
  const cookie = "aruco_session=fixture-cookie; Path=/api; HttpOnly; SameSite=Lax";
  const session = () => ({ user, csrf_token: "fixture-csrf", expires_at: new Date(Date.now() + 3600000).toISOString() });
  if (options.authenticated !== false) await page.context().addCookies([{ name: "aruco_session", value: "fixture-cookie", domain: base.hostname, path: "/api", httpOnly: true, sameSite: "Lax" }]);
  await page.route("**/api/auth/me", (route) => {
    const hasCookie = route.request().headers().cookie?.includes("aruco_session=fixture-cookie");
    return route.fulfill(hasCookie && !revoked ? { json: session() } : { status: 401, json: { error: { code: "unauthorized", message: "Session required" } } });
  });
  await page.route("**/api/auth/login", (route) => {
    const body = route.request().postDataJSON();
    if (body.password !== "fixture-password") return route.fulfill({ status: 401, json: { error: { code: "invalid_credentials", message: "Invalid credentials" } } });
    const role: FixtureRole = body.email.startsWith("admin") ? "admin" : body.email.startsWith("patient") ? "patient" : "doctor";
    user = fixtureUser(role, body.email); revoked = false;
    return route.fulfill({ headers: { "set-cookie": cookie }, json: { ...session(), access_token: "fixture-token-never-store", token_type: "bearer" } });
  });
  await page.route("**/api/auth/logout", (route) => {
    expect(route.request().headers()["x-csrf-token"]).toBe("fixture-csrf");
    revoked = true;
    return route.fulfill({ status: 204, headers: { "set-cookie": "aruco_session=; Path=/api; HttpOnly; SameSite=Lax; Max-Age=0" } });
  });
  return { getUser: () => user, revoke: () => { revoked = true; }, setRole: (role: FixtureRole) => { user = { ...user, role }; } };
}
export async function mockClinicalApi(page: Page) {
  await page.route("**/health", (route) => route.fulfill({ json: { status: "ok" } }));
  await page.route("**/api/v1/capabilities", (route) => route.fulfill({ json: { engines: [{ id: "cpu", available: true }, { id: "gpu", available: false, reason: "CUDA unavailable in browser fixture" }] } }));
  await page.route("**/api/v1/reconstructions", (route) => route.fulfill({ json: { items: [] } }));
}
