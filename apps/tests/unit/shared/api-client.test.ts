import { describe, it, expect, vi } from "vitest";
import { request, abortApiRequests, setCsrfToken, json, ApiError } from "@/shared/api/client";
import { filePath } from "@/shared/api/jobs";
import { uploadName } from "@/features/reconstruction/create-job";
describe("authenticated API client", () => {
  it("uses the current server even when obsolete connection settings are stored", async () => {
    sessionStorage.setItem(
      "aruco.connection",
      JSON.stringify({ baseUrl: "http://localhost:8000/", key: "secret" }),
    );
    const mock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response('{"items":[]}', { status: 200 }));
    expect(await json("/api/v1/reconstructions")).toEqual({ items: [] });
    expect(mock.mock.calls[0][0]).toBe(
      "/api/v1/reconstructions",
    );
    expect(
      new Headers(mock.mock.calls[0][1]?.headers).get("Authorization"),
    ).toBeNull();
    expect(mock.mock.calls[0][1]?.credentials).toBe("include");
  });
  it("uses same origin with no Authorization header", async () => {
    const mock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("{}"));
    await request("/health");
    expect(mock.mock.calls[0][0]).toBe("/health");
    expect(
      new Headers(mock.mock.calls[0][1]?.headers).has("Authorization"),
    ).toBe(false);
  });
  it("preserves structured backend error messages", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          error: {
            code: "engine_unavailable",
            message: "GPU không khả dụng",
            detail: { reason: "no CUDA" },
          },
        }),
        { status: 503 },
      ),
    );
    await expect(request("/api/v1/reconstructions")).rejects.toMatchObject({
      status: 503,
      code: "engine_unavailable",
      message: "GPU không khả dụng",
    });
  });
  it("handles non-JSON proxy errors", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("upstream unavailable", { status: 502 }),
    );
    await expect(request("/health")).rejects.toBeInstanceOf(ApiError);
  });
  it("rejects an old response body after switching account", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response('{"patient":"old-account"}'),
    );
    const response = await request("/api/v1/reconstructions");
    abortApiRequests();
    await expect(response.json()).rejects.toMatchObject({ name: "AbortError" });
  });
  it("aborts pending transport on account switch", async () => {
    let signal: AbortSignal | undefined;
    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => {
      signal = init?.signal as AbortSignal;
      return new Promise((_resolve, reject) =>
        signal?.addEventListener("abort", () =>
          reject(new DOMException("aborted", "AbortError")),
        ),
      );
    });
    const promise = request("/api/v1/reconstructions");
    abortApiRequests();
    expect(signal?.aborted).toBe(true);
    await expect(promise).rejects.toMatchObject({ name: "AbortError" });
  });
  it("adds in-memory CSRF only to cookie API mutations, never login or URLs", async () => {
    setCsrfToken("fixture-csrf");
    const mock = vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response("{}"));
    for (const method of ["POST", "PUT", "PATCH", "DELETE"]) {
      await (await request("/api/admin/users", { method })).json();
      expect(new Headers(mock.mock.lastCall?.[1]?.headers).get("X-CSRF-Token")).toBe("fixture-csrf");
    }
    for (const [path, method] of [["/api/auth/login", "POST"], ["/api/auth/me", "GET"], ["/health", "POST"]]) {
      await (await request(path, { method })).json();
      expect(new Headers(mock.mock.lastCall?.[1]?.headers).has("X-CSRF-Token")).toBe(false);
    }
    expect(JSON.stringify(mock.mock.calls.map(([url]) => url))).not.toContain("fixture-csrf");
    setCsrfToken(null);
  });
  it("expires on current protected 401 but not 403 or rejected login", async () => {
    const expired = vi.fn();
    window.addEventListener("auth-expired", expired);
    const mock = vi.spyOn(globalThis, "fetch");
    for (const [path, status] of [["/api/admin/users", 403], ["/api/auth/login", 401], ["/api/auth/me", 401]] as const) {
      mock.mockResolvedValueOnce(new Response("{}", { status }));
      await expect(request(path)).rejects.toBeInstanceOf(ApiError);
    }
    expect(expired).toHaveBeenCalledTimes(1);
    window.removeEventListener("auth-expired", expired);
  });
  it("does not expire a new account from an old error body", async () => {
    let finish!: (value: unknown) => void;
    const response = new Response("{}", { status: 401 });
    vi.spyOn(response, "json").mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    vi.spyOn(globalThis, "fetch").mockResolvedValue(response);
    const expired = vi.fn();
    window.addEventListener("auth-expired", expired);
    const pending = request("/api/auth/me");
    await Promise.resolve();
    abortApiRequests(); finish({});
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    expect(expired).not.toHaveBeenCalled();
    window.removeEventListener("auth-expired", expired);
  });
  it("encodes protected file names", () => {
    expect(filePath("job", "a b.obj")).toBe(
      "/api/v1/reconstructions/job/files/a%20b.obj",
    );
  });
});
describe("video upload name", () => {
  it("keeps names with a supported extension, case-insensitively", () => {
    expect(uploadName({ name: "IMG_0042.MOV", type: "video/quicktime" })).toBe("IMG_0042.MOV");
    expect(uploadName({ name: "VID_20261113.mp4", type: "" })).toBe("VID_20261113.mp4");
  });
  it("derives the extension from the MIME type when a phone picker omits it", () => {
    expect(uploadName({ name: "capturedvideo", type: "video/quicktime" })).toBe("capturedvideo.mov");
    expect(uploadName({ name: "", type: "video/mp4" })).toBe("video.mp4");
  });
  it("rejects unsupported videos", () => {
    expect(uploadName({ name: "clip.webm", type: "video/webm" })).toBeUndefined();
    expect(uploadName({ name: "clip", type: "" })).toBeUndefined();
  });
});
