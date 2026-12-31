// Shared HTTP client: cookie auth, CSRF, abort-on-session-change, upload progress.
import { tx } from "@/shared/i18n/locale";
import { appPath, getAppBasepath } from "@/shared/lib/basepath";
let csrfToken: string | null = null;
export function setCsrfToken(value: string | null) {
  csrfToken = value;
}
export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public detail?: unknown,
  ) {
    super(message);
  }
}
let requestGeneration = 0;
const pendingRequests = new Set<AbortController>();
let cachedDirectTunnel: { httpOrigin: string; ticket: string; expiresAt: number } | null = null;
const DIRECT_TUNNEL_CACHE_MS = 180_000;

export function invalidateDirectTunnel() {
  cachedDirectTunnel = null;
}

export function abortApiRequests() {
  requestGeneration += 1;
  cachedDirectTunnel = null;
  pendingRequests.forEach((controller) => controller.abort());
  pendingRequests.clear();
}
const SAFE_ORIGIN_RE = /^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)+(:\d+)?$/i;
const DIRECT_BODY_THRESHOLD_BYTES = 3_000_000;
const CHUNKED_VIDEO_THRESHOLD_BYTES = 75 * 1024 * 1024;
const CHUNKED_DICOM_DIRECT_THRESHOLD_BYTES = 35 * 1024 * 1024;
const CHUNKED_DICOM_EDGE_THRESHOLD_BYTES = 3 * 1024 * 1024;
const EDGE_CHUNK_BYTES = 3 * 1024 * 1024;
const DEFAULT_CHUNK_BYTES = 25 * 1024 * 1024;
const REQUEST_RETRY_DELAYS_MS = [900, 1800];
const UPLOAD_RETRY_DELAYS_MS = [1200, 2400];

function isTransientGatewayError(status: number, code?: string): boolean {
  return (status === 502 || status === 503 || status === 504) && code !== "engine_unavailable";
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Request cancelled", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Request cancelled", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function isLocalOrTestHost(host: string): boolean {
  if (!host) return true;
  const h = host.split(":")[0].toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "[::1]" || h === "test";
}

async function resolveDirectTunnel(signal?: AbortSignal): Promise<{ httpOrigin: string; ticket: string } | null> {
  if (typeof window === "undefined" || isLocalOrTestHost(window.location.host)) return null;
  if (cachedDirectTunnel && Date.now() < cachedDirectTunnel.expiresAt) {
    return { httpOrigin: cachedDirectTunnel.httpOrigin, ticket: cachedDirectTunnel.ticket };
  }
  const generation = requestGeneration;
  try {
    const res = await request("/api/auth/direct-ticket", { method: "POST", signal });
    const data = (await res.json()) as { ticket?: unknown; http_origin?: unknown };
    const ticket = typeof data.ticket === "string" ? data.ticket.trim() : "";
    let httpOrigin = typeof data.http_origin === "string" ? data.http_origin.trim().replace(/\/+$/, "") : "";
    if (!ticket) return null;
    if (!httpOrigin) {
      const tRes = await fetch(`${appPath("/tunnel.json")}?_t=${Date.now()}`, {
        cache: "no-store",
        credentials: "omit",
        signal,
      });
      if (tRes.ok) {
        const tData = (await tRes.json()) as { http_origin?: unknown };
        httpOrigin = typeof tData.http_origin === "string" ? tData.http_origin.trim().replace(/\/+$/, "") : "";
      }
    }
    if (!httpOrigin || !SAFE_ORIGIN_RE.test(httpOrigin)) return null;
    if (generation === requestGeneration) {
      cachedDirectTunnel = { httpOrigin, ticket, expiresAt: Date.now() + DIRECT_TUNNEL_CACHE_MS };
    }
    return { httpOrigin, ticket };
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    return null;
  }
}

/**
 * Fetch large read responses (e.g. 2-5 MB Studio 3D HTML) straight from the live
 * backend tunnel using a short-lived Bearer ticket, bypassing Vercel Edge rewrite
 * buffering/throttling (up to 30-50x faster). Falls back seamlessly to `request()`.
 */
export async function requestDirect(path: string, init: RequestInit = {}): Promise<Response> {
  if (typeof window === "undefined" || isLocalOrTestHost(window.location.host) || !path.startsWith("/api/")) {
    return request(path, init);
  }
  const generation = requestGeneration;
  const direct = await resolveDirectTunnel(init.signal ?? undefined);
  if (!direct || generation !== requestGeneration) {
    return request(path, init);
  }
  try {
    const headers = new Headers(init.headers);
    headers.delete("X-CSRF-Token");
    headers.set("Authorization", `Bearer ${direct.ticket}`);
    const response = await fetch(`${direct.httpOrigin}${path}`, {
      ...init,
      headers,
      credentials: "omit",
      signal: init.signal,
    });
    if (generation !== requestGeneration) {
      throw new DOMException("Session changed", "AbortError");
    }
    if (response.ok) return response;
    if (response.status === 401 || isTransientGatewayError(response.status)) {
      invalidateDirectTunnel();
    }
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    invalidateDirectTunnel();
  }
  return request(path, init);
}

export async function request(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const headers = new Headers(init.headers);
  // Browser authentication is exclusively the HttpOnly session cookie.
  headers.delete("Authorization");
  headers.delete("X-CSRF-Token");
  const method = (init.method || "GET").toUpperCase();
  const isLargeBody =
    typeof window !== "undefined" &&
    !isLocalOrTestHost(window.location.host) &&
    path.startsWith("/api/") &&
    ["POST", "PUT", "PATCH"].includes(method) &&
    typeof init.body === "string" &&
    init.body.length > DIRECT_BODY_THRESHOLD_BYTES;
  if (
    path.startsWith("/api/") &&
    path !== "/api/auth/login" &&
    ["POST", "PUT", "PATCH", "DELETE"].includes(method) &&
    csrfToken
  ) headers.set("X-CSRF-Token", csrfToken);
  const controller = new AbortController();
  const generation = requestGeneration;
  const externalAbort = () => controller.abort();
  if (init.signal?.aborted) controller.abort();
  init.signal?.addEventListener("abort", externalAbort, { once: true });
  pendingRequests.add(controller);
  const release = () => {
    pendingRequests.delete(controller);
    init.signal?.removeEventListener("abort", externalAbort);
  };
  const base = getAppBasepath();
  if (base === "/app" && path.startsWith("/api/")) {
    headers.set("X-Reco-Basepath", "/app");
  }
  let targetUrl = base === "/app" ? appPath(path, base) : path;
  let credentials: RequestCredentials = "include";
  if (isLargeBody) {
    const direct = await resolveDirectTunnel(controller.signal);
    if (direct) {
      targetUrl = `${direct.httpOrigin}${path}`;
      credentials = "omit";
      headers.delete("X-CSRF-Token");
      headers.set("Authorization", `Bearer ${direct.ticket}`);
    }
  }
  const canRetry =
    method === "GET" || method === "HEAD" || path === "/api/auth/direct-ticket";
  const maxRetries = canRetry ? REQUEST_RETRY_DELAYS_MS.length : 0;
  let response!: Response;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      response = await fetch(targetUrl, {
        ...init,
        headers,
        credentials,
        signal: controller.signal,
      });
      if (generation !== requestGeneration)
        throw new DOMException("Session changed", "AbortError");
    } catch (error) {
      release();
      throw error;
    }
    if (response.ok) break;
    let body: Record<string, unknown> = {};
    try {
      body = await response.json();
    } catch {
      /* non-JSON proxy errors */
    }
    if (generation !== requestGeneration || controller.signal.aborted) {
      release();
      throw new DOMException("Session changed", "AbortError");
    }
    const error = (body.error || {}) as Record<string, unknown>;
    const code = String(error.code || "http_error");
    if (attempt < maxRetries && isTransientGatewayError(response.status, code)) {
      try {
        await sleepWithAbort(REQUEST_RETRY_DELAYS_MS[attempt], controller.signal);
      } catch (abortErr) {
        release();
        throw abortErr;
      }
      if (generation !== requestGeneration) {
        release();
        throw new DOMException("Session changed", "AbortError");
      }
      continue;
    }
    release();
    if (
      response.status === 401 &&
      path.startsWith("/api/") &&
      path !== "/api/auth/login"
    ) window.dispatchEvent(new Event("auth-expired"));
    throw new ApiError(
      response.status,
      code,
      String(
        error.message ||
          tx(`Request failed (${response.status}). Please try again.`, `Yêu cầu thất bại (${response.status}). Vui lòng thử lại sau.`),
      ),
      error.detail || body.detail,
    );
  }
  if (!response.body) release();
  // Keep streaming bodies abortable until a consumer finishes reading them.
  // The generation check also protects mocked/cached responses that ignore AbortSignal.
  for (const method of [
    "json",
    "blob",
    "arrayBuffer",
    "text",
    "formData",
  ] as const) {
    const consume = response[method].bind(response);
    Object.defineProperty(response, method, {
      configurable: true,
      value: async () => {
        try {
          const value = await consume();
          if (generation !== requestGeneration || controller.signal.aborted)
            throw new DOMException("Session changed", "AbortError");
          return value;
        } finally {
          release();
        }
      },
    });
  }
  return response;
}
export async function json<T>(path: string, init?: RequestInit): Promise<T> {
  return (await request(path, init)).json();
}
export type UploadProgress = { loaded: number; total: number };
/**
 * POST a form with upload progress (fetch cannot report it). Same session rules as
 * `request`: cookie auth, CSRF header, aborted when the session changes, ApiError on
 * failure, "auth-expired" on 401.
 */
function sendXhr<T>(
  method: "POST" | "PUT",
  url: string,
  payload: FormData | Blob,
  {
    headers = {},
    withCredentials = true,
    generation,
    signal,
    onProgress,
  }: {
    headers?: Record<string, string>;
    withCredentials?: boolean;
    generation: number;
    signal?: AbortSignal;
    onProgress?: (progress: UploadProgress) => void;
  },
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const controller = new AbortController();
    const abort = () => controller.abort();
    const release = () => {
      pendingRequests.delete(controller);
      signal?.removeEventListener("abort", abort);
    };
    const aborted = () => {
      release();
      reject(new DOMException("Upload cancelled", "AbortError"));
    };
    if (signal?.aborted) return aborted();
    pendingRequests.add(controller);
    signal?.addEventListener("abort", abort, { once: true });
    controller.signal.addEventListener("abort", () => xhr.abort(), { once: true });
    xhr.open(method, url);
    xhr.withCredentials = withCredentials;
    xhr.responseType = "text";
    for (const [key, value] of Object.entries(headers)) {
      xhr.setRequestHeader(key, value);
    }
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress?.({ loaded: event.loaded, total: event.total });
    };
    xhr.onabort = aborted;
    xhr.onerror = () => {
      release();
      reject(new TypeError(tx("Connection lost during upload. Check your network and try again.", "Mất kết nối khi tải video. Kiểm tra mạng rồi thử lại.")));
    };
    xhr.onload = () => {
      release();
      if (generation !== requestGeneration) return reject(new DOMException("Session changed", "AbortError"));
      let parsed: Record<string, unknown> = {};
      try {
        parsed = xhr.responseText ? JSON.parse(xhr.responseText) : {};
      } catch {
        /* non-JSON proxy errors */
      }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(parsed as T);
      if (xhr.status === 401) window.dispatchEvent(new Event("auth-expired"));
      const error = (parsed.error || {}) as Record<string, unknown>;
      reject(new ApiError(
        xhr.status,
        String(error.code || "http_error"),
        String(error.message || tx(`Request failed (${xhr.status}). Please try again.`, `Yêu cầu thất bại (${xhr.status}). Vui lòng thử lại sau.`)),
        error.detail || parsed.detail,
      ));
    };
    xhr.send(payload);
  });
}

async function uploadChunkedVideo<T>(
  direct: { httpOrigin: string; ticket: string },
  body: FormData,
  file: File,
  generation: number,
  signal?: AbortSignal,
  onProgress?: (progress: UploadProgress) => void,
): Promise<T> {
  const authHeaders = { Authorization: `Bearer ${direct.ticket}` };
  const initRes = await fetch(`${direct.httpOrigin}/api/v1/reconstructions/chunked/init`, {
    method: "POST",
    credentials: "omit",
    headers: { ...authHeaders, "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: file.name,
      size: file.size,
      options: String(body.get("options") || "{}"),
      project_name: String(body.get("project_name") || ""),
      patient_name: String(body.get("patient_name") || ""),
    }),
    signal,
  });
  if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
  if (!initRes.ok) {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = await initRes.json();
    } catch {
      /* ignore non-JSON */
    }
    if (initRes.status === 401) window.dispatchEvent(new Event("auth-expired"));
    const error = (parsed.error || {}) as Record<string, unknown>;
    throw new ApiError(
      initRes.status,
      String(error.code || "http_error"),
      String(error.message || tx(`Request failed (${initRes.status}). Please try again.`, `Yêu cầu thất bại (${initRes.status}). Vui lòng thử lại sau.`)),
      error.detail || parsed.detail,
    );
  }
  const initData = (await initRes.json()) as { upload_id: string; chunk_bytes?: number };
  const chunkBytes = Math.max(1024 * 1024, initData.chunk_bytes || DEFAULT_CHUNK_BYTES);
  for (let offset = 0; offset < file.size; offset += chunkBytes) {
    const slice = file.slice(offset, Math.min(offset + chunkBytes, file.size));
    await sendXhr<{ received: number }>(
      "PUT",
      `${direct.httpOrigin}/api/v1/reconstructions/chunked/${encodeURIComponent(initData.upload_id)}?offset=${offset}`,
      slice,
      {
        headers: { ...authHeaders, "Content-Type": "application/octet-stream" },
        withCredentials: false,
        generation,
        signal,
        onProgress: (ev) => onProgress?.({ loaded: offset + ev.loaded, total: file.size }),
      },
    );
  }
  const completeRes = await fetch(
    `${direct.httpOrigin}/api/v1/reconstructions/chunked/${encodeURIComponent(initData.upload_id)}/complete`,
    {
      method: "POST",
      credentials: "omit",
      headers: authHeaders,
      signal,
    },
  );
  if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
  if (!completeRes.ok) {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = await completeRes.json();
    } catch {
      /* ignore non-JSON */
    }
    if (completeRes.status === 401) window.dispatchEvent(new Event("auth-expired"));
    const error = (parsed.error || {}) as Record<string, unknown>;
    throw new ApiError(
      completeRes.status,
      String(error.code || "http_error"),
      String(error.message || tx(`Request failed (${completeRes.status}). Please try again.`, `Yêu cầu thất bại (${completeRes.status}). Vui lòng thử lại sau.`)),
      error.detail || parsed.detail,
    );
  }
  return (await completeRes.json()) as T;
}

async function uploadChunkedMeshes<T>(
  direct: { httpOrigin: string; ticket: string },
  body: FormData,
  files: File[],
  generation: number,
  signal?: AbortSignal,
  onProgress?: (progress: UploadProgress) => void,
): Promise<T> {
  const authHeaders = { Authorization: `Bearer ${direct.ticket}` };
  const totalBytes = files.reduce((sum, f) => sum + f.size, 0);
  const initRes = await fetch(`${direct.httpOrigin}/api/v1/reconstructions/import-meshes/chunked/init`, {
    method: "POST",
    credentials: "omit",
    headers: { ...authHeaders, "Content-Type": "application/json" },
    body: JSON.stringify({
      files: files.map((f) => ({ filename: f.name, size: f.size })),
      project_name: String(body.get("project_name") || ""),
      patient_name: String(body.get("patient_name") || ""),
      model_type: String(body.get("model_type") || "auto"),
      unit: String(body.get("unit") || "auto"),
      orientation: String(body.get("orientation") || "auto"),
    }),
    signal,
  });
  if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
  if (!initRes.ok) {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = await initRes.json();
    } catch {
      /* ignore non-JSON */
    }
    if (initRes.status === 401) window.dispatchEvent(new Event("auth-expired"));
    const error = (parsed.error || {}) as Record<string, unknown>;
    throw new ApiError(
      initRes.status,
      String(error.code || "http_error"),
      String(error.message || tx(`Request failed (${initRes.status}). Please try again.`, `Yêu cầu thất bại (${initRes.status}). Vui lòng thử lại sau.`)),
      error.detail || parsed.detail,
    );
  }
  const initData = (await initRes.json()) as { upload_id: string; chunk_bytes?: number };
  const chunkBytes = Math.max(1024 * 1024, initData.chunk_bytes || DEFAULT_CHUNK_BYTES);
  let completedFilesBytes = 0;
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    for (let offset = 0; offset < file.size; offset += chunkBytes) {
      const slice = file.slice(offset, Math.min(offset + chunkBytes, file.size));
      await sendXhr<{ received: number }>(
        "PUT",
        `${direct.httpOrigin}/api/v1/reconstructions/import-meshes/chunked/${encodeURIComponent(initData.upload_id)}/${i}?offset=${offset}`,
        slice,
        {
          headers: { ...authHeaders, "Content-Type": "application/octet-stream" },
          withCredentials: false,
          generation,
          signal,
          onProgress: (ev) => onProgress?.({ loaded: completedFilesBytes + offset + ev.loaded, total: totalBytes }),
        },
      );
    }
    completedFilesBytes += file.size;
  }
  const completeRes = await fetch(
    `${direct.httpOrigin}/api/v1/reconstructions/import-meshes/chunked/${encodeURIComponent(initData.upload_id)}/complete`,
    {
      method: "POST",
      credentials: "omit",
      headers: authHeaders,
      signal,
    },
  );
  if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
  if (!completeRes.ok) {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = await completeRes.json();
    } catch {
      /* ignore non-JSON */
    }
    if (completeRes.status === 401) window.dispatchEvent(new Event("auth-expired"));
    const error = (parsed.error || {}) as Record<string, unknown>;
    throw new ApiError(
      completeRes.status,
      String(error.code || "http_error"),
      String(error.message || tx(`Request failed (${completeRes.status}). Please try again.`, `Yêu cầu thất bại (${completeRes.status}). Vui lòng thử lại sau.`)),
      error.detail || parsed.detail,
    );
  }
  return (await completeRes.json()) as T;
}

async function uploadChunkedDicom<T>(
  origin: string,
  authHeaders: Record<string, string>,
  withCredentials: boolean,
  body: FormData,
  file: File,
  chunkMaxBytes: number,
  generation: number,
  signal?: AbortSignal,
  onProgress?: (progress: UploadProgress) => void,
): Promise<T> {
  const base = !origin ? getAppBasepath() : "";
  const urlFor = (p: string) => (origin ? `${origin}${p}` : base === "/app" ? appPath(p, base) : p);
  const credentials: RequestCredentials = withCredentials ? "include" : "omit";
  const reqHeaders: Record<string, string> = { ...authHeaders };
  if (!origin && base === "/app") reqHeaders["X-Reco-Basepath"] = "/app";

  const initRes = await fetch(urlFor("/api/v1/reconstructions/import-dicom/chunked/init"), {
    method: "POST",
    credentials,
    headers: { ...reqHeaders, "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: file.name,
      size: file.size,
      project_name: String(body.get("project_name") || ""),
      patient_name: String(body.get("patient_name") || ""),
      preset: String(body.get("preset") || "bone"),
      iso_hu: body.get("iso_hu") ? Number(body.get("iso_hu")) : null,
    }),
    signal,
  });
  if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
  if (!initRes.ok) {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = await initRes.json();
    } catch {
      /* ignore non-JSON */
    }
    if (initRes.status === 401) window.dispatchEvent(new Event("auth-expired"));
    const error = (parsed.error || {}) as Record<string, unknown>;
    throw new ApiError(
      initRes.status,
      String(error.code || "http_error"),
      String(error.message || tx(`Request failed (${initRes.status}). Please try again.`, `Yêu cầu thất bại (${initRes.status}). Vui lòng thử lại sau.`)),
      error.detail || parsed.detail,
    );
  }
  const initData = (await initRes.json()) as { upload_id: string; chunk_bytes?: number };
  const chunkBytes = Math.max(512 * 1024, Math.min(chunkMaxBytes, initData.chunk_bytes || DEFAULT_CHUNK_BYTES));
  for (let offset = 0; offset < file.size; offset += chunkBytes) {
    const slice = file.slice(offset, Math.min(offset + chunkBytes, file.size));
    await sendXhr<{ received: number }>(
      "PUT",
      urlFor(`/api/v1/reconstructions/import-dicom/chunked/${encodeURIComponent(initData.upload_id)}?offset=${offset}`),
      slice,
      {
        headers: { ...reqHeaders, "Content-Type": "application/octet-stream" },
        withCredentials,
        generation,
        signal,
        onProgress: (ev) => onProgress?.({ loaded: offset + ev.loaded, total: file.size }),
      },
    );
  }
  const completeRes = await fetch(
    urlFor(`/api/v1/reconstructions/import-dicom/chunked/${encodeURIComponent(initData.upload_id)}/complete`),
    {
      method: "POST",
      credentials,
      headers: reqHeaders,
      signal,
    },
  );
  if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
  if (!completeRes.ok) {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = await completeRes.json();
    } catch {
      /* ignore non-JSON */
    }
    if (completeRes.status === 401) window.dispatchEvent(new Event("auth-expired"));
    const error = (parsed.error || {}) as Record<string, unknown>;
    throw new ApiError(
      completeRes.status,
      String(error.code || "http_error"),
      String(error.message || tx(`Request failed (${completeRes.status}). Please try again.`, `Yêu cầu thất bại (${completeRes.status}). Vui lòng thử lại sau.`)),
      error.detail || parsed.detail,
    );
  }
  return (await completeRes.json()) as T;
}

export async function uploadJson<T>(
  path: string,
  body: FormData,
  { signal, onProgress }: { signal?: AbortSignal; onProgress?: (progress: UploadProgress) => void } = {},
): Promise<T> {
  const generation = requestGeneration;
  if (typeof window !== "undefined" && !isLocalOrTestHost(window.location.host) && path.startsWith("/api/")) {
    const maxRetries = UPLOAD_RETRY_DELAYS_MS.length;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      try {
        const direct = await resolveDirectTunnel(signal);
        if (direct) {
          const videoEntry = body.get("video");
          if (path === "/api/v1/reconstructions" && videoEntry instanceof File && videoEntry.size > CHUNKED_VIDEO_THRESHOLD_BYTES) {
            return await uploadChunkedVideo<T>(direct, body, videoEntry, generation, signal, onProgress);
          }
          if (path === "/api/v1/reconstructions/import-meshes") {
            const meshEntries = body.getAll("files").filter((entry): entry is File => entry instanceof File);
            const totalMeshSize = meshEntries.reduce((sum, f) => sum + f.size, 0);
            if (meshEntries.length > 0 && totalMeshSize > CHUNKED_VIDEO_THRESHOLD_BYTES) {
              return await uploadChunkedMeshes<T>(direct, body, meshEntries, generation, signal, onProgress);
            }
          }
          if (path === "/api/v1/reconstructions/import-dicom") {
            const dicomEntry = body.get("file");
            if (dicomEntry instanceof File && dicomEntry.size > CHUNKED_DICOM_DIRECT_THRESHOLD_BYTES) {
              return await uploadChunkedDicom<T>(
                direct.httpOrigin,
                { Authorization: `Bearer ${direct.ticket}` },
                false,
                body,
                dicomEntry,
                DEFAULT_CHUNK_BYTES,
                generation,
                signal,
                onProgress,
              );
            }
          }
          return await sendXhr<T>("POST", `${direct.httpOrigin}${path}`, body, {
            headers: { Authorization: `Bearer ${direct.ticket}` },
            withCredentials: false,
            generation,
            signal,
            onProgress,
          });
        }
        const headers: Record<string, string> = {};
        if (csrfToken) headers["X-CSRF-Token"] = csrfToken;
        if (path === "/api/v1/reconstructions/import-dicom") {
          const dicomEntry = body.get("file");
          if (dicomEntry instanceof File && dicomEntry.size > CHUNKED_DICOM_EDGE_THRESHOLD_BYTES) {
            return await uploadChunkedDicom<T>(
              "",
              headers,
              true,
              body,
              dicomEntry,
              EDGE_CHUNK_BYTES,
              generation,
              signal,
              onProgress,
            );
          }
        }
        const base = getAppBasepath();
        if (base === "/app" && path.startsWith("/api/")) headers["X-Reco-Basepath"] = "/app";
        return await sendXhr<T>("POST", base === "/app" ? appPath(path, base) : path, body, {
          headers,
          withCredentials: true,
          generation,
          signal,
          onProgress,
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") throw err;
        const retryable =
          (err instanceof ApiError && isTransientGatewayError(err.status, err.code)) ||
          err instanceof TypeError;
        if (!retryable || attempt >= maxRetries) throw err;
        await sleepWithAbort(UPLOAD_RETRY_DELAYS_MS[attempt], signal);
        if (generation !== requestGeneration) throw new DOMException("Session changed", "AbortError");
      }
    }
  }
  const headers: Record<string, string> = {};
  if (csrfToken) headers["X-CSRF-Token"] = csrfToken;
  const base = getAppBasepath();
  if (base === "/app" && path.startsWith("/api/")) headers["X-Reco-Basepath"] = "/app";
  return sendXhr<T>("POST", base === "/app" ? appPath(path, base) : path, body, {
    headers,
    withCredentials: true,
    generation,
    signal,
    onProgress,
  });
}
export function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export async function download(path: string, name: string, init?: RequestInit) {
  saveBlob(await (await request(path, init)).blob(), name);
}
