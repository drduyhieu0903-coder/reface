// Shared HTTP client: cookie auth, CSRF, abort-on-session-change, upload progress.
import { tx } from "@/shared/i18n/locale";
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
export function abortApiRequests() {
  requestGeneration += 1;
  pendingRequests.forEach((controller) => controller.abort());
  pendingRequests.clear();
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
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers,
      credentials: "include",
      signal: controller.signal,
    });
    if (generation !== requestGeneration)
      throw new DOMException("Session changed", "AbortError");
  } catch (error) {
    release();
    throw error;
  }
  if (!response.ok) {
    let body: Record<string, unknown> = {};
    try {
      body = await response.json();
    } catch {
      /* non-JSON proxy errors */
    }
    release();
    if (generation !== requestGeneration || controller.signal.aborted)
      throw new DOMException("Session changed", "AbortError");
    if (
      response.status === 401 &&
      path.startsWith("/api/") &&
      path !== "/api/auth/login"
    ) window.dispatchEvent(new Event("auth-expired"));
    const error = (body.error || {}) as Record<string, unknown>;
    throw new ApiError(
      response.status,
      String(error.code || "http_error"),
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
export function uploadJson<T>(
  path: string,
  body: FormData,
  { signal, onProgress }: { signal?: AbortSignal; onProgress?: (progress: UploadProgress) => void } = {},
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const controller = new AbortController();
    const generation = requestGeneration;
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
    xhr.open("POST", path);
    xhr.withCredentials = true;
    xhr.responseType = "text";
    if (csrfToken) xhr.setRequestHeader("X-CSRF-Token", csrfToken);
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
    xhr.send(body);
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
