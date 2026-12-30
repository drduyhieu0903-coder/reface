import { next, rewrite } from "@vercel/functions";

// Dynamic zero-rebuild tunnel router for RECO (refacehidu.vercel.app).
// Resolves the live Cloudflare Quick Tunnel URL published by watchdog_tunnel.ps1
// to branch `tunnel-live` on GitHub so tunnel rotations take effect in <1s
// without waiting 60-120s for a static Vercel rebuild.

const GITHUB_API_TUNNEL =
  "https://api.github.com/repos/drduyhieu0903-coder/reface/contents/tunnel.json?ref=tunnel-live";
const GITHUB_RAW_TUNNEL =
  "https://raw.githubusercontent.com/drduyhieu0903-coder/reface/tunnel-live/tunnel.json";
const SAFE_ORIGIN_RE = /^https:\/\/(?:(?!api\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com|[a-z0-9-]+\.serveousercontent\.com|(?:[a-z0-9-]+\.)*lhr\.life|(?:[a-z0-9-]+\.)*scikms\.com)$/i;
const CACHE_TTL_MS = 25000;

let cached = {
  httpOrigin: "",
  wsOrigin: "",
  updatedAt: "",
  expiresAt: 0,
};

async function fetchJsonWithTimeout(url, headers, timeoutMs = 2200) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      headers,
      cache: "no-store",
      signal: controller.signal,
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function resolveLiveTunnel() {
  const now = Date.now();
  if (cached.httpOrigin && now < cached.expiresAt) {
    return cached;
  }

  // 1. Primary: raw.githubusercontent.com (avoids GitHub Contents API 60 req/hr unauthenticated limit on shared Vercel Edge IPs)
  let data = await fetchJsonWithTimeout(
    `${GITHUB_RAW_TUNNEL}?_t=${Math.floor(now / 15000)}`,
    { "User-Agent": "reco-vercel-edge-router", "Cache-Control": "no-cache" },
  );

  // 2. Fallback: GitHub Contents API (uncached, reflects tunnel-live pushes in <0.5s)
  if (!data || typeof data.http_origin !== "string") {
    data = await fetchJsonWithTimeout(GITHUB_API_TUNNEL, {
      Accept: "application/vnd.github.raw+json",
      "User-Agent": "reco-vercel-edge-router",
      "Cache-Control": "no-cache",
    });
  }

  const candidate = String(data?.http_origin || "").trim().replace(/\/+$/, "");
  if (SAFE_ORIGIN_RE.test(candidate)) {
    const ws = candidate.replace(/^https:/i, "wss:");
    cached = {
      httpOrigin: candidate,
      wsOrigin: ws,
      updatedAt: String(data?.updated_at || new Date(now).toISOString()),
      expiresAt: now + CACHE_TTL_MS,
    };
    return cached;
  }

  if (cached.httpOrigin) {
    return cached;
  }
  return null;
}

export const config = {
  matcher: [
    "/tunnel.json",
    "/health",
    "/api/auth/:path*",
    "/api/admin/:path*",
    "/api/users/:path*",
    "/api/v1/tunnel",
    "/api/v1/capabilities",
    "/api/v1/public/:path*",
    "/api/v1/markers/:path*",
    "/api/v1/canvases/:path*",
    "/api/v1/reconstructions",
    "/api/v1/reconstructions/:path*",
    "/app/tunnel.json",
    "/app/health",
    "/app/api/auth/:path*",
    "/app/api/admin/:path*",
    "/app/api/users/:path*",
    "/app/api/v1/tunnel",
    "/app/api/v1/capabilities",
    "/app/api/v1/public/:path*",
    "/app/api/v1/markers/:path*",
    "/app/api/v1/canvases/:path*",
    "/app/api/v1/reconstructions",
    "/app/api/v1/reconstructions/:path*",
  ],
};

export default async function middleware(request) {
  const url = new URL(request.url);
  const backendPath = url.pathname.startsWith("/app/") ? url.pathname.slice(4) : url.pathname;

  // Skip large multipart uploads (>3.5 MB) so they fall through to static vercel.json rewrite
  const contentLength = Number(request.headers.get("content-length") || "0");
  if (contentLength > 3_500_000) {
    return next();
  }

  const live = await resolveLiveTunnel();

  if (backendPath === "/tunnel.json") {
    if (!live) return next();
    return new Response(
      JSON.stringify({
        http_origin: live.httpOrigin,
        ws_origin: live.wsOrigin,
        updated_at: live.updatedAt,
      }),
      {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store, max-age=0",
        },
      },
    );
  }

  if (!live) {
    // Fall back to static vercel.json rewrites if GitHub lookup is unreachable
    return next();
  }

  const target = new URL(backendPath + url.search, live.httpOrigin);
  if (live.httpOrigin.endsWith(".serveousercontent.com")) {
    const reqHeaders = new Headers(request.headers);
    reqHeaders.set("Serveo-Skip-Browser-Warning", "true");
    return rewrite(target, { request: { headers: reqHeaders } });
  }
  return rewrite(target);
}
