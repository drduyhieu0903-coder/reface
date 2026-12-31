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
const HEALTHY_CF_TTL_MS = 10000;
const HEALTHY_FALLBACK_TTL_MS = 8000;
const RETRY_TTL_MS = 3000;
const API_COOLDOWN_MS = 5000;

let cached = {
  httpOrigin: "",
  wsOrigin: "",
  updatedAt: "",
  expiresAt: 0,
};
let inflightResolve = null;
let lastApiFetchAt = 0;

function normalizeOrigin(value) {
  const candidate = String(value || "").trim().replace(/\/+$/, "");
  return SAFE_ORIGIN_RE.test(candidate) ? candidate : "";
}

function isFallbackOrigin(origin) {
  return origin.endsWith(".serveousercontent.com") || origin.endsWith(".lhr.life");
}

function toCacheEntry(origin, updatedAt, ttlMs, now = Date.now()) {
  return {
    httpOrigin: origin,
    wsOrigin: origin.replace(/^https:/i, "wss:"),
    updatedAt: String(updatedAt || new Date(now).toISOString()),
    expiresAt: now + ttlMs,
  };
}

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

async function isTunnelHealthy(origin, timeoutMs = 1500) {
  if (!origin) return false;
  const headers = {
    "User-Agent": "reco-vercel-edge-router",
    "Cache-Control": "no-cache",
  };
  if (origin.endsWith(".serveousercontent.com")) {
    headers["Serveo-Skip-Browser-Warning"] = "true";
  }
  const data = await fetchJsonWithTimeout(`${origin}/health`, headers, timeoutMs);
  return Boolean(data && data.status === "ok");
}

async function doResolveLiveTunnel() {
  const now = Date.now();
  if (cached.httpOrigin && now < cached.expiresAt) {
    return cached;
  }

  let failedOrigin = "";
  if (cached.httpOrigin) {
    if (!isFallbackOrigin(cached.httpOrigin)) {
      // Zero-GitHub-quota fast path: verify current Cloudflare tunnel directly.
      if (await isTunnelHealthy(cached.httpOrigin, 1500)) {
        cached = { ...cached, expiresAt: now + HEALTHY_CF_TTL_MS };
        return cached;
      }
      failedOrigin = cached.httpOrigin;
    }
  }

  // 1. Primary: raw.githubusercontent.com (no GitHub API rate limit).
  // Fastly caches raw files for up to 300s, so always verify health before trusting.
  const rawData = await fetchJsonWithTimeout(
    `${GITHUB_RAW_TUNNEL}?_t=${now}`,
    { "User-Agent": "reco-vercel-edge-router", "Cache-Control": "no-cache" },
  );
  const rawOrigin = normalizeOrigin(rawData?.http_origin);
  if (rawOrigin && rawOrigin !== failedOrigin) {
    if (await isTunnelHealthy(rawOrigin, 1500)) {
      const ttl = isFallbackOrigin(rawOrigin) ? HEALTHY_FALLBACK_TTL_MS : HEALTHY_CF_TTL_MS;
      cached = toCacheEntry(rawOrigin, rawData?.updated_at, ttl, now);
      return cached;
    }
    if (!isFallbackOrigin(rawOrigin) || rawOrigin === cached.httpOrigin) {
      failedOrigin = rawOrigin;
    }
  }

  // 2. Fallback: GitHub Contents API (uncached, reflects tunnel-live pushes in <0.5s).
  // Only invoked on cold start when raw is stale/unhealthy or right after a tunnel dies,
  // and throttled per isolate so bursts never exhaust the 60 req/hr unauthenticated quota.
  if (now - lastApiFetchAt >= API_COOLDOWN_MS) {
    lastApiFetchAt = now;
    const apiData = await fetchJsonWithTimeout(GITHUB_API_TUNNEL, {
      Accept: "application/vnd.github.raw+json",
      "User-Agent": "reco-vercel-edge-router",
      "Cache-Control": "no-cache",
    });
    const apiOrigin = normalizeOrigin(apiData?.http_origin);
    if (apiOrigin && apiOrigin !== failedOrigin) {
      const healthy = await isTunnelHealthy(apiOrigin, 1800);
      const ttl = healthy
        ? (isFallbackOrigin(apiOrigin) ? HEALTHY_FALLBACK_TTL_MS : HEALTHY_CF_TTL_MS)
        : RETRY_TTL_MS;
      cached = toCacheEntry(apiOrigin, apiData?.updated_at, ttl, now);
      return cached;
    }
    if (apiOrigin && !rawOrigin) {
      cached = toCacheEntry(apiOrigin, apiData?.updated_at, RETRY_TTL_MS, now);
      return cached;
    }
  }

  // 3. Last resort: keep a still-healthy fallback or best known pointer briefly and retry soon.
  if (cached.httpOrigin && cached.httpOrigin !== failedOrigin) {
    cached = { ...cached, expiresAt: now + RETRY_TTL_MS };
    return cached;
  }
  if (rawOrigin) {
    cached = toCacheEntry(rawOrigin, rawData?.updated_at, RETRY_TTL_MS, now);
    return cached;
  }
  return cached.httpOrigin ? cached : null;
}

async function resolveLiveTunnel() {
  const now = Date.now();
  if (cached.httpOrigin && now < cached.expiresAt) {
    return cached;
  }
  if (!inflightResolve) {
    inflightResolve = doResolveLiveTunnel().finally(() => {
      inflightResolve = null;
    });
  }
  return inflightResolve;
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
