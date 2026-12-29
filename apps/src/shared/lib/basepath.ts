export type AppBasepath = "/" | "/app";

export function getAppBasepath(
  pathname: string = typeof window !== "undefined" ? window.location.pathname : "/",
): AppBasepath {
  return pathname === "/app" || pathname.startsWith("/app/") ? "/app" : "/";
}

export const APP_BASEPATH: AppBasepath = getAppBasepath();

export function appPath(path: string, pathname?: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  if (getAppBasepath(pathname) === "/app" && normalized !== "/app" && !normalized.startsWith("/app/")) {
    return `/app${normalized}`;
  }
  return normalized;
}
