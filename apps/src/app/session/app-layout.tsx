import { Navigate, useRouterState } from "@tanstack/react-router";
import { useAuth } from "@/features/auth";
import { Shell } from "@/app/shell/shell";

const STUDIO_PROJECT = /^\/studio\/([a-zA-Z0-9_-]{1,64})\/?$/;

/**
 * Pathless layout `_app`: only authenticated users reach the Shell. `key={auth.version}`
 * remounts every protected page when the account changes so no patient data carries over.
 */
export function AppLayout() {
  const auth = useAuth();
  const pathname = useRouterState({ select: (state) => state.location.pathname });
  if (auth.status !== "authenticated") {
    const project = pathname.match(STUDIO_PROJECT)?.[1];
    return <Navigate to="/login" search={{ project }} replace />;
  }
  return <Shell key={auth.version} />;
}
