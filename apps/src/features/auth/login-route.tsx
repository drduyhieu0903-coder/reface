import { Navigate, useSearch } from "@tanstack/react-router";
import { LoginPage } from "./login";
import { useAuth } from "./auth";

/** /login: signed-in users are sent on to the project they came for, or the studio. */
export function LoginRoute() {
  const auth = useAuth();
  const { project } = useSearch({ strict: false }) as { project?: string };
  if (auth.status === "authenticated") {
    return project
      ? <Navigate to="/studio/$jobId" params={{ jobId: project }} replace />
      : <Navigate to="/studio" replace />;
  }
  return <LoginPage key={auth.version} />;
}
