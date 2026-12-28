import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { abortApiRequests, ApiError, json, request, setCsrfToken } from "@/shared/api/client";
import { type AuthSession, type User } from "@/shared/api/types";

type AuthState = {
  status: "checking" | "authenticated" | "anonymous" | "error";
  user: User | null;
  expiresAt: string | null;
  version: number;
};
type AuthContextValue = AuthState & {
  login: (email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  hydrate: () => Promise<void>;
};
const AuthContext = createContext<AuthContextValue | null>(null);
export function useAuth() {
  const value = useContext(AuthContext);
  if (!value) throw new Error("AuthProvider is required");
  return value;
}
export function AuthProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const [state, setState] = useState<AuthState>({ status: "checking", user: null, expiresAt: null, version: 0 });
  const userRef = useRef<User | null>(null);
  const operation = useRef(0);
  const clearClinicalState = useCallback(() => {
    void client.cancelQueries();
    abortApiRequests();
    client.clear();
    setCsrfToken(null);
  }, [client]);
  const clear = useCallback((status: AuthState["status"] = "anonymous") => {
    operation.current += 1;
    clearClinicalState();
    userRef.current = null;
    setState((previous) => ({ status, user: null, expiresAt: null, version: previous.version + 1 }));
  }, [clearClinicalState]);
  const accept = useCallback((session: AuthSession) => {
    const previous = userRef.current;
    const changed = previous?.id !== session.user.id || previous?.role !== session.user.role;
    if (changed) clearClinicalState();
    setCsrfToken(session.csrf_token);
    userRef.current = session.user;
    setState((value) => ({
      status: "authenticated", user: session.user, expiresAt: session.expires_at,
      version: value.version + (changed ? 1 : 0),
    }));
  }, [clearClinicalState]);
  const hydrate = useCallback(async () => {
    const id = ++operation.current;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const session = await json<AuthSession>("/api/auth/me");
        if (id === operation.current) accept(session);
        return;
      } catch (error) {
        if (id !== operation.current || (error instanceof DOMException && error.name === "AbortError")) return;
        const transientGateway = error instanceof ApiError && [502, 503, 504].includes(error.status);
        if (transientGateway && attempt === 0) {
          await new Promise((r) => window.setTimeout(r, 900));
          if (id !== operation.current) return;
          continue;
        }
        clear(error instanceof ApiError && error.status === 401 ? "anonymous" : "error");
        return;
      }
    }
  }, [accept, clear]);
  useEffect(() => {
    const expired = () => clear();
    window.addEventListener("auth-expired", expired);
    void hydrate();
    return () => {
      operation.current += 1;
      abortApiRequests();
      window.removeEventListener("auth-expired", expired);
    };
  }, [clear, hydrate]);
  useEffect(() => {
    if (!state.expiresAt) return;
    const duration = Date.parse(state.expiresAt) - Date.now();
    if (!Number.isFinite(duration)) return;
    const timer = window.setTimeout(() => clear(), Math.max(0, Math.min(duration, 2147483647)));
    return () => window.clearTimeout(timer);
  }, [state.expiresAt, clear]);
  const login = useCallback(async (email: string, password: string) => {
    const id = ++operation.current;
    // Intentionally discard access_token; the browser only uses its HttpOnly cookie.
    const session = await json<AuthSession>("/api/auth/login", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ email, password }),
    });
    if (id === operation.current) accept(session);
  }, [accept]);
  const logout = useCallback(async () => {
    try { await request("/api/auth/logout", { method: "POST" }); }
    catch (error) {
      // Keep the account visible on transport/403 errors so revocation can be retried.
      if (!(error instanceof ApiError && error.status === 401)) throw error;
    }
    clear();
  }, [clear]);
  return <AuthContext.Provider value={{ ...state, login, logout, hydrate }}>{children}</AuthContext.Provider>;
}
