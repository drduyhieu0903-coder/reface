import { QueryClient } from "@tanstack/react-query";
import { ApiError } from "@/shared/api/client";

const NON_RETRYABLE_STATUSES = new Set([400, 401, 403, 404, 409, 413, 415, 422]);

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      retry: (count, error) => {
        if (error instanceof ApiError && NON_RETRYABLE_STATUSES.has(error.status)) return false;
        return count < 2;
      },
      retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 4000),
      refetchOnWindowFocus: false,
    },
    mutations: { retry: false },
  },
});
