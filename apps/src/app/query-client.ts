import { QueryClient } from "@tanstack/react-query";
import { ApiError } from "@/shared/api/client";

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (count, error) => !(error instanceof ApiError && [401, 403].includes(error.status)) && count < 1,
      refetchOnWindowFocus: true,
    },
    mutations: { retry: false },
  },
});
