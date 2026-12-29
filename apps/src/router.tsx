import { createRouter } from "@tanstack/react-router";
import { routeTree } from "./routeTree.gen";
import { queryClient } from "@/app/query-client";
import { APP_BASEPATH } from "@/shared/lib/basepath";

export const router = createRouter({
  routeTree,
  basepath: APP_BASEPATH,
  context: { queryClient },
  defaultPreload: "intent",
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
