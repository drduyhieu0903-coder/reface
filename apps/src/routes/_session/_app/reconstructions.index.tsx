import { createFileRoute, redirect } from "@tanstack/react-router";

// Legacy URL: the gallery now lives at /studio.
export const Route = createFileRoute("/_session/_app/reconstructions/")({
  beforeLoad: () => {
    throw redirect({ to: "/studio", replace: true });
  },
});
