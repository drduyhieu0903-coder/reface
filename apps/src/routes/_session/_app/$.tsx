import { createFileRoute, notFound } from "@tanstack/react-router";

// Unknown URLs render the 404 inside the Shell (and behind the auth guard).
export const Route = createFileRoute("/_session/_app/$")({
  beforeLoad: () => {
    throw notFound();
  },
});
