import { createFileRoute } from "@tanstack/react-router";
import { LoginRoute, projectSearch } from "@/features/auth";

export const Route = createFileRoute("/_session/login")({
  validateSearch: projectSearch,
  component: LoginRoute,
});
