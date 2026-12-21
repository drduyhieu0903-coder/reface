import { createFileRoute } from "@tanstack/react-router";
import { AppLayout } from "@/app/session/app-layout";
import { NotFoundPage } from "@/app/route-states";

export const Route = createFileRoute("/_session/_app")({
  component: AppLayout,
  notFoundComponent: NotFoundPage,
});
