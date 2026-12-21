import { createFileRoute } from "@tanstack/react-router";
import { ActivityHistoryPage, activitySearch } from "@/features/reconstruction";

export const Route = createFileRoute("/_session/_app/history")({
  validateSearch: activitySearch,
  component: ActivityHistoryPage,
});
