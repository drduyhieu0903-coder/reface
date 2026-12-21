import { createFileRoute } from "@tanstack/react-router";
import { MarkersPage } from "@/features/markers";

export const Route = createFileRoute("/_session/_app/markers")({ component: MarkersPage });
