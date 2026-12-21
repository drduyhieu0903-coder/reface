import { createFileRoute } from "@tanstack/react-router";
import { StudioHomePage } from "@/features/studio";

export const Route = createFileRoute("/_session/_app/studio/")({ component: StudioHomePage });
