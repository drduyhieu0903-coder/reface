import { createFileRoute } from "@tanstack/react-router";
import { StudioProjectPage } from "@/features/studio";

export const Route = createFileRoute("/_session/_app/studio/$jobId")({ component: StudioProjectPage });
