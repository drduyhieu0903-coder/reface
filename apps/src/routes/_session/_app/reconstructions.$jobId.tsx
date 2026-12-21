import { createFileRoute } from "@tanstack/react-router";
import { JobDetailPage } from "@/features/reconstruction";

export const Route = createFileRoute("/_session/_app/reconstructions/$jobId")({ component: JobDetailPage });
