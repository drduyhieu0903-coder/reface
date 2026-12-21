import { createFileRoute } from "@tanstack/react-router";
import { SessionLayout } from "@/app/session/session-layout";

export const Route = createFileRoute("/_session")({ component: SessionLayout });
