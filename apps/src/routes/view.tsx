import { createFileRoute } from "@tanstack/react-router";
import { PublicCanvasPage } from "@/features/studio";

// Outside `_session`: public canvases never mount AuthProvider.
export const Route = createFileRoute("/view")({ component: PublicCanvasPage });
