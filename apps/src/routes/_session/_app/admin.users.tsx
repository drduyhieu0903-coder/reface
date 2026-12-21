import { createFileRoute } from "@tanstack/react-router";
import { AdminUsersPage } from "@/features/admin";

export const Route = createFileRoute("/_session/_app/admin/users")({ component: AdminUsersPage });
