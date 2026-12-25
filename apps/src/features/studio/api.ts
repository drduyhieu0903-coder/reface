import { request } from "@/shared/api/client";
import { tx } from "@/shared/i18n/locale";
import type { CanvasRole, Job, ModelType, ShareRole } from "@/shared/api/types";

export type CanvasInfo = { id: string; project_name: string | null; patient_name?: string | null; status: Job["status"]; role: CanvasRole; owner_name: string; model_type?: ModelType | null; created_at: string; can_delete: boolean };
export type SharedCanvas = { id: string; project_name: string | null; owner_name: string; role: ShareRole; model_type?: ModelType | null; created_at: string; shared_at: string };
export type CanvasShare = { email: string; role: ShareRole; created_at: string };
export type AuditEvent = { at: string; actor_email: string; action: string; detail: Record<string, unknown> | null };
export type CanvasVersion = {
  version: number;
  reason: string;
  detail: Record<string, unknown> | null;
  created_by_name: string;
  created_at: string;
  files_version: number;
  mine: boolean;
};
const canvasEditReasons = ["refine", "crop", "weld", "heal"] as const;
export type CanvasEditReason = (typeof canvasEditReasons)[number];
export function isCanvasEditReason(value: unknown): value is CanvasEditReason {
  return canvasEditReasons.some(reason => reason === value);
}

export const canvasesPath = "/api/v1/canvases";
export const canvasVersionsPath = (jobId: string) => `${canvasesPath}/${encodeURIComponent(jobId)}/versions`;

export async function listCanvasVersions(jobId: string, signal?: AbortSignal) {
  const response = await request(canvasVersionsPath(jobId), { signal });
  return response.json() as Promise<{ items: CanvasVersion[] }>;
}

export async function restoreCanvasVersion(jobId: string, version: number, expectedFiles?: number) {
  const keepMarks = expectedFiles !== undefined;
  const response = await request(
    `${canvasVersionsPath(jobId)}/${version}/restore${keepMarks ? "?keep_marks=true" : ""}`,
    { method: "POST", headers: keepMarks ? { "X-Canvas-Expect-Files": String(expectedFiles) } : undefined },
  );
  return response.json() as Promise<{ version: number }>;
}

const versionLabels: Record<string, string> = {
  get original() { return tx("Original reconstruction", "Bản tái tạo gốc"); },
  get refine() { return tx("Smoothing", "Làm mịn"); },
  get crop() { return tx("Crop", "Cắt lưới"); },
  get weld() { return tx("Weld", "Hàn lưới"); },
  get heal() { return tx("Texture heal", "Vá texture"); },
  get periodic() { return tx("Auto-save", "Tự động"); },
};
export function versionLabel(version: CanvasVersion): string {
  if (version.reason === "restore" && typeof version.detail?.from === "number") {
    return version.detail.undo === true
      ? tx(`Undo mesh edit to v${version.detail.from}`, `Hoàn tác chỉnh lưới về v${version.detail.from}`)
      : tx(`Restored from v${version.detail.from}`, `Khôi phục từ v${version.detail.from}`);
  }
  return versionLabels[version.reason] ?? tx("Restored", "Khôi phục");
}
