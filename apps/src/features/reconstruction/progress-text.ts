import type { Job } from "@/shared/api/types";
import { stageText } from "@/shared/i18n/vi";
import { duration } from "@/shared/lib/utils";

/** Pipeline stages in the order the worker runs them. */
export const reconstructionStages = [
  "extracting_frames",
  "detecting_markers",
  "sfm",
  "meshing",
  "calibrating",
  "texturing",
  "analysing",
];

/** One line for where a case stands, worded the same on every page that lists cases. */
export function jobProgressText(job: Pick<Job, "status" | "stage" | "queue_position" | "error" | "started_at" | "finished_at">) {
  switch (job.status) {
    case "queued":
      return job.queue_position == null ? "Đang chờ xử lý" : `Đang chờ · vị trí ${job.queue_position}`;
    case "running": {
      const step = reconstructionStages.indexOf(job.stage || "");
      const label = (job.stage && (stageText[job.stage] || job.stage)) || "Đang xử lý";
      return step >= 0 ? `Bước ${step + 1}/${reconstructionStages.length} · ${label}` : label;
    }
    case "succeeded": {
      const took = duration(job.started_at, job.finished_at);
      return took ? `Xử lý trong ${took}` : "Tái tạo hoàn tất";
    }
    case "failed":
      return job.error?.message || "Tái tạo thất bại";
    default:
      return "Đã hủy tái tạo";
  }
}
