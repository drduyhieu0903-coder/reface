import type { Job } from "@/shared/api/types";
import { stageText } from "@/shared/i18n/vi";
import { translateApiError, tx } from "@/shared/i18n/locale";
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
      return job.queue_position == null
        ? tx("Queued for processing", "Đang chờ xử lý")
        : tx(`Queued · position ${job.queue_position}`, `Đang chờ · vị trí ${job.queue_position}`);
    case "running": {
      const step = reconstructionStages.indexOf(job.stage || "");
      const label = (job.stage && (stageText[job.stage] || job.stage)) || tx("Processing", "Đang xử lý");
      return step >= 0
        ? tx(`Step ${step + 1}/${reconstructionStages.length} · ${label}`, `Bước ${step + 1}/${reconstructionStages.length} · ${label}`)
        : label;
    }
    case "succeeded": {
      const took = duration(job.started_at, job.finished_at);
      return took
        ? tx(`Processed in ${took}`, `Xử lý trong ${took}`)
        : tx("Reconstruction complete", "Tái tạo hoàn tất");
    }
    case "failed":
      return job.error?.message
        ? translateApiError(job.error.code, job.error.message)
        : tx("Reconstruction failed", "Tái tạo thất bại");
    default:
      return tx("Reconstruction cancelled", "Đã hủy tái tạo");
  }
}
