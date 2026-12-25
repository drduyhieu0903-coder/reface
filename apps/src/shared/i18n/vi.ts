import type { CanvasRole, Job } from "@/shared/api/types";
import { tx } from "@/shared/i18n/locale";

export const statusText: Record<Job["status"], string> = {
  get queued() { return tx("Queued", "Đang chờ"); },
  get running() { return tx("Processing", "Đang xử lý"); },
  get succeeded() { return tx("Completed", "Hoàn tất"); },
  get failed() { return tx("Failed", "Thất bại"); },
  get cancelled() { return tx("Cancelled", "Đã hủy"); },
};

export const stageText: Record<string, string> = {
  get extracting_frames() { return tx("Extracting frames", "Trích xuất khung hình"); },
  get detecting_markers() { return tx("Detecting markers", "Phát hiện marker"); },
  get sfm() { return tx("Reconstructing geometry", "Tái tạo hình học"); },
  get meshing() { return tx("Building surface mesh", "Tạo lưới bề mặt"); },
  get calibrating() { return tx("Calibrating scale", "Hiệu chuẩn kích thước"); },
  get texturing() { return tx("Mapping texture", "Ánh xạ bề mặt"); },
  get analysing() { return tx("Finalizing model", "Hoàn thiện kết quả"); },
};

export const roleText: Record<CanvasRole, string> = {
  get owner() { return tx("Owner", "Chủ sở hữu"); },
  get editor() { return tx("Can edit", "Có thể sửa"); },
  get viewer() { return tx("View only", "Chỉ xem"); },
};
