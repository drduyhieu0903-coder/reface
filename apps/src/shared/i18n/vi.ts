import type { CanvasRole, Job } from "@/shared/api/types";

export const statusText: Record<Job["status"], string> = {
  queued: "Đang chờ",
  running: "Đang xử lý",
  succeeded: "Hoàn tất",
  failed: "Thất bại",
  cancelled: "Đã hủy",
};
export const stageText: Record<string, string> = {
  extracting_frames: "Trích xuất khung hình",
  detecting_markers: "Phát hiện marker",
  sfm: "Tái tạo hình học",
  meshing: "Tạo lưới bề mặt",
  calibrating: "Hiệu chuẩn kích thước",
  texturing: "Ánh xạ bề mặt",
  analysing: "Hoàn thiện kết quả",
};
export const roleText: Record<CanvasRole, string> = { owner: "Chủ sở hữu", editor: "Có thể sửa", viewer: "Chỉ xem" };
