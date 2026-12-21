# -*- coding: utf-8 -*-
"""
pipeline/onnx_cpu_engine.py
Trình quản lý & thực thi các mô hình AI định dạng ONNX thuần CPU (CPU-Optimized ONNX Engine).
Tối ưu hóa đa luồng trên CPU bằng onnxruntime CPUExecutionProvider:
  1. BiSeNet Face Parsing (ResNet-18 ONNX ~50MB): Phân đoạn da mặt y khoa chính xác từng milimet,
     loại bỏ hoàn toàn tóc, râu, cổ áo, phông nền trong ~0.03-0.05s/frame trên CPU.
  2. Depth-Anything-V2-Small (INT8 Quantized ONNX ~25MB): Ước lượng bản đồ độ sâu tương đối
     vùng sống mũi, cánh mũi và môi trong ~0.3-0.6s/frame trên CPU.
  3. InsightFace 2D-106 / 3D-68 ONNX: Bổ trợ định vị mốc giải phẫu góc nghiêng lớn (45°-75°).

Tất cả các mô hình đều được thiết kế theo cơ chế Graceful Fallback:
Nếu file mô hình .onnx chưa có sẵn trong thư mục 'models/', hệ thống tự động
chuyển hướng sang OpenCV / MediaPipe mà KHÔNG gây crash tiến trình.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

try:
    import onnxruntime as ort
    _HAS_ORT = True
except Exception:
    ort = None
    _HAS_ORT = False


def _find_model_path(filename: str, custom_dir: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Tìm kiếm file mô hình trong các vị trí chuẩn của dự án."""
    search_dirs = []
    if custom_dir:
        search_dirs.append(Path(custom_dir))

    # Thư mục models trong thư mục hiện hành hoặc thư mục cha
    current_file = Path(__file__).resolve()
    pipeline_dir = current_file.parent
    root_dir = pipeline_dir.parent
    workspace_dir = root_dir.parent

    search_dirs.extend([
        root_dir / "models",
        workspace_dir / "models",
        root_dir / "data" / "models",
        Path.cwd() / "models",
    ])

    for d in search_dirs:
        candidate = d / filename
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    return None


def _create_cpu_session(model_path: Union[str, Path]) -> Optional[ort.InferenceSession]:
    """Khởi tạo ONNX Runtime InferenceSession tối ưu hóa CPU đa luồng."""
    if not _HAS_ORT or ort is None:
        return None

    path_str = str(model_path)
    if not os.path.isfile(path_str):
        return None

    try:
        opts = ort.SessionOptions()
        cpu_count = min(4, max(1, os.cpu_count() or 1))
        opts.intra_op_num_threads = cpu_count
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Giảm thiểu log level
        opts.log_severity_level = 3

        session = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
        return session
    except Exception as e:
        print(f"[ONNX CPU Engine] Không thể khởi tạo session cho {model_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 1. BiSeNet Face Parsing Engine
# ─────────────────────────────────────────────────────────────────────────────

class BiSeNetFaceParser:
    """
    Mô hình BiSeNet Face Parsing (19 phân lớp ngữ nghĩa giải phẫu sọ mặt):
      0: background, 1: skin (da mặt), 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye,
      6: eye_g, 7: l_ear, 8: r_ear, 9: ear_r, 10: nose (mũi), 11: mouth (miệng),
      12: u_lip (môi trên), 13: l_lip (môi dưới), 14: neck (cổ), 15: neck_l,
      16: cloth (áo), 17: hair (tóc), 18: hat (nón/mũ).
    """

    # Các nhãn thuộc về khuôn mặt da thật cần giữ lại cho phân tích y khoa sọ mặt
    FACE_SKIN_CLASSES = {1, 2, 3, 4, 5, 10, 11, 12, 13}

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = model_path or _find_model_path("bisenet_face_parsing.onnx")
        self.session = _create_cpu_session(self.model_path) if self.model_path else None
        self.input_name = self.session.get_inputs()[0].name if self.session else None
        self.output_name = self.session.get_outputs()[0].name if self.session else None
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def is_available(self) -> bool:
        return self.session is not None

    def parse_face(
        self,
        frame_bgr: np.ndarray,
        target_size: Tuple[int, int] = (512, 512),
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Phân đoạn khuôn mặt từ ảnh BGR.
        Returns:
          face_mask_uint8: np.ndarray (H, W) với 255 = da mặt y khoa, 0 = nền/tóc/cổ áo
          class_map: np.ndarray (H, W) chứa nhãn phân lớp 0-18
        """
        if not self.is_available() or frame_bgr is None:
            return None, None

        orig_h, orig_w = frame_bgr.shape[:2]

        # Tiền xử lý RGB 512x512 chuẩn hóa
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        blob = np.transpose(normalized, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)

        try:
            outputs = self.session.run([self.output_name], {self.input_name: blob})
            raw_out = outputs[0]  # Shape [1, 19, 512, 512]
            pred_classes = np.argmax(raw_out[0], axis=0).astype(np.uint8)  # [512, 512]

            # Tạo mặt nạ da mặt từ các lớp giải phẫu hợp lệ
            mask_512 = np.isin(pred_classes, list(self.FACE_SKIN_CLASSES)).astype(np.uint8) * 255

            # Phóng to về kích thước gốc
            face_mask = cv2.resize(mask_512, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            class_map = cv2.resize(pred_classes, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

            # Khử nhiễu biên nhẹ
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_OPEN, kernel)
            face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_CLOSE, kernel)

            return face_mask, class_map
        except Exception as err:
            print(f"[ONNX BiSeNet] Lỗi inference: {err}")
            return None, None


# ─────────────────────────────────────────────────────────────────────────────
# 2. Depth Anything V2 Small INT8 Engine
# ─────────────────────────────────────────────────────────────────────────────

class DepthAnythingV2Estimator:
    """
    Mô hình ước lượng chiều sâu đơn mục Depth-Anything-V2-Small INT8 ONNX (~25MB).
    Chạy trong ~0.3-0.6 giây trên CPU, cung cấp bản đồ độ sâu tương đối dày đặc từng pixel.
    """

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = model_path or _find_model_path("depth_anything_v2_vits_int8.onnx")
        if not self.model_path:
            self.model_path = _find_model_path("depth_anything_v2_small.onnx")
        self.session = _create_cpu_session(self.model_path) if self.model_path else None
        self.input_name = self.session.get_inputs()[0].name if self.session else None
        self.output_name = self.session.get_outputs()[0].name if self.session else None
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def is_available(self) -> bool:
        return self.session is not None

    def estimate_depth(
        self,
        frame_bgr: np.ndarray,
        target_size: Tuple[int, int] = (518, 518),
    ) -> Optional[np.ndarray]:
        """
        Ước lượng bản đồ độ sâu chuẩn hóa [0.0, 1.0] (float32).
        Giá trị càng lớn = vị trí càng gần camera (anterior), giá trị nhỏ = ở xa (posterior).
        """
        if not self.is_available() or frame_bgr is None:
            return None

        orig_h, orig_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        blob = np.transpose(normalized, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)

        try:
            outputs = self.session.run([self.output_name], {self.input_name: blob})
            raw_depth = outputs[0]  # [1, H, W] hoặc [1, 1, H, W]
            if raw_depth.ndim == 4:
                raw_depth = raw_depth[0, 0]
            elif raw_depth.ndim == 3:
                raw_depth = raw_depth[0]

            d_min = float(raw_depth.min())
            d_max = float(raw_depth.max())
            d_norm = (raw_depth - d_min) / (d_max - d_min + 1e-8)

            depth_map = cv2.resize(d_norm, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            return depth_map
        except Exception as err:
            print(f"[ONNX DepthAnythingV2] Lỗi inference: {err}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# 3. InsightFace 2D-106 Landmark Estimator (Extreme Angles 45°-75°)
# ─────────────────────────────────────────────────────────────────────────────

class InsightFaceLandmarkEstimator:
    """
    Mô hình ước lượng 106 điểm mốc sọ mặt InsightFace (2d106det ONNX).
    Hỗ trợ định vị góc hàm, gò má và chóp mũi khi bệnh nhân quay đầu góc lớn (45°-75°),
    khắc phục hiện tượng trôi mốc của MediaPipe ở góc nghiêng sâu.
    """

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = model_path or _find_model_path("2d106det.onnx")
        if not self.model_path:
            self.model_path = _find_model_path("insightface_2d106.onnx")
        self.session = _create_cpu_session(self.model_path) if self.model_path else None
        self.input_name = self.session.get_inputs()[0].name if self.session else None
        self.output_name = self.session.get_outputs()[0].name if self.session else None

    def is_available(self) -> bool:
        return self.session is not None

    def detect_landmarks_106(
        self,
        frame_bgr: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[np.ndarray]:
        """
        Dự đoán 106 điểm mốc [106, 2] trên ảnh gốc.
        Nếu bbox (x1, y1, x2, y2) không được cung cấp, sử dụng toàn bộ khung hình hoặc vùng mặt.
        """
        if not self.is_available() or frame_bgr is None:
            return None

        h, w = frame_bgr.shape[:2]
        if bbox is None:
            x1, y1, x2, y2 = 0, 0, w, h
        else:
            x1, y1, x2, y2 = bbox

        crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return None

        crop_h, crop_w = crop.shape[:2]
        input_size = (192, 192)
        resized = cv2.resize(crop, input_size)
        blob = cv2.dnn.blobFromImage(resized, 1.0 / 127.5, input_size, (127.5, 127.5, 127.5), swapRB=True)

        try:
            outputs = self.session.run([self.output_name], {self.input_name: blob})
            pred = outputs[0]  # [1, 212] hoặc [1, 106, 2]
            pts = pred.reshape(-1, 2)
            # Tọa độ chuẩn hóa về kích thước crop gốc
            pts[:, 0] = pts[:, 0] * (crop_w / input_size[0]) + max(0, x1)
            pts[:, 1] = pts[:, 1] * (crop_h / input_size[1]) + max(0, y1)
            return pts
        except Exception as err:
            print(f"[ONNX InsightFace] Lỗi inference: {err}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. Global Singletons & Public Interface
# ─────────────────────────────────────────────────────────────────────────────

_BISENET_PARSER: Optional[BiSeNetFaceParser] = None
_DEPTH_ESTIMATOR: Optional[DepthAnythingV2Estimator] = None
_INSIGHTFACE_ESTIMATOR: Optional[InsightFaceLandmarkEstimator] = None


def get_bisenet_parser() -> BiSeNetFaceParser:
    """Lấy singleton BiSeNet parser cho CPU."""
    global _BISENET_PARSER
    if _BISENET_PARSER is None:
        _BISENET_PARSER = BiSeNetFaceParser()
    return _BISENET_PARSER


def get_depth_estimator() -> DepthAnythingV2Estimator:
    """Lấy singleton DepthAnythingV2 estimator cho CPU."""
    global _DEPTH_ESTIMATOR
    if _DEPTH_ESTIMATOR is None:
        _DEPTH_ESTIMATOR = DepthAnythingV2Estimator()
    return _DEPTH_ESTIMATOR


def get_insightface_estimator() -> InsightFaceLandmarkEstimator:
    """Lấy singleton InsightFace landmark estimator cho CPU."""
    global _INSIGHTFACE_ESTIMATOR
    if _INSIGHTFACE_ESTIMATOR is None:
        _INSIGHTFACE_ESTIMATOR = InsightFaceLandmarkEstimator()
    return _INSIGHTFACE_ESTIMATOR


def is_onnx_cpu_available() -> bool:
    """Kiểm tra onnxruntime CPU execution provider có sẵn sàng không."""
    return _HAS_ORT and (ort is not None)

