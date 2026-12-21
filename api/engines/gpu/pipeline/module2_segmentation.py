"""
Module 2: Phân Đoạn Nền & Nới Biên Mask (Face Segmentation & Margin Dilation)
Bảo vệ toàn vẹn vùng mô mềm giải phẫu (môi - vòm miệng - cánh mũi) bằng cách nới biên 5-8%.
Không che khuất vị trí các thẻ mã ArUco.
"""

import os
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np


def dilate_segmentation_mask(mask: np.ndarray, dilation_px: int = 15) -> np.ndarray:
    """
    Nới rộng mask phân đoạn để tránh cắt mất viền mũi/môi khi mask
    dự đoán hơi hẹp so với ranh giới thật của mô mềm.
    """
    if dilation_px <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
    return cv2.dilate(mask, kernel, iterations=1)


def segment_and_mask_face(
    image_path_or_bgr,
    face_bbox: Optional[Tuple[int, int, int, int]] = None,
    aruco_corners: Optional[list] = None,
    dilation_percent: float = 0.08,
    output_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tách nền và cô lập vùng quan tâm (ROI khuôn mặt + ArUco marker).
    Tự động nới biên 5-8% kích thước bounding box để bảo vệ giải phẫu mũi - môi.
    Bảo toàn toàn bộ pixel tại vùng có gắn ArUco marker.
    """
    if isinstance(image_path_or_bgr, str):
        img = cv2.imread(image_path_or_bgr)
    else:
        img = image_path_or_bgr

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # 0. Thử phân đoạn da mặt chuẩn xác bằng BiSeNet ONNX CPU nếu đã tải mô hình
    try:
        from .onnx_cpu_engine import get_bisenet_parser
    except Exception:
        try:
            from api.engines.gpu.pipeline.onnx_cpu_engine import get_bisenet_parser
        except Exception:
            get_bisenet_parser = None

    if get_bisenet_parser is not None:
        try:
            parser = get_bisenet_parser()
            if parser is not None and parser.is_available():
                bisenet_mask, _ = parser.parse_face(img)
                if bisenet_mask is not None and np.sum(bisenet_mask > 0) > (h * w * 0.04):
                    mask = bisenet_mask.copy()
                    # Bảo vệ thêm vùng ArUco marker
                    if aruco_corners is not None and len(aruco_corners) > 0:
                        for c in aruco_corners:
                            pts = np.int32(c).reshape((-1, 2))
                            cv2.fillPoly(mask, [pts], 255)
                            rect = cv2.boundingRect(pts)
                            mx, my, mw, mh = rect
                            pad_m = max(35, int(max(mw, mh) * 0.6))
                            cv2.rectangle(mask, (max(0, mx - pad_m), max(0, my - pad_m)), (min(w, mx + mw + pad_m), min(h, my + mh + pad_m)), 255, -1)
                    dilation_px = max(10, int(min(w, h) * 0.025))
                    mask = dilate_segmentation_mask(mask, dilation_px=dilation_px)
                    mask_blurred = cv2.GaussianBlur(mask, (15, 15), 0)
                    alpha = (mask_blurred.astype(np.float32) / 255.0)[:, :, np.newaxis]
                    masked_img = (img.astype(np.float32) * alpha).astype(np.uint8)
                    if output_path is not None:
                        if not (isinstance(image_path_or_bgr, str) and os.path.abspath(output_path) == os.path.abspath(image_path_or_bgr)):
                            cv2.imwrite(output_path, masked_img)
                    return masked_img, mask
        except Exception as e_bs:
            pass

    # 1. Xác định vùng mặt (Haar Cascade / BBox Fallback)
    if face_bbox is not None:
        x, y, fw, fh = face_bbox
    else:
        faces = []
        try:
            classifier_cls = getattr(cv2, "CascadeClassifier", None)
            if classifier_cls is None and hasattr(cv2, "objdetect"):
                classifier_cls = getattr(cv2.objdetect, "CascadeClassifier", None)

            if classifier_cls is not None:
                cascade_path = getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml"
                if not os.path.exists(cascade_path):
                    for cand in [
                        "haarcascade_frontalface_default.xml",
                        "pipeline/haarcascade_frontalface_default.xml",
                        str(Path(__file__).parent / "haarcascade_frontalface_default.xml"),
                    ]:
                        if os.path.exists(cand):
                            cascade_path = cand
                            break
                if os.path.exists(cascade_path):
                    cascade = classifier_cls(cascade_path)
                    if hasattr(cascade, "empty") and not cascade.empty():
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
        except Exception:
            faces = []

        if len(faces) > 0:
            # Lọc bỏ các box quá nhỏ (nhiễu bóng râm/vải áo)
            valid_faces = [f for f in faces if f[2] >= int(w * 0.22) and f[3] >= int(h * 0.18)]
            if len(valid_faces) > 0:
                x, y, fw, fh = max(valid_faces, key=lambda f: f[2] * f[3])
            else:
                # Không phát hiện được khuôn mặt tin cậy -> Giữ nguyên 100% khung hình
                mask.fill(255)
                return img.copy(), mask
        else:
            # Fallback an toàn: giữ nguyên 100% khung hình, không cắt lẹm
            mask.fill(255)
            return img.copy(), mask

    # Nới biên giải phẫu toàn diện (Forehead Cranial & Temporal Margin Expansion)
    # Vùng trán (+45% chiều cao) bảo vệ trán, chân tóc và thẻ ArUco 30mm
    # Vùng 2 bên gò má/thái dương (+35% chiều rộng)
    # Vùng dưới cằm (+30% chiều cao) bảo vệ thẻ ArUco cằm 15mm
    pad_top = int(fh * max(0.45, dilation_percent + 0.15))
    pad_bottom = int(fh * max(0.30, dilation_percent))
    pad_side = int(fw * max(0.35, dilation_percent))

    x1 = max(0, x - pad_side)
    y1 = max(0, y - pad_top)
    x2 = min(w, x + fw + pad_side)
    y2 = min(h, y + fh + pad_bottom)

    # Khung bao trọn đầu và khuôn mặt dạng chữ nhật an toàn, không bao giờ cắt lẹm sọ và mang tai
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    # 2. Bảo vệ các vùng chứa ArUco marker để không bao giờ bị mask cắt mất
    if aruco_corners is not None and len(aruco_corners) > 0:
        for c in aruco_corners:
            pts = np.int32(c).reshape((-1, 2))
            cv2.fillPoly(mask, [pts], 255)
            rect = cv2.boundingRect(pts)
            mx, my, mw, mh = rect
            pad_m = max(35, int(max(mw, mh) * 0.6))
            cv2.rectangle(mask, (max(0, mx - pad_m), max(0, my - pad_m)), (min(w, mx + mw + pad_m), min(h, my + mh + pad_m)), 255, -1)

    # Nới biên mask tổng thể
    dilation_px = max(8, int(min(w, h) * 0.02))
    mask = dilate_segmentation_mask(mask, dilation_px=dilation_px)

    # Làm mờ biên mask để chuyển tiếp mềm mại
    mask_blurred = cv2.GaussianBlur(mask, (15, 15), 0)
    alpha = (mask_blurred.astype(np.float32) / 255.0)[:, :, np.newaxis]

    masked_img = (img.astype(np.float32) * alpha).astype(np.uint8)

    if output_path is not None:
        # Bảo vệ tuyệt đối: không ghi đè phá hủy file ảnh gốc
        if not (isinstance(image_path_or_bgr, str) and os.path.abspath(output_path) == os.path.abspath(image_path_or_bgr)):
            cv2.imwrite(output_path, masked_img)

    return masked_img, mask
