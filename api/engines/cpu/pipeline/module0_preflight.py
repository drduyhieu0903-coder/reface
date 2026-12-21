"""
Module 0: Cổng Kiểm Tra Tiền Kỳ (Pre-flight Feasibility Gate)
Đánh giá độ phong phú texture trên vùng mặt trước khi đầu tư thời gian chạy SfM.
"""

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np


def estimate_face_bbox(image_path_or_bgr) -> Tuple[int, int, int, int]:
    """
    Ước lượng vùng mặt (x, y, w, h).
    Sử dụng OpenCV Haar Cascade, nếu không tìm thấy sẽ fallback về vùng trung tâm ảnh.
    """
    if isinstance(image_path_or_bgr, str):
        img = cv2.imread(image_path_or_bgr)
    else:
        img = image_path_or_bgr

    if img is None:
        return 0, 0, 100, 100

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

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
                face_cascade = classifier_cls(cascade_path)
                if hasattr(face_cascade, "empty") and not face_cascade.empty():
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    except Exception:
        faces = []

    if len(faces) > 0:
        # Chọn khuôn mặt lớn nhất
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = largest_face
        # Mở rộng nhẹ vùng nhận diện khuôn mặt
        margin_x = int(fw * 0.1)
        margin_y = int(fh * 0.1)
        nx = max(0, x - margin_x)
        ny = max(0, y - margin_y)
        nw = min(w - nx, fw + 2 * margin_x)
        nh = min(h - ny, fh + 2 * margin_y)
        return int(nx), int(ny), int(nw), int(nh)

    # Fallback: Vùng trung tâm 60% của ảnh
    cx, cy = w // 2, h // 2
    fw, fh = int(w * 0.6), int(h * 0.6)
    nx = max(0, cx - fw // 2)
    ny = max(0, cy - fh // 2)
    return int(nx), int(ny), int(min(w - nx, fw)), int(min(h - ny, fh))


def preflight_texture_check(
    frame_paths: List[str],
    face_bbox_estimator: Optional[Callable] = None,
    min_keypoints_per_face: int = 150,
) -> Tuple[bool, Dict]:
    """
    Ước lượng nhanh mật độ texture trên vùng mặt trước khi chạy SfM tốn thời gian.
    Trả về: (ok: bool, chi_tiet: dict)
    ok=False nghĩa là nên dừng và xem lại điều kiện quay trước khi chạy SfM.
    """
    if face_bbox_estimator is None:
        face_bbox_estimator = estimate_face_bbox

    orb = cv2.ORB_create(nfeatures=2000)
    counts = []
    per_frame_stats = []

    # Lấy mẫu tối đa 15 frame phân bố đều nếu video có nhiều frame để tiết kiệm RAM và thời gian
    selected_paths = frame_paths
    if len(frame_paths) > 15:
        indices = np.linspace(0, len(frame_paths) - 1, 15, dtype=int)
        selected_paths = [frame_paths[i] for i in indices]

    for path in selected_paths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # Truyền trực tiếp ảnh img đã đọc để tránh đọc lại từ đĩa
        x, y, w, h = face_bbox_estimator(img)
        face_roi = img[y : y + h, x : x + w]
        if face_roi.size == 0:
            face_roi = img

        keypoints = orb.detect(face_roi, None)
        num_kp = len(keypoints)
        counts.append(num_kp)
        per_frame_stats.append({"path": path, "keypoints": num_kp, "bbox": (x, y, w, h)})
        del img, keypoints

    mean_kp = float(np.mean(counts)) if counts else 0.0
    below_count = int(np.sum(np.array(counts) < min_keypoints_per_face)) if counts else 0
    ok = bool(mean_kp >= min_keypoints_per_face and len(counts) > 0)

    recommendation = (
        "Đạt — Mật độ texture vùng mặt đủ phong phú, có thể tiếp tục tiến trình SfM."
        if ok
        else "CẢNH BÁO: Texture vùng mặt quá thấp! "
        "Với da mặt trơn nhẵn của trẻ sơ sinh, nên bổ sung marker chấm tạm thời (temporary dot stickers), "
        "dùng ánh sáng chéo (raking light) để lộ vân da, hoặc quay khoảng cách gần hơn."
    )

    details = {
        "ok": ok,
        "mean_keypoints_per_frame": round(mean_kp, 1),
        "min_required": min_keypoints_per_face,
        "total_frames_checked": len(counts),
        "frames_below_threshold": below_count,
        "recommendation": recommendation,
        "per_frame_stats": per_frame_stats,
    }

    return ok, details
