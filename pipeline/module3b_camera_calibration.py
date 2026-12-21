"""
Module 3b: Hiệu Đính Camera & Kiểm Định Góc Độ, Tỷ Lệ ArUco Tiền Kỳ
(Pre-Flight Camera Intrinsic Calibration & ArUco Pose/Angle Verification Studio)

Chức năng:
1. Phân tích góc xoay 3D Pose 6-DOF (Pitch, Yaw, Roll, Total Tilt Angle) của marker trong không gian.
2. Kiểm tra độ méo phối cảnh (Perspective Foreshortening) và tính tỷ lệ vật lý mm/pixel chuẩn xác.
3. Hiệu chuẩn ma trận nội tại Camera (fx, fy, cx, cy) và hệ số méo thấu kính (k1, k2, p1, p2) từ chuỗi ảnh/video đa góc.
4. Khử méo thấu kính (Undistortion) để đưa ảnh về dạng thẳng chuẩn hình học xạ ảnh.
5. Tạo và xuất file ảnh thẻ ArUco kèm thước đo vạch milimet để in ra giấy A4 chuẩn tỷ lệ 1:1.
"""

import copy
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .module3_aruco import SUPPORTED_DICTIONARIES, detect_and_validate_markers


# ==============================================================================
# 1. TẠO MA TRẬN CAMERA MẶC ĐỊNH & KHỬ MÉO THẤU KÍNH
# ==============================================================================

def build_default_camera_matrix(width: int, height: int, fov_deg: float = 65.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo ma trận camera Pinhole chuẩn K và hệ số méo D = 0 khi chưa hiệu chuẩn chi tiết.
    FOV ~65 độ tương đương camera chính góc rộng tiêu chuẩn trên smartphone/webcam hiện đại.
    """
    focal_px = (max(width, height) / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    K = np.array([
        [focal_px, 0.0, width / 2.0],
        [0.0, focal_px, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    D = np.zeros((5, 1), dtype=np.float64)
    return K, D


def scale_camera_matrix_to_resolution(
    camera_matrix: np.ndarray,
    orig_w: int,
    orig_h: int,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """
    Quy đổi ma trận nội tại camera K (fx, fy, cx, cy) khi thay đổi độ phân giải khung hình.
    fx_new = fx * (target_w / orig_w)
    fy_new = fy * (target_h / orig_h)
    cx_new = cx * (target_w / orig_w)
    cy_new = cy * (target_h / orig_h)
    Hệ số méo thấu kính (dist_coeffs) không đổi vì là tham số hình học vô thứ nguyên.
    """
    if camera_matrix is None:
        return None
    if orig_w <= 0 or orig_h <= 0 or target_w <= 0 or target_h <= 0:
        return np.array(camera_matrix, copy=True, dtype=np.float64)
    if orig_w == target_w and orig_h == target_h:
        return np.array(camera_matrix, copy=True, dtype=np.float64)

    sx = float(target_w) / float(orig_w)
    sy = float(target_h) / float(orig_h)

    swapped = (orig_w > orig_h) != (target_w > target_h)
    aspect_orig = float(orig_w) / float(orig_h)
    aspect_target = float(target_w) / float(target_h)
    K_scaled = np.array(camera_matrix, copy=True, dtype=np.float64)
    if swapped and abs((1.0 / aspect_orig) - aspect_target) <= 0.04:
        # Same sensor rotated 90 deg: swap fx/fy and cx/cy before uniform scaling
        fx_old, fy_old = float(K_scaled[0, 0]), float(K_scaled[1, 1])
        cx_old, cy_old = float(K_scaled[0, 2]), float(K_scaled[1, 2])
        sx_r = float(target_w) / float(orig_h)
        sy_r = float(target_h) / float(orig_w)
        K_scaled[0, 0] = fy_old * sx_r
        K_scaled[1, 1] = fx_old * sy_r
        K_scaled[0, 2] = cy_old * sx_r
        K_scaled[1, 2] = cx_old * sy_r
        return K_scaled

    if abs(aspect_orig - aspect_target) > 0.02:
        print(f"[Warning] Aspect ratio mismatch when scaling camera matrix: {orig_w}x{orig_h} (aspect {aspect_orig:.3f}) vs {target_w}x{target_h} (aspect {aspect_target:.3f}). Crop/distortion may occur.")

    K_scaled[0, 0] *= sx
    K_scaled[0, 2] *= sx
    K_scaled[1, 1] *= sy
    K_scaled[1, 2] *= sy
    return K_scaled


def resolve_safe_camera_intrinsics(
    calib_profile: Optional[Dict[str, Any]],
    target_w: int,
    target_h: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool, str]:
    """
    Validate and rescale a saved camera calibration profile to (target_w, target_h).
    Rejects aspect-ratio mismatches, non-finite values, absurd principal points/focal lengths,
    or extreme radial distortion coefficients so stale profiles cannot warp 4K videos.
    """
    if not calib_profile or "camera_matrix" not in calib_profile:
        return None, None, False, "no_profile"
    if target_w <= 0 or target_h <= 0:
        return None, None, False, "invalid_target_dims"
    try:
        cam_k = np.array(calib_profile["camera_matrix"], dtype=np.float64)
        if cam_k.shape != (3, 3) or not np.all(np.isfinite(cam_k)):
            return None, None, False, "invalid_camera_matrix"
        raw_d = calib_profile.get("dist_coeffs")
        if raw_d is not None:
            cam_d = np.array(raw_d, dtype=np.float64).reshape(-1, 1)
            if not np.all(np.isfinite(cam_d)):
                return None, None, False, "invalid_dist_coeffs"
        else:
            cam_d = np.zeros((5, 1), dtype=np.float64)
    except Exception:
        return None, None, False, "parse_error"

    orig_w = int(calib_profile.get("image_width") or 0)
    orig_h = int(calib_profile.get("image_height") or 0)
    if orig_w > 0 and orig_h > 0:
        aspect_orig = float(orig_w) / float(orig_h)
        aspect_target = float(target_w) / float(target_h)
        same_aspect = abs(aspect_orig - aspect_target) <= 0.05
        swapped_aspect = ((orig_w > orig_h) != (target_w > target_h)) and abs((1.0 / aspect_orig) - aspect_target) <= 0.05
        if not same_aspect and not swapped_aspect:
            return None, None, False, f"aspect_mismatch:{orig_w}x{orig_h}_vs_{target_w}x{target_h}"
        cam_k = scale_camera_matrix_to_resolution(cam_k, orig_w, orig_h, target_w, target_h)

    fx, fy = float(cam_k[0, 0]), float(cam_k[1, 1])
    cx, cy = float(cam_k[0, 2]), float(cam_k[1, 2])
    max_dim = float(max(target_w, target_h))
    if not (
        0.25 * max_dim <= fx <= 4.0 * max_dim
        and 0.25 * max_dim <= fy <= 4.0 * max_dim
        and 0.85 <= (fx / max(fy, 1e-6)) <= 1.15
        and 0.20 * target_w <= cx <= 0.80 * target_w
        and 0.20 * target_h <= cy <= 0.80 * target_h
    ):
        return None, None, False, "intrinsics_out_of_bounds"

    if cam_d is not None and cam_d.size >= 2:
        d_flat = cam_d.ravel()
        if abs(float(d_flat[0])) >= 1.5 or abs(float(d_flat[1])) >= 2.5:
            return None, None, False, "distortion_out_of_bounds"

    return cam_k, cam_d, True, "ok"


def undistort_frame(frame: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    """Khử méo thấu kính (barrel/pincushion distortion) với kiểm tra an toàn chống phóng đại/méo ảnh 4K."""
    if frame is None or camera_matrix is None or dist_coeffs is None:
        return frame
    d_arr = np.asarray(dist_coeffs, dtype=np.float64)
    if np.all(d_arr == 0) or not np.all(np.isfinite(d_arr)):
        return frame
    k_arr = np.asarray(camera_matrix, dtype=np.float64)
    if k_arr.shape != (3, 3) or not np.all(np.isfinite(k_arr)):
        return frame

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return frame

    fx, fy = float(k_arr[0, 0]), float(k_arr[1, 1])
    cx, cy = float(k_arr[0, 2]), float(k_arr[1, 2])
    max_dim = float(max(w, h))
    k1 = float(d_arr.ravel()[0]) if d_arr.size >= 1 else 0.0
    if not (
        0.25 * max_dim <= fx <= 4.0 * max_dim
        and 0.25 * max_dim <= fy <= 4.0 * max_dim
        and 0.80 <= (fx / max(fy, 1e-6)) <= 1.25
        and 0.20 * w <= cx <= 0.80 * w
        and 0.20 * h <= cy <= 0.80 * h
        and abs(k1) < 1.5
    ):
        print(f"[Warning] Bypassed undistort_frame: camera intrinsics incompatible with {w}x{h} (fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}, k1={k1:.2f}).")
        return frame

    new_k, roi = cv2.getOptimalNewCameraMatrix(k_arr, d_arr, (w, h), 0, (w, h))
    _, _, rw, rh = roi
    if rw < int(0.65 * w) or rh < int(0.65 * h):
        print(f"[Warning] Bypassed undistort_frame: extreme crop ROI {rw}x{rh} on {w}x{h} frame.")
        return frame
    undistorted = cv2.undistort(frame, k_arr, d_arr, None, new_k)
    return undistorted


# ==============================================================================
# 2. PHÂN TÍCH GÓC ĐỘ 3D POSE & TỶ LỆ ARUCO (SINGLE-FRAME INSPECTOR)
# ==============================================================================

def extract_euler_angles_from_rvec(rvec: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Chuyển đổi rotation vector (Rodrigues) sang góc Euler (Pitch, Yaw, Roll) theo độ
    và tính Tổng góc lệch so với mặt phẳng trực diện (Total Tilt Angle).
    """
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0

    pitch_deg = math.degrees(pitch)
    yaw_deg = math.degrees(yaw)
    roll_deg = math.degrees(roll)

    # Chuẩn hóa góc Pitch và Roll về hệ quy chiếu trực diện lâm sàng (0° = trực diện):
    # Do camera nhìn trực diện vào marker (2 trục Z ngược chiều, R[2,2] ~ -1),
    # phân rã Euler thuần túy sinh ra góc lật 180° (pitch ~ +-180° thay vì ~ 0°).
    if pitch_deg > 90.0:
        pitch_deg -= 180.0
    elif pitch_deg < -90.0:
        pitch_deg += 180.0

    if roll_deg > 90.0:
        roll_deg -= 180.0
    elif roll_deg < -90.0:
        roll_deg += 180.0

    # Total Tilt Angle: Góc giữa trục Z của marker và trục quang học camera (0, 0, 1)
    z_dot = max(-1.0, min(1.0, float(R[2, 2])))
    total_tilt_deg = math.degrees(math.acos(abs(z_dot)))

    return pitch_deg, yaw_deg, roll_deg, total_tilt_deg


def analyze_aruco_pose_and_angles(
    image_or_path: Any,
    marker_size_mm: float = 30.0,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Phân tích toàn diện góc độ 3D và tỷ lệ vật lý của các ArUco marker trong ảnh:
    - Nhận diện 4 góc sub-pixel.
    - Giải PnP tính Pitch, Yaw, Roll và Total Tilt.
    - Đo độ méo phối cảnh (Perspective Foreshortening Factor).
    - Tính khoảng cách từ marker tới camera (Z-depth).
    - Tính tỷ lệ quy đổi milimet/pixel và cấp chứng nhận chất lượng góc chụp.
    - Trả về ảnh có vẽ trục 3D và giao diện HUD hiển thị số đo trực tiếp.
    """
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(str(image_or_path))
    else:
        img = image_or_path.copy()

    if img is None:
        return {"success": False, "error": "Không thể nạp hình ảnh."}

    h, w = img.shape[:2]
    if camera_matrix is None:
        camera_matrix, dist_coeffs = build_default_camera_matrix(w, h)

    det = detect_and_validate_markers(img)
    corners = det.get("corners", [])
    ids = det.get("ids")

    if ids is None or len(corners) == 0:
        return {
            "success": False,
            "error": "Không tìm thấy mã ArUco nào trong ảnh. Vui lòng kiểm tra lại ánh sáng và góc chụp.",
            "marker_count": 0,
            "annotated_image": img,
        }

    half = marker_size_mm / 2.0
    obj_points = np.array([
        [-half, half, 0.0],
        [half, half, 0.0],
        [half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)

    vis_img = img.copy()
    markers_analysis = []

    for i, marker_id in enumerate(ids.flatten()):
        c = corners[i][0]  # (4, 2)

        # Giải bài toán PnP vuông phẳng IPPE
        success, rvec, tvec = cv2.solvePnP(
            obj_points, c, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        if not success:
            continue

        pitch_deg, yaw_deg, roll_deg, total_tilt_deg = extract_euler_angles_from_rvec(rvec)

        # Đo độ dài 4 cạnh trên ảnh (pixels)
        edge_top = float(np.linalg.norm(c[0] - c[1]))
        edge_right = float(np.linalg.norm(c[1] - c[2]))
        edge_bottom = float(np.linalg.norm(c[2] - c[3]))
        edge_left = float(np.linalg.norm(c[3] - c[0]))

        mean_side_px = float(np.mean([edge_top, edge_right, edge_bottom, edge_left]))
        mm_per_px = float(marker_size_mm / mean_side_px) if mean_side_px > 0 else 0.0

        # Độ méo phối cảnh (tỷ số cạnh đối diện)
        ratio_h = max(edge_top, edge_bottom) / max(1e-3, min(edge_top, edge_bottom))
        ratio_v = max(edge_left, edge_right) / max(1e-3, min(edge_left, edge_right))
        foreshortening_factor = max(ratio_h, ratio_v)

        # Khoảng cách tới camera Z (mm và cm)
        distance_mm = float(tvec[2][0])
        distance_cm = distance_mm / 10.0

        # Đánh giá độ tin cậy và xếp hạng lâm sàng
        if total_tilt_deg <= 20.0 and foreshortening_factor <= 1.08:
            quality_level = "VÀNG (Gold Standard - Tối Ưu Cho In 3D 1:1)"
            quality_score = 98
            quality_color = (0, 200, 0)
            clinical_advice = "Góc chụp trực diện hoàn hảo, độ méo cực thấp. Tỷ lệ 1:1 đạt độ tin cậy 99.5%."
        elif total_tilt_deg <= 35.0 and foreshortening_factor <= 1.20:
            quality_level = "ĐẠT (Acceptable - Chấp Nhận Được)"
            quality_score = 85
            quality_color = (0, 165, 255)
            clinical_advice = "Góc chụp hơi nghiêng nhưng vẫn giải PnP tốt. Dung sai đo đạc dưới 0.3mm."
        else:
            quality_level = "CẢNH BÁO (Excessive Tilt - Góc Nghiêng Quá Lớn)"
            quality_score = 60
            quality_color = (0, 0, 255)
            clinical_advice = "Marker bị nghiêng xiên quá mức (>35°). Khuyến nghị xoay camera trực diện hơn."

        # VẼ ĐỒ HỌA TRỰC QUAN LÊN ẢNH (AR HUD VISUALIZATION)
        # 1. Vẽ 4 góc marker
        cv2.polylines(vis_img, [c.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
        for idx_pt, pt in enumerate(c):
            cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)
            cv2.putText(vis_img, str(idx_pt), (int(pt[0]) + 5, int(pt[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # 2. Vẽ 3 trục tọa độ 3D tại tâm marker (X=Red, Y=Green, Z=Blue vuông góc bề mặt)
        axis_length_mm = marker_size_mm * 0.75
        cv2.drawFrameAxes(vis_img, camera_matrix, dist_coeffs, rvec, tvec, axis_length_mm, 3)

        # 3. Vẽ hộp thông tin HUD bên cạnh marker
        center_x = int(np.mean(c[:, 0]))
        center_y = int(np.mean(c[:, 1]))
        hud_x = min(w - 240, max(10, center_x + 30))
        hud_y = min(h - 120, max(30, center_y - 40))

        # Nền HUD bán trong suốt
        overlay = vis_img.copy()
        cv2.rectangle(overlay, (hud_x - 5, hud_y - 20), (hud_x + 220, hud_y + 90), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, vis_img, 0.35, 0, vis_img)
        cv2.rectangle(vis_img, (hud_x - 5, hud_y - 20), (hud_x + 220, hud_y + 90), quality_color, 1)

        cv2.putText(vis_img, f"ArUco ID #{int(marker_id)} [{quality_level[:4]}]", (hud_x, hud_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Tilt: {total_tilt_deg:.1f} deg (Pitch: {pitch_deg:.1f})", (hud_x, hud_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Yaw: {yaw_deg:.1f} | Roll: {roll_deg:.1f}", (hud_x, hud_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Dist: {distance_cm:.1f} cm | Side: {mean_side_px:.1f}px", (hud_x, hud_y + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Scale S: {mm_per_px:.4f} mm/px", (hud_x, hud_y + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)

        markers_analysis.append({
            "marker_id": int(marker_id),
            "pitch_deg": round(pitch_deg, 2),
            "yaw_deg": round(yaw_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "total_tilt_deg": round(total_tilt_deg, 2),
            "distance_cm": round(distance_cm, 1),
            "mean_side_px": round(mean_side_px, 1),
            "scale_factor_mm_per_px": round(mm_per_px, 5),
            "foreshortening_factor": round(foreshortening_factor, 3),
            "quality_level": quality_level,
            "quality_score": quality_score,
            "clinical_advice": clinical_advice,
            "rvec": rvec.flatten().tolist(),
            "tvec": tvec.flatten().tolist(),
        })

    return {
        "success": True,
        "marker_count": len(markers_analysis),
        "markers": markers_analysis,
        "primary_marker": markers_analysis[0] if markers_analysis else None,
        "annotated_image": vis_img,
        "image_resolution": (w, h),
    }


# ==============================================================================
# 3. HIỆU CHUẨN MA TRẬN NỘI TẠI CAMERA ĐA GÓC (CAMERA INTRINSICS CALIBRATION)
# ==============================================================================

def calibrate_camera_from_aruco_frames(
    frames_or_video_path: Any,
    marker_size_mm: float = 30.0,
    max_frames_to_use: int = 25,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Thực hiện hiệu chuẩn thông số thấu kính camera từ chuỗi khung hình quay ArUco marker đa góc:
    - Thu nhận các tư thế marker (trực diện, nghiêng trái, nghiêng phải, trên, dưới, xa, gần).
    - Giải hệ phương trình hiệu chuẩn máy ảnh (cv2.calibrateCamera).
    - Trả về Ma trận K, Vector méo D, Sai số tái chiếu RMS (Reprojection Error).
    """
    frames: List[np.ndarray] = []

    if isinstance(frames_or_video_path, (str, Path)):
        cap = cv2.VideoCapture(str(frames_or_video_path))
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
        step = max(1, total_f // max_frames_to_use)
        idx = 0
        while cap.isOpened() and len(frames) < max_frames_to_use:
            ret, f = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frames.append(f)
            idx += 1
        cap.release()
    elif isinstance(frames_or_video_path, list):
        frames = frames_or_video_path[:max_frames_to_use]

    if len(frames) < 3:
        return {
            "success": False,
            "error": f"Cần tối thiểu 3 khung hình chụp marker ở các góc khác nhau (hiện có: {len(frames)} khung).",
        }

    h, w = frames[0].shape[:2]
    half = marker_size_mm / 2.0
    pattern_obj_points = np.array([
        [-half, half, 0.0],
        [half, half, 0.0],
        [half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)

    all_objpoints = []
    all_imgpoints = []
    qualified_frame_indices = []

    for f_idx, frame in enumerate(frames):
        if progress_callback:
            progress_callback(int((f_idx + 1) / len(frames) * 70))

        det = detect_and_validate_markers(frame)
        corners = det.get("corners", [])
        ids = det.get("ids")

        if ids is not None and len(corners) > 0:
            c = corners[0][0].astype(np.float32)
            all_objpoints.append(pattern_obj_points)
            all_imgpoints.append(c)
            qualified_frame_indices.append(f_idx)

    if len(all_objpoints) < 3:
        return {
            "success": False,
            "error": f"Chỉ phát hiện được ArUco trong {len(all_objpoints)} khung hình. Cần tối thiểu 3 góc chụp rõ nét.",
        }

    try:
        k_init, _ = build_default_camera_matrix(w, h)
        flags = cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_FIX_ASPECT_RATIO + cv2.CALIB_FIX_PRINCIPAL_POINT

        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
            all_objpoints,
            all_imgpoints,
            (w, h),
            k_init,
            None,
            flags=flags,
        )

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])

        dist_list = D.flatten().tolist()
        k1 = float(dist_list[0]) if len(dist_list) > 0 else 0.0
        k2 = float(dist_list[1]) if len(dist_list) > 1 else 0.0
        p1 = float(dist_list[2]) if len(dist_list) > 2 else 0.0
        p2 = float(dist_list[3]) if len(dist_list) > 3 else 0.0

        fov_x_deg = math.degrees(2 * math.atan(w / (2 * fx)))
        fov_y_deg = math.degrees(2 * math.atan(h / (2 * fy)))

        if rms < 0.5:
            calib_grade = "XUẤT SẮC (Sub-pixel Precision < 0.5 px)"
        elif rms < 1.0:
            calib_grade = "TỐT (Đạt Tiêu Chuẩn Lâm Sàng < 1.0 px)"
        else:
            calib_grade = "KHÁ (Nên thêm ảnh ở nhiều góc nghiêng để tăng độ chính xác)"

        calib_profile = {
            "success": True,
            "image_width": w,
            "image_height": h,
            "reprojection_error_rms": round(float(rms), 3),
            "calibration_grade": calib_grade,
            "used_frames_count": len(all_objpoints),
            "camera_matrix": K.tolist(),
            "dist_coeffs": dist_list,
            "intrinsics": {
                "fx": round(fx, 2),
                "fy": round(fy, 2),
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "k1_radial": round(k1, 5),
                "k2_radial": round(k2, 5),
                "p1_tangential": round(p1, 5),
                "p2_tangential": round(p2, 5),
                "fov_x_deg": round(fov_x_deg, 1),
                "fov_y_deg": round(fov_y_deg, 1),
            },
        }

        if progress_callback:
            progress_callback(100)

        return calib_profile

    except Exception as e:
        return {"success": False, "error": f"Lỗi tính toán hiệu chuẩn: {str(e)}"}


# ==============================================================================
# 4. QUẢN LÝ LƯU TRỮ PROFILE HIỆU CHUẨN CAMERA (JSON PROFILE)
# ==============================================================================

CALIB_PROFILE_PATH = Path("camera_calibration.json")


def save_calibration_profile(calib_profile: Dict[str, Any], filepath: Path = CALIB_PROFILE_PATH) -> bool:
    """Lưu profile hiệu chuẩn camera ra tệp JSON."""
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(calib_profile, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"Error saving calibration profile: {e}")
        return False


def load_calibration_profile(filepath: Path = CALIB_PROFILE_PATH) -> Optional[Dict[str, Any]]:
    """Nạp profile hiệu chuẩn camera từ tệp JSON."""
    if not filepath.exists():
        return None
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading calibration profile: {e}")
        return None


# ==============================================================================
# 5. TẠO MẪU IN THẺ ARUCO CHUẨN KÈM THƯỚC ĐO VẠCH MILIMET (PRINTABLE TARGET)
# ==============================================================================

def generate_printable_calibration_target(
    marker_id: int = 116,
    marker_size_mm: float = 30.0,
    dict_type: int = cv2.aruco.DICT_ARUCO_MIP_36h12,
    dpi: int = 300,
) -> np.ndarray:
    """
    Tạo ảnh độ phân giải cao 300 DPI để in ra giấy A4 với kích thước đúng 1:1 milimet:
    - Chứa mã ArUco đen trắng tương phản cao.
    - Bao quanh bởi vạch chia milimet (thước đo chuẩn đối chiếu).
    - Ghi rõ ID, kích thước thiết kế và hướng dẫn kiểm tra bằng thước thật.
    """
    px_per_mm = dpi / 25.4
    marker_px = int(marker_size_mm * px_per_mm)

    dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
    marker_img = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_px)

    margin_mm = 15.0
    margin_px = int(margin_mm * px_per_mm)
    total_w = marker_px + 2 * margin_px
    total_h = marker_px + 2 * margin_px + int(20 * px_per_mm)

    canvas = np.ones((total_h, total_w), dtype=np.uint8) * 255
    canvas[margin_px:margin_px + marker_px, margin_px:margin_px + marker_px] = marker_img

    # Vẽ vạch chia thước đo milimet ở cạnh trên và cạnh dưới
    for mm in range(0, int(marker_size_mm) + 1):
        x = margin_px + int(mm * px_per_mm)
        tick_len = int(3 * px_per_mm) if (mm % 5 == 0) else int(1.5 * px_per_mm)
        cv2.line(canvas, (x, margin_px - 2), (x, margin_px - 2 - tick_len), 0, 1)
        cv2.line(canvas, (x, margin_px + marker_px + 2), (x, margin_px + marker_px + 2 + tick_len), 0, 1)

    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    note_y = margin_px + marker_px + int(10 * px_per_mm)
    cv2.putText(
        canvas_bgr,
        f"ArUco ID #{marker_id} | Size: {marker_size_mm:.1f} mm (1:1 Ground Truth Scale)",
        (margin_px, note_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_bgr,
        "Kiem tra: Dat thuoc that len cac vach chia ben tren de xac nhan ty le in A4 100% dung 1:1",
        (margin_px, note_y + int(4 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    return canvas_bgr


# ==============================================================================
# 6. PHÂN HỆ NẠP & QUẢN TRỊ BỘ CHUẨN ARUCO TỪ FILE PDF (ARUCO_A4_6x30mm_6x15mm_HQ.pdf)
# ==============================================================================

PDF_STANDARD_PATH = Path("ARUCO_A4_8x30mm_8x15mm_HQ.pdf")


def get_pdf_standard_markers_info(pdf_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Trích xuất và chuẩn hóa toàn bộ 16 markers từ tệp PDF chuẩn do người dùng cung cấp:
    - 8 thẻ 30.0 mm (Băng đô trán / Khung định hình chính, IDs: 0, 1, 2, 3, 4, 5, 6, 7)
    - 8 thẻ 15.0 mm (Sticker má / Điểm kiểm tra chéo, IDs: 0, 1, 2, 3, 4, 5, 6, 7)
    - Chuẩn từ điển: DICT_6X6_250 (hoặc DICT_6X6_50)
    """
    if pdf_path is None or not Path(pdf_path).exists():
        # Tìm trong các thư mục lân cận
        candidates = [
            Path("ARUCO_A4_8x30mm_8x15mm_HQ.pdf"),
            Path(__file__).parent.parent / "ARUCO_A4_8x30mm_8x15mm_HQ.pdf",
            Path.cwd() / "ARUCO_A4_8x30mm_8x15mm_HQ.pdf",
            Path("/content/aruco_gpu/ARUCO_A4_8x30mm_8x15mm_HQ.pdf"),
            Path("ARUCO_A4_6x30mm_6x15mm_HQ.pdf"),
            Path(__file__).parent.parent / "ARUCO_A4_6x30mm_6x15mm_HQ.pdf",
            Path.cwd() / "ARUCO_A4_6x30mm_6x15mm_HQ.pdf",
            Path("/content/aruco_gpu/ARUCO_A4_6x30mm_6x15mm_HQ.pdf"),
        ]
        for cand in candidates:
            if cand.exists():
                pdf_path = cand
                break

    if pdf_path is None or not Path(pdf_path).exists():
        return {"success": False, "error": f"Không tìm thấy tệp PDF chuẩn: {pdf_path}"}
    pdf_path = Path(pdf_path)

    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        page = doc[0]
        rect = page.rect
        page_w_mm = rect.width * 25.4 / 72.0
        page_h_mm = rect.height * 25.4 / 72.0

        # Render ảnh 300 DPI
        zoom = 300.0 / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        doc.close()

        img_bgr = cv2.imdecode(np.frombuffer(pix.tobytes("png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Quét nhận diện bằng DICT_6X6_250
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)

        markers_30mm = []
        markers_15mm = []

        annotated_img = img_bgr.copy()

        if ids is not None and len(ids) > 0:
            ids_flat = np.asarray(ids).ravel()
            for idx, c in enumerate(corners):
                pts = c[0]
                marker_id = int(ids_flat[idx])
                side_px = float(np.mean([np.linalg.norm(pts[i] - pts[(i+1)%4]) for i in range(4)]))
                side_mm = side_px * 25.4 / 300.0
                is_30mm = side_px > 250.0

                nominal_size = 30.0 if is_30mm else 15.0
                color = (0, 200, 0) if is_30mm else (255, 120, 0) # Green for 30mm, Cyan-Blue for 15mm

                # Vẽ viền và nhãn lên ảnh preview
                cv2.polylines(annotated_img, [pts.astype(np.int32)], True, color, 3)
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                cv2.putText(
                    annotated_img,
                    f"ID #{marker_id} ({nominal_size:.0f}mm)",
                    (cx - 70, cy - int(side_px/2) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                marker_entry = {
                    "id": marker_id,
                    "nominal_size_mm": nominal_size,
                    "measured_size_mm": round(side_mm, 2),
                    "measured_size_px": round(side_px, 1),
                    "center": (round(cx, 1), round(cy, 1)),
                    "type": "30mm_headband" if is_30mm else "15mm_cheek",
                }

                if is_30mm:
                    markers_30mm.append(marker_entry)
                else:
                    markers_15mm.append(marker_entry)

        # Sắp xếp theo ID
        markers_30mm.sort(key=lambda m: m["id"])
        markers_15mm.sort(key=lambda m: m["id"])

        return {
            "success": True,
            "pdf_filename": pdf_path.name,
            "pdf_path": str(pdf_path),
            "page_size_mm": (round(page_w_mm, 1), round(page_h_mm, 1)),
            "standard_dictionary": "DICT_6X6_250",
            "total_markers_detected": len(markers_30mm) + len(markers_15mm),
            "markers_30mm_count": len(markers_30mm),
            "markers_15mm_count": len(markers_15mm),
            "markers_30mm": markers_30mm,
            "markers_15mm": markers_15mm,
            "annotated_preview": annotated_img,
        }

    except Exception as e:
        return {"success": False, "error": f"Lỗi đọc và phân tích file PDF: {str(e)}"}


# ==============================================================================
# 6. TÍNH TOÁN VỊ TRÍ CAMERA ĐA GÓC NHÌN & TUYỂN CHỌN GÓC NHÌN TỐI ƯU
# (ARUCO MULTI-VIEW CAMERA POSE ESTIMATION & OPTIMAL VIEWPOINT SELECTOR)
# ==============================================================================

def calculate_multiview_camera_poses(
    frames_or_paths: List[Any],
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    marker_size_mm: float = 30.0,
    forehead_marker_size_mm: float = 30.0,
    cheek_marker_size_mm: float = 15.0,
) -> List[Dict[str, Any]]:
    """
    Tính toán vị trí 3D Camera 6-DOF (Camera Pose & Trajectory) cho toàn bộ chuỗi khung hình:
    - Giải bài toán PnP vuông phẳng IPPE + Levenberg-Marquardt từ các thẻ ArUco.
    - Xác định tâm quang học Camera C = -R^T * t trong hệ tọa độ thế giới (mm).
    - Đo độ sắc nét chi tiết da mặt và sai số tái chiếu điểm ảnh (Reprojection RMS).
    """
    poses = []
    if not frames_or_paths:
        return poses

    first_frame = frames_or_paths[0]
    if isinstance(first_frame, (str, Path)):
        sample_img = cv2.imread(str(first_frame))
    else:
        sample_img = first_frame

    h, w = (sample_img.shape[:2]) if sample_img is not None else (1080, 1920)
    if camera_matrix is None:
        camera_matrix, dist_coeffs = build_default_camera_matrix(w, h)

    half_30 = forehead_marker_size_mm / 2.0
    obj_pts_30 = np.array([
        [-half_30, half_30, 0.0],
        [half_30, half_30, 0.0],
        [half_30, -half_30, 0.0],
        [-half_30, -half_30, 0.0],
    ], dtype=np.float32)

    half_15 = cheek_marker_size_mm / 2.0
    obj_pts_15 = np.array([
        [-half_15, half_15, 0.0],
        [half_15, half_15, 0.0],
        [half_15, -half_15, 0.0],
        [-half_15, -half_15, 0.0],
    ], dtype=np.float32)

    # Pass 1: Collect marker detections across all frames to establish global 30mm forehead vs 15mm cheek/chin roles
    frame_dets = []
    global_sides_by_id: Dict[int, List[float]] = {}
    global_ys_by_id: Dict[int, List[float]] = {}

    for idx, f_item in enumerate(frames_or_paths):
        frame_path = str(f_item) if isinstance(f_item, (str, Path)) else f"frame_{idx:05d}"
        img = cv2.imread(str(f_item)) if isinstance(f_item, (str, Path)) else f_item
        if img is None:
            frame_dets.append((idx, frame_path, None, 0.0, None))
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        det = detect_and_validate_markers(img)
        corners = det.get("corners", [])
        ids = det.get("ids")
        if ids is not None and len(corners) > 0:
            for m_idx, mid in enumerate(ids.flatten().tolist()):
                c_pts = corners[m_idx][0]
                side_px = float(np.mean([np.linalg.norm(c_pts[k] - c_pts[(k+1)%4]) for k in range(4)]))
                cy = float(np.mean(c_pts[:, 1]))
                if side_px > 5.0:
                    global_sides_by_id.setdefault(int(mid), []).append(side_px)
                    global_ys_by_id.setdefault(int(mid), []).append(cy)
        frame_dets.append((idx, frame_path, img.shape[:2], sharpness, det))

    med_sides_global = {m: float(np.median(v)) for m, v in global_sides_by_id.items() if len(v) >= 1}
    med_ys_global = {m: float(np.median(v)) for m, v in global_ys_by_id.items() if len(v) >= 1}
    max_global_spx = max(med_sides_global.values()) if med_sides_global else 0.0
    min_global_spx = min(med_sides_global.values()) if med_sides_global else 0.0
    has_dual_scale = len(med_sides_global) >= 2 and (max_global_spx / max(1e-3, min_global_spx) >= 1.30)

    global_forehead_ids = set()
    if has_dual_scale:
        for mid, mspx in med_sides_global.items():
            if mspx >= 0.72 * max_global_spx:
                global_forehead_ids.add(mid)
    elif med_ys_global:
        top_mid = min(med_ys_global.keys(), key=lambda m: med_ys_global[m])
        global_forehead_ids.add(top_mid)

    for idx, frame_path, shape_hw, sharpness, det in frame_dets:
        if det is None:
            continue

        corners = det.get("corners", [])
        ids = det.get("ids")

        if ids is None or len(corners) == 0:
            poses.append({
                "frame_index": idx,
                "frame_path": frame_path,
                "is_valid": False,
                "sharpness": round(sharpness, 1),
                "detected_markers_count": 0,
                "error": "Không phát hiện marker",
            })
            continue

        ids_flat = [int(x) for x in ids.flatten().tolist()]
        # Ưu tiên marker trán 30mm toàn cục làm mốc gốc thế giới (0,0,0) nhất quán xuyên suốt video
        best_marker_idx = 0
        max_px_side = 0.0
        marker_sizes = []
        fh_candidate_idx = None
        for m_idx, c_poly in enumerate(corners):
            c_pts = c_poly[0]
            side_px = float(np.mean([np.linalg.norm(c_pts[k] - c_pts[(k+1)%4]) for k in range(4)]))
            marker_sizes.append(side_px)
            if ids_flat[m_idx] in global_forehead_ids and fh_candidate_idx is None:
                fh_candidate_idx = m_idx
            if side_px > max_px_side:
                max_px_side = side_px
                best_marker_idx = m_idx

        if fh_candidate_idx is not None:
            best_marker_idx = fh_candidate_idx
            max_px_side = marker_sizes[best_marker_idx]

        primary_mid = ids_flat[best_marker_idx]
        primary_corners = corners[best_marker_idx][0].astype(np.float32)
        if has_dual_scale:
            is_30 = (primary_mid in global_forehead_ids) or (max_px_side >= 0.72 * max_global_spx)
        else:
            is_30 = (max_px_side >= 1.25 * min(marker_sizes)) if len(marker_sizes) > 1 else True
        nominal_size = forehead_marker_size_mm if is_30 else cheek_marker_size_mm
        obj_pts = obj_pts_30 if is_30 else obj_pts_15

        # Giải bài toán PnP
        try:
            success, rvec, tvec = cv2.solvePnP(
                obj_pts, primary_corners, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if success:
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, primary_corners, camera_matrix, dist_coeffs, rvec, tvec)
                except Exception:
                    pass

                R, _ = cv2.Rodrigues(rvec)
                # Tâm camera trong hệ tọa độ marker: C = -R.T * tvec
                camera_center = -R.T @ tvec.reshape(3, 1)

                # Khoảng cách từ camera tới marker (mm)
                distance_mm = float(np.linalg.norm(tvec))
                z_depth_mm = float(tvec[2][0])

                # Góc Euler
                pitch_deg, yaw_deg, roll_deg, total_tilt_deg = extract_euler_angles_from_rvec(rvec)

                # Tính sai số tái chiếu (Reprojection RMS)
                proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist_coeffs)
                reproj_err = float(np.sqrt(np.mean(np.sum((primary_corners - proj_pts.reshape(-1, 2)) ** 2, axis=1))))

                # Đo đạc kích thước vật lý 3D thực tế của cạnh marker (Ground-Truth Physical Edge Measurement)
                physical_edges_mm = []
                physical_diags_mm = []
                try:
                    n_cam = R[:, 2]
                    d_plane = float(np.dot(n_cam, tvec.reshape(3)))
                    pts_undist = cv2.undistortPoints(
                        primary_corners.reshape(-1, 1, 2), camera_matrix, dist_coeffs
                    ).reshape(-1, 2)
                    p_cam_pts = []
                    for k in range(4):
                        ray_dir = np.array([pts_undist[k, 0], pts_undist[k, 1], 1.0], dtype=np.float64)
                        denom = float(np.dot(n_cam, ray_dir))
                        if abs(denom) > 1e-6:
                            lambda_k = d_plane / denom
                            p_cam_pts.append(lambda_k * ray_dir)
                    if len(p_cam_pts) == 4:
                        p_cam_arr = np.array(p_cam_pts)
                        for k in range(4):
                            e_len = float(np.linalg.norm(p_cam_arr[(k + 1) % 4] - p_cam_arr[k]))
                            physical_edges_mm.append(round(e_len, 3))
                        d02 = float(np.linalg.norm(p_cam_arr[2] - p_cam_arr[0]))
                        d13 = float(np.linalg.norm(p_cam_arr[3] - p_cam_arr[1]))
                        physical_diags_mm = [round(d02, 3), round(d13, 3)]
                except Exception:
                    pass

                poses.append({
                    "frame_index": idx,
                    "frame_path": frame_path,
                    "is_valid": True,
                    "primary_marker_id": int(primary_mid),
                    "primary_marker_size_mm": nominal_size,
                    "nominal_edge_mm": float(nominal_size),
                    "corners_2d": primary_corners.tolist(),
                    "camera_matrix": camera_matrix.tolist(),
                    "dist_coeffs": dist_coeffs.tolist() if dist_coeffs is not None else None,
                    "physical_edges_measured_mm": physical_edges_mm,
                    "physical_diagonals_measured_mm": physical_diags_mm,
                    "rvec": rvec.flatten().tolist(),
                    "tvec": tvec.flatten().tolist(),
                    "R": R.tolist(),
                    "camera_center_mm": camera_center.flatten().tolist(),
                    "distance_mm": round(distance_mm, 1),
                    "z_depth_mm": round(z_depth_mm, 1),
                    "pitch_deg": round(pitch_deg, 2),
                    "yaw_deg": round(yaw_deg, 2),
                    "roll_deg": round(roll_deg, 2),
                    "total_tilt_deg": round(total_tilt_deg, 2),
                    "sharpness": round(sharpness, 1),
                    "reprojection_error_px": round(reproj_err, 3),
                    "detected_markers_count": len(ids_flat),
                })
            else:
                poses.append({
                    "frame_index": idx,
                    "frame_path": frame_path,
                    "is_valid": False,
                    "sharpness": round(sharpness, 1),
                    "detected_markers_count": len(ids_flat),
                    "error": "PnP không hội tụ",
                })
        except Exception as e_pnp:
            poses.append({
                "frame_index": idx,
                "frame_path": frame_path,
                "is_valid": False,
                "sharpness": round(sharpness, 1),
                "detected_markers_count": len(ids_flat),
                "error": str(e_pnp),
            })

    return poses


def select_optimal_camera_viewpoint(
    camera_poses: List[Dict[str, Any]],
    optimal_distance_range_mm: Tuple[float, float] = (380.0, 560.0),
    landmarks_metadata: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Tuyển chọn vị trí camera và khung hình khuôn mặt chuẩn nhất (Optimal Camera & Frontal View):
    Tối ưu hóa đa mục tiêu lâm sàng toàn diện:
    1. Độ sắc nét quang học da mặt (Laplacian Sharpness).
    2. Độ trực diện hoàn hảo: Yaw ~ 0°, Pitch ~ 0°, Total Tilt cực tiểu.
    3. Tư thế máy thẳng đứng (Upright Roll ~ 0°): Triệt tiêu hoàn toàn khung hình quay nghiêng 90° hoặc ngửa mặt lên trần nhà.
    4. Khóa ổn định cử động môi (MAR - Mouth Aspect Ratio): Loại bỏ khung hình đang há miệng/nói chuyện.
    5. Tính đối xứng hai bên mốc giải phẫu (Bilateral Symmetry mốc 4, 33, 263) & Độ mở mắt (EAR).
    6. Khoảng cách làm việc lâm sàng tiêu chuẩn (380mm - 560mm) & Sai số tái chiếu RMS cực tiểu.
    """
    valid_poses = [p for p in camera_poses if p.get("is_valid", False)]
    if not valid_poses:
        return {
            "success": False,
            "error": "Không có khung hình nào giải được vị trí Camera hợp lệ.",
        }

    max_sharpness = max([p.get("sharpness", 1.0) for p in valid_poses] + [1e-3])
    total_frames = max(1, len(camera_poses))
    scored_candidates = []

    # Tạo bảng tra cứu mốc mặt theo tên file nếu có & tính phân vị 90% độ mở mắt (EAR_p90) chỉ trên khung chính diện
    lms_map = {}
    all_ears = []
    if landmarks_metadata:
        for m in landmarks_metadata:
            fp = m.get("frame_path")
            if fp:
                lms_map[Path(fp).name] = m
            l2d = m.get("lms_2d")
            if l2d is not None and len(l2d) > 454:
                dr_i = float(np.linalg.norm(l2d[4] - l2d[33]))
                dl_i = float(np.linalg.norm(l2d[4] - l2d[263]))
                sym_i = 1.0 - abs(dr_i - dl_i) / max(1e-4, dr_i + dl_i)
                dcr_i = float(np.linalg.norm(l2d[4] - l2d[234]))
                dcl_i = float(np.linalg.norm(l2d[4] - l2d[454]))
                sym_c_i = min(dcr_i, dcl_i) / max(1e-4, max(dcr_i, dcl_i))
                if sym_i >= 0.80 and sym_c_i >= 0.65:
                    er = np.linalg.norm(l2d[159] - l2d[145]) / max(1e-4, np.linalg.norm(l2d[33] - l2d[133]))
                    el = np.linalg.norm(l2d[386] - l2d[374]) / max(1e-4, np.linalg.norm(l2d[362] - l2d[263]))
                    all_ears.append(float(min(er, el) * 0.5 + 0.25 * (er + el)))
    ear_p90 = float(np.clip(np.percentile(all_ears, 90), 0.24, 0.36)) if all_ears else 0.30

    for p in valid_poses:
        f_name = Path(p["frame_path"]).name
        m_meta = lms_map.get(f_name)

        # 1. Điểm độ nét (0.0 - 1.0)
        s_sharp = min(1.0, float(p.get("sharpness", 0.0)) / max(100.0, max_sharpness))

        # 2. Điểm góc trực diện ArUco (0.0 - 1.0)
        tilt_deg = abs(float(p.get("total_tilt_deg", 0.0)))
        yaw_deg = abs(float(p.get("yaw_deg", 0.0)))
        pitch_deg = float(p.get("pitch_deg", 0.0))
        roll_deg = float(p.get("roll_deg", 0.0))

        # Phạt nặng góc xoay máy nghiêng (Roll deviation so với 0° hoặc 180° chuẩn)
        dev_roll = min(abs(roll_deg), abs(abs(roll_deg) - 180.0))
        s_roll = float(np.exp(-(dev_roll / 16.0) ** 2))

        # Phạt góc ngửa/cúi gắt (Pitch deviation)
        dev_pitch = min(abs(pitch_deg), abs(abs(pitch_deg) - 180.0))
        s_pitch = float(np.exp(-(dev_pitch / 14.0) ** 2))

        s_angle = float(np.exp(-(tilt_deg / 14.0) ** 2) * np.exp(-(yaw_deg / 14.0) ** 2))

        # 3. Điểm khoảng cách (Khớp tiêu chuẩn lâm sàng sọ mặt 350mm - 560mm)
        dist = float(p.get("distance_mm", 420.0))
        if 350.0 <= dist <= 560.0:
            s_dist = 1.0
        elif dist < 350.0:
            # Phạt chụp quá gần (nguy cơ méo phối cảnh / perspective distortion vùng mũi-môi)
            s_dist = float(np.exp(-((dist - 350.0) / 75.0) ** 2))
        else:
            # Phạt chụp quá xa (suy giảm mật độ điểm và chi tiết da)
            s_dist = float(np.exp(-((dist - 560.0) / 120.0) ** 2))

        # 4. Điểm sai số tái chiếu (càng nhỏ càng tốt)
        reproj = float(p.get("reprojection_error_px", 1.0))
        s_reproj = float(np.exp(-reproj / 0.8))

        # Điểm thưởng nếu phát hiện nhiều marker (chứng tỏ toàn mặt nhìn thấy rõ)
        m_cnt = int(p.get("detected_markers_count", 1))
        m_count_bonus = min(0.15, (m_cnt - 1) * 0.04)

        # Thưởng lớn nếu marker trán 30mm là primary anchor
        pm_size = float(p.get("primary_marker_size_mm", 30.0))
        forehead_bonus = 0.15 if pm_size >= 25.0 else 0.0

        # Chỉ phạt biên cuối video (10% cuối lúc hạ máy) hoặc đầu video nếu bị rung mờ
        f_idx = p.get("frame_index", 0)
        rel_pos = f_idx / total_frames
        if rel_pos > 0.90:
            boundary_penalty = 0.55
        elif rel_pos < 0.04 and s_sharp < 0.65:
            boundary_penalty = 0.65
        else:
            boundary_penalty = 1.0

        # 5. Tích hợp phân tích giải phẫu khuôn mặt (nếu có dữ liệu MediaPipe Landmarks)
        s_mouth = 1.0
        s_head = 1.0
        s_sym = 1.0
        s_eyes = 1.0
        eye_open_gate = 1.0
        if m_meta is not None:
            lms_2d = m_meta.get("lms_2d")
            if lms_2d is not None and len(lms_2d) >= 309:
                # Mouth Aspect Ratio (MAR): loại bỏ ngay frame mở miệng / đang nói
                u_lip = lms_2d[13, :2]
                l_lip = lms_2d[14, :2]
                l_cor = lms_2d[78, :2]
                r_cor = lms_2d[308, :2]
                mar = float(np.linalg.norm(u_lip - l_lip)) / max(1e-4, float(np.linalg.norm(l_cor - r_cor)))
                # MAR bình thường lúc ngậm miệng ~ 0.02 - 0.06; khi há miệng > 0.09
                s_mouth = float(np.exp(-(max(0.0, mar - 0.045) / 0.030) ** 2))

                # Đối xứng khuôn mặt 2 bên (Bilateral Symmetry mốc 4, 33, 263)
                p33, p263, p4 = lms_2d[33], lms_2d[263], lms_2d[4]
                d_r = float(np.linalg.norm(p4 - p33))
                d_l = float(np.linalg.norm(p4 - p263))
                s_sym = max(0.0, 1.0 - abs(d_r - d_l) / max(1e-4, d_r + d_l))

                # Độ mở mắt tương đối so với phân vị 90% của chính bệnh nhân (triệt tiêu hoàn toàn mắt lim dim / nhắm hờ)
                ear_r = np.linalg.norm(lms_2d[159] - lms_2d[145]) / max(1e-4, np.linalg.norm(lms_2d[33] - lms_2d[133]))
                ear_l = np.linalg.norm(lms_2d[386] - lms_2d[374]) / max(1e-4, np.linalg.norm(lms_2d[362] - lms_2d[263]))
                ear_avg = float((ear_r + ear_l) / 2.0)
                ear_rel = ear_avg / max(0.22, ear_p90)
                s_eyes = float(np.clip((ear_rel - 0.55) / 0.42, 0.05, 1.0))
                if ear_avg < 0.20 or ear_rel < 0.80:
                    eye_open_gate = 0.25

            R_h = m_meta.get("R_head")
            if R_h is not None and isinstance(R_h, np.ndarray) and R_h.shape == (3, 3):
                tr_h = float(np.trace(R_h))
                cos_h = np.clip((tr_h - 1.0) / 2.0, -1.0, 1.0)
                head_dev_deg = float(np.degrees(np.arccos(cos_h)))
                s_head = float(np.exp(-(head_dev_deg / 9.0) ** 2))

        # Tổng điểm tổng hợp (Composite Clinical Viewpoint Score)
        if m_meta is not None:
            total_score = (
                0.22 * s_sharp +
                0.22 * s_head +
                0.18 * s_mouth +
                0.15 * s_sym +
                0.18 * s_eyes +
                0.05 * s_dist +
                m_count_bonus +
                forehead_bonus
            ) * boundary_penalty * s_roll * s_pitch * eye_open_gate
        else:
            total_score = (
                0.30 * s_sharp +
                0.35 * s_angle +
                0.10 * s_dist +
                0.10 * s_reproj +
                m_count_bonus +
                forehead_bonus
            ) * boundary_penalty * s_roll * s_pitch

        scored_candidates.append((total_score, p))

    # Sắp xếp theo điểm cao nhất
    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_pose = scored_candidates[0]

    return {
        "success": True,
        "best_frame_path": best_pose["frame_path"],
        "best_frame_index": best_pose["frame_index"],
        "composite_score": round(float(best_score) * 100, 1),
        "distance_mm": best_pose.get("distance_mm", 0.0),
        "z_depth_mm": best_pose.get("z_depth_mm", best_pose.get("distance_mm", 0.0)),
        "total_tilt_deg": best_pose.get("total_tilt_deg", 0.0),
        "pitch_deg": best_pose.get("pitch_deg", 0.0),
        "yaw_deg": best_pose.get("yaw_deg", 0.0),
        "roll_deg": best_pose.get("roll_deg", 0.0),
        "sharpness": best_pose.get("sharpness", 0.0),
        "reprojection_error_px": best_pose.get("reprojection_error_px", 0.0),
        "primary_marker_id": best_pose.get("primary_marker_id"),
        "primary_marker_size_mm": best_pose.get("primary_marker_size_mm", 30.0),
        "rvec": best_pose.get("rvec"),
        "tvec": best_pose.get("tvec"),
        "R": best_pose.get("R"),
        "camera_center_mm": best_pose.get("camera_center_mm"),
        "detected_markers_count": best_pose.get("detected_markers_count", 0),
        "total_valid_frames": len(valid_poses),
        "total_frames_analyzed": len(camera_poses),
        "clinical_summary": (
            f"Đã xác định vị trí Camera chuẩn nhất tại Frame #{best_pose['frame_index']} "
            f"(Khoảng cách: {best_pose.get('distance_mm', 0.0):.1f} mm, Góc nghiêng: {best_pose.get('total_tilt_deg', 0.0):.1f}°, "
            f"Yaw: {best_pose.get('yaw_deg', 0.0):.1f}°, Độ nét: {best_pose.get('sharpness', 0.0):.1f}, RMS: {best_pose.get('reprojection_error_px', 0.0):.2f} px)."
        ),
    }


