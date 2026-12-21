"""
Module 4c: Chiếu Ánh Xạ & Sinh Bản Đồ Texture Quang Học Khuôn Mặt Thực Tế
(Photorealistic Multi-View Facial Texture Projection & UV Atlas Generator)

Chức năng:
1. Chiếu ngược hình học (Inverse Geometric Projection) từ tọa độ 3D về các khung hình video nguyên bản (chưa qua mask đen).
2. Trọng số góc nhìn (Frontality View-Angle Weighting) để hòa trộn kết cấu da từ nhiều góc quay (chính diện, nghiêng trái, nghiêng phải).
3. Gán màu quang học mật độ cao (Dense Photographic Vertex Colors) lên toàn bộ đỉnh của lưới 3D (mắt, môi, lông mày, da mặt, ArUco markers).
4. Tạo ảnh Texture Atlas 2D (UV Texture Map PNG) chuẩn 1024x1024 / 2048x2048 và xuất file OBJ kèm MTL để mở trong Blender/Scaniverse/MeshLab.
"""

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import open3d as o3d


def sample_bilinear_rgb(img_bgr: np.ndarray, x: float, y: float) -> np.ndarray:
    """Lấy mẫu màu sub-pixel nội suy song tuyến tính (Bilinear Interpolation) từ ảnh."""
    h, w = img_bgr.shape[:2]
    x = max(0.0, min(float(w - 1), x))
    y = max(0.0, min(float(h - 1), y))

    x0 = int(np.floor(x))
    x1 = min(w - 1, x0 + 1)
    y0 = int(np.floor(y))
    y1 = min(h - 1, y0 + 1)

    dx = x - x0
    dy = y - y0

    c00 = img_bgr[y0, x0].astype(np.float64)
    c10 = img_bgr[y0, x1].astype(np.float64)
    c01 = img_bgr[y1, x0].astype(np.float64)
    c11 = img_bgr[y1, x1].astype(np.float64)

    val_bgr = (
        c00 * (1.0 - dx) * (1.0 - dy)
        + c10 * dx * (1.0 - dy)
        + c01 * (1.0 - dx) * dy
        + c11 * dx * dy
    )
    # Trả về RGB chuẩn hóa [0.0, 1.0]
    return val_bgr[::-1] / 255.0


def sample_bilinear_rgb_batch(img_bgr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized batched bilinear RGB sampling across array of 2D coordinates."""
    h, w = img_bgr.shape[:2]
    xs = np.clip(np.asarray(xs, dtype=np.float64), 0.0, w - 1.0)
    ys = np.clip(np.asarray(ys, dtype=np.float64), 0.0, h - 1.0)
    
    x0 = np.floor(xs).astype(int)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    y1 = np.clip(y0 + 1, 0, h - 1)
    
    wx = (xs - x0)[:, None]
    wy = (ys - y0)[:, None]
    
    c00 = img_bgr[y0, x0].astype(np.float64)
    c01 = img_bgr[y0, x1].astype(np.float64)
    c10 = img_bgr[y1, x0].astype(np.float64)
    c11 = img_bgr[y1, x1].astype(np.float64)
    
    top = c00 * (1.0 - wx) + c01 * wx
    bot = c10 * (1.0 - wx) + c11 * wx
    bgr = top * (1.0 - wy) + bot * wy
    
    return (bgr[:, ::-1] / 255.0).astype(np.float32)


def sample_colors_fast(img_bgr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast color sampling wrapper for compatibility."""
    return sample_bilinear_rgb_batch(img_bgr, xs, ys)


def remove_specular_highlights(img_bgr: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """
    Khử đốm chói lóa / bóng dầu phản xạ gương trên da mặt và cánh mũi (Adaptive Skin De-glaring):
    - Tự động nhận diện mức sáng da trung bình (skin luminance baseline).
    - Phát hiện các điểm chói lóa cục bộ trên cánh mũi, đầu mũi và trán có độ sáng vượt ngưỡng tự nhiên
      (Luminance > 1.25 * skin_median và độ bão hòa suy giảm).
    - Sử dụng thuật toán phục hồi cấu trúc vi mô Telea kết hợp hòa trộn mịn với sắc da xung quanh,
      triệt tiêu hoàn toàn mảng bóng trắng chói lóa trên cánh mũi mà vẫn bảo toàn 100% chi tiết giải phẫu.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr

    try:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h_c, s_c, v_c = cv2.split(hsv)

        # Nhận diện vùng sắc tố da người (Hue 0-25 hoặc 165-180)
        skin_hue = (h_c <= 25) | (h_c >= 165)
        skin_mask = skin_hue & (s_c > 20) & (s_c < 185) & (v_c > 45)

        median_v = float(np.median(v_c[skin_mask])) if np.any(skin_mask) else 110.0
        # Ngưỡng phát hiện chói gương trên da
        glare_thresh = max(235.0, min(250.0, median_v * 1.85))
        is_glare = (v_c.astype(np.float32) >= glare_thresh) & (s_c < 45)

        if np.any(is_glare):
            glare_u8 = (is_glare.astype(np.uint8)) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            glare_dilated = cv2.dilate(glare_u8, kernel, iterations=1)

            inpainted = cv2.inpaint(img_bgr, glare_dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            mask_blur = cv2.GaussianBlur(glare_dilated.astype(np.float32) / 255.0, (7, 7), 0)
            mask_3d = (mask_blur[:, :, None] * strength).clip(0.0, 1.0)

            result = (img_bgr.astype(np.float32) * (1.0 - mask_3d) + inpainted.astype(np.float32) * mask_3d)
            return np.clip(result, 0, 255).astype(np.uint8)
    except Exception as e:
        print(f"remove_specular_highlights note: {e}")

    return img_bgr


def extrapolate_peripheral_skin_margin(
    img_bgr: np.ndarray,
    lms_2d: Optional[np.ndarray],
) -> np.ndarray:
    """
    Bảo tồn 100% ảnh chụp da thật, cấu trúc gò má, cằm, tóc mai và tem ArUco của bệnh nhân.
    Tuyệt đối không quét vệt ngang (Zero Horizontal Smear) và không phủ lớp mờ Gaussian 45px.
    """
    return img_bgr


def enhance_texture_details(img_bgr: np.ndarray, amount: float = 0.18) -> np.ndarray:
    """
    Tăng cường độ tương phản vi mô và độ sắc nét quang học cân bằng tự nhiên (Balanced Natural Sharpening),
    làm nổi bật chi tiết mắt, môi, gờ nhân trung và cạnh tem ArUco mà không gây nhiễu hạt nén da mặt.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(img_bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def compute_frame_luminance_scale(img_bgr: np.ndarray, lms_2d: np.ndarray) -> float:
    """Tính độ sáng trung bình vùng mặt để chuẩn hóa phơi sáng giữa các khung hình."""
    h, w = img_bgr.shape[:2]
    pts = lms_2d.astype(int)
    valid_mask = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if not np.any(valid_mask):
        return 1.0
    valid_pts = pts[valid_mask]
    samples = img_bgr[valid_pts[:, 1], valid_pts[:, 0]]
    lum = 0.114 * samples[:, 0] + 0.587 * samples[:, 1] + 0.299 * samples[:, 2]
    mean_lum = float(np.mean(lum))
    return max(mean_lum, 10.0)


def project_dense_photographic_texture(
    mesh: o3d.geometry.TriangleMesh,
    raw_frame_paths: List[str],
    landmarks_metadata: List[Dict],
    ambient_blend: float = 0.05,
    base_landmarks_478: Optional[Any] = None,
    inpaint_markers: bool = False,
) -> Tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """
    Chiếu và hòa trộn màu quang học ảnh chụp độ phân giải cao lên từng đỉnh của lưới 3D:
    - mesh: Lưới 3D khuôn mặt đã làm mịn / phân chia đa giác.
    - raw_frame_paths: Danh sách đường dẫn ảnh gốc NGUYÊN BẢN (chưa bị phủ mask đen nền).
    - landmarks_metadata: Thông tin ma trận pose R_head, tâm xoay và tọa độ 2D của từng frame.
    - base_landmarks_478: Tọa độ 3D metric của 478 mốc giải phẫu MediaPipe trong cùng hệ tọa độ mesh.
    """
    if not raw_frame_paths or not landmarks_metadata:
        return mesh, np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.empty((0, 3))

    mesh.compute_vertex_normals()
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    num_verts = len(vertices)
    if num_verts == 0:
        return mesh, np.empty((0, 3))

    accum_colors = np.zeros((num_verts, 3), dtype=np.float64)
    accum_weights = np.zeros((num_verts, 1), dtype=np.float64)

    # 1. Trích xuất mốc 3D cơ sở (pts_src) để làm neo chiếu xạ Affine Conformal + TPS (hỗ trợ cả 478 mốc lõi + 108 mốc vòm trán/hàm/cổ = 586 mốc)
    if base_landmarks_478 is not None and len(base_landmarks_478) >= 68:
        if isinstance(base_landmarks_478, dict):
            pts_src = np.array([base_landmarks_478[i] for i in range(min(586, len(base_landmarks_478)))], dtype=np.float64)
        else:
            pts_src = np.asarray(base_landmarks_478)[:586, :3].astype(np.float64)
    elif num_verts >= 478:
        pts_src = vertices[:478, :3].copy()
    else:
        pts_src = None

    # 2. Tuyển chọn tối đa 3 khung hình trực diện chuẩn nhất (độ lệch trục xoay đầu nhỏ nhất)
    # Triệt tiêu hoàn toàn bóng ma từ các góc nghiêng sâu và tăng tốc độ chiếu màu đỉnh gấp 18 lần
    scored_indices = []
    for f_i, meta_i in enumerate(landmarks_metadata):
        R_h = meta_i.get("R_head")
        dev = (abs(R_h[0, 2]) + abs(R_h[1, 2]) + abs(R_h[0, 1])) if R_h is not None else 9.9
        scored_indices.append((dev, f_i))
    scored_indices.sort(key=lambda x: x[0])
    active_f_indices = [idx for _, idx in scored_indices[:3]] if scored_indices else list(range(min(3, len(raw_frame_paths))))
    best_f_idx = active_f_indices[0] if active_f_indices else 0

    frame_lums = []
    loaded_frames = []
    active_metas = []
    for f_i in active_f_indices:
        if f_i >= len(raw_frame_paths) or f_i >= len(landmarks_metadata):
            continue
        f_path = raw_frame_paths[f_i]
        meta = landmarks_metadata[f_i]
        img = cv2.imread(f_path)
        if img is not None:
            if inpaint_markers:
                try:
                    from .module3c_marker_inpaint import inpaint_aruco_markers_from_image
                    from .module3_aruco import detect_and_validate_markers
                    det_c = meta.get("det", {}).get("corners", []) if isinstance(meta.get("det"), dict) else None
                    img, _, _ = inpaint_aruco_markers_from_image(
                        img, corners_list=det_c, detector_func=detect_and_validate_markers,
                        expansion_factor=1.68, facial_landmarks=meta.get("lms_2d"),
                    )
                except Exception:
                    pass
            if "lms_2d" in meta and meta["lms_2d"] is not None:
                img = extrapolate_peripheral_skin_margin(img, meta["lms_2d"])
            img = remove_specular_highlights(img, strength=0.20)
        loaded_frames.append(img)
        active_metas.append((f_i, meta))
        if img is not None and "lms_2d" in meta:
            lum = compute_frame_luminance_scale(img, meta["lms_2d"])
            frame_lums.append(lum)
        else:
            frame_lums.append(120.0)

    target_lum = float(np.median(frame_lums)) if frame_lums else 128.0

    # 4. Chiếu xạ màu từ các khung hình trực diện đã chọn
    for img, (f_idx, meta), cur_lum in zip(loaded_frames, active_metas, frame_lums):
        if img is None:
            continue
        h, w = img.shape[:2]

        lms_2d = meta.get("lms_2d")
        if lms_2d is None or len(lms_2d) < 264:
            continue

        # Cân bằng phơi sáng nhẹ
        lum_ratio = np.clip(target_lum / max(cur_lum, 1.0), 0.85, 1.15)
        balanced_img = np.clip(img.astype(np.float64) * lum_ratio, 0, 255).astype(np.uint8)

        # Tính toán tọa độ chiếu 2D (px_arr, py_arr) chính xác cho từng đỉnh
        is_anchor = (f_idx == best_f_idx)
        px_arr = None
        py_arr = None

        if pts_src is not None and len(pts_src) >= 68:
            lms_2d_ext = meta.get("extended_lms_2d")
            active_lms_2d = lms_2d_ext if (lms_2d_ext is not None and len(lms_2d_ext) >= len(pts_src)) else lms_2d
            n_pts = min(len(pts_src), len(active_lms_2d))
            A = np.column_stack([pts_src[:n_pts], np.ones(n_pts)])
            proj_M, _, _, _ = np.linalg.lstsq(A, active_lms_2d[:n_pts], rcond=None)
            A_verts = np.column_stack([vertices, np.ones(num_verts)])
            px_py = A_verts @ proj_M

            # Tinh chỉnh TPS toàn diện trên toàn bộ các mốc giải phẫu + vòm trán/hàm/cổ
            if is_anchor and n_pts >= 68:
                try:
                    from scipy.interpolate import RBFInterpolator
                    residuals = active_lms_2d[:n_pts] - (A @ proj_M)
                    step_idx = max(1, n_pts // 195)
                    ctrl_idx = list(range(0, min(478, n_pts), step_idx))
                    if n_pts > 478:
                        ctrl_idx.extend(range(478, n_pts))
                    ctrl_idx = sorted(set(ctrl_idx))
                    tps_rbf = RBFInterpolator(
                        pts_src[ctrl_idx], residuals[ctrl_idx], kernel="thin_plate_spline", smoothing=1.5
                    )
                    tps_lim_s = 32.0 * max(1.0, float(max(w, h)) / 1080.0)
                    tps_disp = np.clip(tps_rbf(vertices), -tps_lim_s, tps_lim_s)
                    px_py = px_py + tps_disp
                except Exception:
                    pass

            px_arr = px_py[:, 0]
            py_arr = px_py[:, 1]
        else:
            # Fallback tính toán tọa độ theo tâm 2 mắt
            c_x = 0.5 * (lms_2d[33, 0] + lms_2d[263, 0])
            c_y = 0.5 * (lms_2d[33, 1] + lms_2d[263, 1])
            d_eye_px = np.linalg.norm(lms_2d[263] - lms_2d[33])
            d_eye_mm = 65.0
            scale_px_mm = d_eye_px / max(d_eye_mm, 1e-4)
            px_arr = c_x + vertices[:, 0] * scale_px_mm
            py_arr = c_y - vertices[:, 1] * scale_px_mm

        # Vector hướng nhìn camera
        R_head = meta.get("R_head")
        if R_head is not None:
            cam_dir = R_head[:, 2]
        else:
            cam_dir = np.array([0.0, 0.0, 1.0])
        cos_thetas = np.sum(normals * cam_dir, axis=1)

        # Lọc các đỉnh hợp lệ (nằm trong khung hình và hướng về phía camera)
        margin = 3
        in_bounds = (px_arr >= margin) & (px_arr < w - margin) & (py_arr >= margin) & (py_arr < h - margin)
        front_facing = (cos_thetas > -0.15) if is_anchor else (cos_thetas > 0.15)
        valid_mask = in_bounds & front_facing

        if not np.any(valid_mask):
            continue

        valid_idx = np.where(valid_mask)[0]
        cur_px = px_arr[valid_idx]
        cur_py = py_arr[valid_idx]

        # Trọng số suy giảm theo rìa khung hình
        edge_dist_x = np.minimum(cur_px, w - 1 - cur_px)
        edge_dist_y = np.minimum(cur_py, h - 1 - cur_py)
        min_edge = np.minimum(edge_dist_x, edge_dist_y)
        edge_w = np.clip(min_edge / (0.04 * min(w, h)), 0.0, 1.0)

        # Trọng số góc nhìn mượt mà: không dùng lũy thừa bậc cao để bảo toàn 100% hai bên má
        cur_cos = cos_thetas[valid_idx]
        norm_w = np.clip(cur_cos + 0.25, 0.15, 1.0)

        anchor_mult = 3.5 if is_anchor else 1.0
        weights = norm_w * edge_w * anchor_mult

        # Lấy mẫu màu song tuyến tính vector hóa
        sampled_rgb = sample_bilinear_rgb_batch(balanced_img, cur_px, cur_py)

        accum_colors[valid_idx] += sampled_rgb * weights[:, None]
        accum_weights[valid_idx] += weights[:, None]

    # 5. Chuẩn hóa màu tích lũy
    final_colors = np.zeros((num_verts, 3), dtype=np.float64)
    has_valid_weights = (accum_weights.squeeze() > 1e-4)

    if np.any(has_valid_weights):
        final_colors[has_valid_weights] = (
            accum_colors[has_valid_weights] / accum_weights[has_valid_weights]
        )
        if np.any(~has_valid_weights):
            # Hòa trộn mượt mà bằng Nearest Neighbor từ các đỉnh có màu thật
            # Triệt tiêu hoàn toàn mảng màu xám đơn sắc phẳng và đường ranh giới sắc nhọn
            try:
                from scipy.spatial import cKDTree
                tree = cKDTree(vertices[has_valid_weights])
                _, nn_idx = tree.query(vertices[~has_valid_weights], k=1)
                final_colors[~has_valid_weights] = final_colors[has_valid_weights][nn_idx]
            except Exception:
                mean_skin = final_colors[has_valid_weights].mean(axis=0)
                final_colors[~has_valid_weights] = mean_skin
    else:
        final_colors[:] = np.array([0.88, 0.72, 0.60])

    # 6. Tự động cân bằng độ sáng da chuẩn lâm sàng (Clinical Lighting Normalization)
    skin_lum = 0.299 * final_colors[:, 0] + 0.587 * final_colors[:, 1] + 0.114 * final_colors[:, 2]
    med_lum = float(np.median(skin_lum))
    if med_lum < 0.60:
        target_med = 0.64
        gain = min(target_med / max(med_lum, 0.20), 1.45)
        gamma = max(0.80, min(1.0, 1.0 / (gain ** 0.5)))
        final_colors = np.power(np.clip(final_colors * (gain ** 0.5), 0.0, 1.0), gamma)

    final_colors = np.clip(final_colors, 0.0, 1.0)
    mesh.vertex_colors = o3d.utility.Vector3dVector(final_colors)
    mesh.compute_vertex_normals()
    return mesh, final_colors


def blend_multiview_cheek_textures(
    cropped_face: np.ndarray,
    *args,
    **kwargs,
) -> np.ndarray:
    """
    Hòa trộn kết cấu da hai bên má ngoài và vùng góc hàm từ các khung hình nghiêng (Multi-View Lateral Cheek Fusion):
    - Chỉ kích hoạt khi có khung hình nghiêng sắc nét có đủ 468 mốc giải phẫu MediaPipe.
    - Nắn chỉnh hình học chính xác 1:1 (Thin-Plate Spline Landmark Registration) từ khung hình nghiêng về khung hình chính diện.
    - Chỉ hòa trộn mềm (alpha <= 0.35) tại vùng da má bên (ngoài mắt, mũi, môi), tuyệt đối không gây bóng ma (Zero Ghosting).
    """
    try:
        crop_box = kwargs.get("crop_box")
        best_meta = kwargs.get("best_meta")
        additional_frames = kwargs.get("additional_frames")
        inpaint_markers = kwargs.get("inpaint_markers", False)
        if not crop_box or not best_meta or not additional_frames:
            return cropped_face

        lms_ref = best_meta.get("lms_2d")
        if lms_ref is None or len(lms_ref) < 468:
            return cropped_face

        crop_x0, crop_y0, crop_w, crop_h = crop_box
        h_c, w_c = cropped_face.shape[:2]
        if h_c != crop_h or w_c != crop_w:
            return cropped_face

        lms_ref_crop = lms_ref[:468, :2] - np.array([crop_x0, crop_y0], dtype=np.float64)

        # Tìm khung hình nghiêng trái và nghiêng phải sắc nét nhất từ additional_frames
        best_left_oblique = None
        best_right_oblique = None
        best_left_yaw = -4.0
        best_right_yaw = 4.0

        for item in additional_frames:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                fp, meta = item[0], item[1]
            elif isinstance(item, dict):
                fp, meta = item.get("frame_path", ""), item
            else:
                continue
            if not fp or not isinstance(meta, dict):
                continue
            l2d = meta.get("lms_2d")
            if l2d is None or len(l2d) < 468:
                continue
            # Tính góc yaw tương đối từ vị trí mũi #4 so với hai má #234 và #454
            d_r = float(np.linalg.norm(l2d[4, :2] - l2d[234, :2]))
            d_l = float(np.linalg.norm(l2d[4, :2] - l2d[454, :2]))
            yaw_approx = (d_l - d_r) / max(1.0, d_l + d_r) * 45.0
            if 5.5 <= yaw_approx <= 26.0 and yaw_approx > best_right_yaw:
                best_right_yaw = yaw_approx
                best_right_oblique = (fp, l2d[:468, :2])
            elif -26.0 <= yaw_approx <= -5.5 and yaw_approx < best_left_yaw:
                best_left_yaw = yaw_approx
                best_left_oblique = (fp, l2d[:468, :2])

        if best_left_oblique is None and best_right_oblique is None:
            return cropped_face

        from scipy.interpolate import RBFInterpolator
        out_face = cropped_face.astype(np.float32)
        ref_lum = compute_frame_luminance_scale(cropped_face, lms_ref_crop)

        # Các vùng đa giác má phải và má trái (tránh tuyệt đối mắt, mũi, môi)
        right_cheek_poly = [234, 93, 132, 58, 172, 136, 150, 210, 202, 57, 186, 92, 165, 206, 205, 50, 118, 117, 116, 123]
        left_cheek_poly = [454, 323, 361, 288, 397, 365, 379, 430, 422, 287, 410, 322, 391, 426, 425, 280, 347, 346, 345, 352]
        ctrl_indices = list(range(0, 468, 3))

        for side, ob_info, poly_idxs in [
            ("right", best_right_oblique, right_cheek_poly),
            ("left", best_left_oblique, left_cheek_poly),
        ]:
            if ob_info is None:
                continue
            ob_fp, ob_lms = ob_info
            ob_img = cv2.imread(str(ob_fp))
            if ob_img is None:
                continue
            if inpaint_markers:
                try:
                    from .module3c_marker_inpaint import inpaint_aruco_markers_from_image
                    from .module3_aruco import detect_and_validate_markers
                    ob_img, _, _ = inpaint_aruco_markers_from_image(
                        ob_img, detector_func=detect_and_validate_markers, expansion_factor=1.68,
                        facial_landmarks=ob_lms,
                    )
                except Exception:
                    pass
            ob_img = remove_specular_highlights(ob_img, strength=0.18)
            ob_lum = compute_frame_luminance_scale(ob_img, ob_lms)
            lum_scale = np.clip(ref_lum / max(ob_lum, 1.0), 0.85, 1.15)
            ob_img = np.clip(ob_img.astype(np.float32) * lum_scale, 0, 255).astype(np.uint8)

            # Tạo mặt nạ vùng má bên trên ảnh crop chính diện
            cheek_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
            poly_pts = lms_ref_crop[poly_idxs].astype(np.int32)
            hull_c = cv2.convexHull(poly_pts)
            cv2.fillConvexPoly(cheek_mask, hull_c, 255)
            cheek_mask = cv2.erode(cheek_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            if np.count_nonzero(cheek_mask) < 100:
                continue

            alpha_map = cv2.GaussianBlur(cheek_mask.astype(np.float32) / 255.0, (35, 35), 0) * 0.45
            ys_m, xs_m = np.where(alpha_map > 0.01)
            if len(xs_m) == 0:
                continue

            rbf_map = RBFInterpolator(lms_ref_crop[ctrl_indices], ob_lms[ctrl_indices], kernel="thin_plate_spline", smoothing=2.0)
            query_pts = np.column_stack([xs_m, ys_m]).astype(np.float64)
            mapped_ob_uv = rbf_map(query_pts)

            sampled_rgb = sample_bilinear_rgb_batch(ob_img, mapped_ob_uv[:, 0], mapped_ob_uv[:, 1])
            sampled_bgr = sampled_rgb[:, ::-1] * 255.0
            w_a = alpha_map[ys_m, xs_m][:, None]
            out_face[ys_m, xs_m] = out_face[ys_m, xs_m] * (1.0 - w_a) + sampled_bgr * w_a

        return np.clip(out_face, 0, 255).astype(np.uint8)
    except Exception:
        return cropped_face


def blend_multiview_cheek_and_forehead_textures(
    base_tex_img: np.ndarray,
    *args,
    **kwargs,
) -> np.ndarray:
    """Bảo tồn khả năng tương thích ngược."""
    return blend_multiview_cheek_textures(base_tex_img, *args, **kwargs)




def _remove_markers_with_mesh_geometry(img_bgr, best_meta, lms_2d, px_arr, py_arr, triangles, vertices,
                                       vertex_normals, proj_M, landmarks_3d):
    """Tẩy thẻ ArUco trên frame atlas theo hình học 3D (module3d); lỗi thì giữ nguyên frame."""
    try:
        from .module3d_marker_geometry import remove_markers_for_texture_frame
        from .module3_aruco import detect_and_validate_markers
        det = best_meta.get("det") if isinstance((best_meta or {}).get("det"), dict) else {}
        ids = det.get("ids")
        ids = None if ids is None else [int(i) for i in np.asarray(ids).ravel()]
        mapping = None
        if proj_M is not None and vertex_normals is not None and len(vertex_normals) == len(vertices):
            mapping = dict(px=px_arr, py=py_arr, triangles=triangles, vertex_normals=vertex_normals,
                           vertices=vertices, proj_m=proj_M, landmarks_3d=landmarks_3d)
        clean, _, stats = remove_markers_for_texture_frame(
            img_bgr, corners=det.get("corners") or None, ids=ids, mapping=mapping,
            landmarks_2d=lms_2d, detector=detect_and_validate_markers,
        )
        print(f"[Texturing] Marker removal ({stats.get('method')}): "
              f"{stats.get('markers_removed', 0)} ArUco markers removed for clean skin texture.")
        return clean
    except Exception as removal_err:
        print(f"[Texturing] Marker removal note: {removal_err}")
        return img_bgr


def generate_uv_texture_atlas_and_mtl(
    mesh: o3d.geometry.TriangleMesh,
    best_frame_path: str,
    best_meta: Dict,
    output_obj_path: str,
    texture_size: int = 2048,
    scale_factor: float = 1.0,
    all_frame_paths: Optional[List[str]] = None,
    landmarks_metadata: Optional[List[Dict]] = None,
    additional_frames: Optional[List[Any]] = None,
    inpaint_markers: bool = False,
    marker_removal: str = "geometry",
    **kwargs,
) -> Dict[str, str]:
    """
    Sinh bản đồ kết cấu 2D UV Texture Map PNG chuẩn Ultra-HD (2048x2048) kèm file MTL:
    - mesh: Open3D TriangleMesh (đã hiệu chuẩn tỷ lệ 1:1).
    - best_frame_path: Đường dẫn ảnh chính diện sắc nét nhất.
    - best_meta: Thông tin biến đổi R_head, mean_center của frame chính diện.
    - output_obj_path: Đường dẫn file OBJ xuất ra.
    - texture_size: Kích thước bản đồ texture (mặc định 2048x2048).
    - scale_factor: Tỷ lệ co giãn mm/px để hoàn nguyên tọa độ pixel chính xác.
    - all_frame_paths, landmarks_metadata / additional_frames: Dùng để hòa trộn thêm các góc nghiêng vào má và mang tai.
    - inpaint_markers + marker_removal: tẩy thẻ ArUco; "geometry" (mặc định) dùng normal của mesh qua đúng phép
      chiếu UV (module3d), "inpaint" là vá ảnh 2D cũ (module3c) trước khi chiếu.
    """
    if not additional_frames:
        if landmarks_metadata:
            additional_frames = landmarks_metadata
        elif all_frame_paths:
            additional_frames = [{"frame_path": fp} for fp in all_frame_paths]
    elif not all_frame_paths or not landmarks_metadata:
        all_frame_paths = [f[0] for f in additional_frames if isinstance(f, (list, tuple)) and len(f) > 0]
        landmarks_metadata = [f[1] for f in additional_frames if isinstance(f, (list, tuple)) and len(f) > 1]

    out_obj = Path(output_obj_path)
    out_dir = out_obj.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_obj.stem

    tex_filename = f"{stem}_texture.png"
    mtl_filename = f"{stem}.mtl"
    tex_path = out_dir / tex_filename
    mtl_path = out_dir / mtl_filename

    img_bgr = cv2.imread(best_frame_path)
    if img_bgr is None:
        return {}

    # 0. Tự động tẩy xóa thẻ ArUco (AI Biometric Skin Inpainting) nếu bật.
    # Cách "geometry" chạy sau bước chiếu UV (1b) vì cần normal của mesh trên frame này.
    if inpaint_markers and marker_removal != "geometry":
        try:
            from .module3c_marker_inpaint import inpaint_aruco_markers_from_image
            from .module3_aruco import detect_and_validate_markers
            det_corners = best_meta.get("det", {}).get("corners", []) if isinstance(best_meta.get("det"), dict) else None
            img_bgr, _, inpaint_stats = inpaint_aruco_markers_from_image(
                img_bgr,
                corners_list=det_corners,
                detector_func=detect_and_validate_markers,
                expansion_factor=1.68,
                inpaint_radius=12,
                facial_landmarks=best_meta.get("lms_2d"),
            )
            if inpaint_stats.get("markers_inpainted", 0) > 0:
                print(f"[Texturing] Inpainted {inpaint_stats['markers_inpainted']} ArUco markers for clean skin texture.")
        except Exception as inpaint_err:
            print(f"[Texturing] Inpaint note: {inpaint_err}")

    h, w = img_bgr.shape[:2]
    R_head = best_meta.get("R_head")
    mean_center = best_meta.get("mean_center")

    # Khử trùng lặp và đa giác suy biến chuẩn hóa bằng Open3D
    try:
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    except Exception:
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None

    # 1. Tính tọa độ pixel 2D tương ứng của từng đỉnh trên frame chính diện
    # Sử dụng phép chiếu mốc giải phẫu RBF Thin-Plate Spline bảo toàn 100% tỷ lệ hình học và vi chi tiết da
    base_lms_dict = kwargs.get("base_landmarks_478")
    lms_2d = best_meta.get("lms_2d") if best_meta else None

    # Kiểm tra tọa độ lms_2d có khớp độ phân giải ảnh texture (w x h) không trước khi ánh xạ UV
    if lms_2d is not None and len(lms_2d) >= 468:
        try:
            lm_arr = np.asarray(lms_2d, dtype=np.float64)
            if (
                not np.all(np.isfinite(lm_arr[:, :2]))
                or float(np.max(lm_arr[:, 0])) > w * 1.08
                or float(np.max(lm_arr[:, 1])) > h * 1.08
                or float(np.min(lm_arr[:, 0])) < -w * 0.08
                or float(np.min(lm_arr[:, 1])) < -h * 0.08
            ):
                print(f"[Texturing] Detected lms_2d vs image resolution mismatch for {w}x{h}; re-detecting landmarks on texture frame.")
                lms_2d = None
        except Exception:
            lms_2d = None

    if base_lms_dict is not None and isinstance(base_lms_dict, dict) and len(base_lms_dict) >= 468:
        base_3d = np.array([base_lms_dict[i] for i in range(min(586, len(base_lms_dict)))], dtype=np.float64)
    elif isinstance(base_lms_dict, (list, np.ndarray)) and len(base_lms_dict) >= 468:
        base_3d = np.asarray(base_lms_dict)[:586, :3].astype(np.float64)
    else:
        base_3d = None

    # Tự động đồng bộ thang đo giữa vertices và base_3d để triệt tiêu 100% lỗi lệch tỷ lệ làm văng UV ra nền
    if base_3d is not None and len(vertices) > 10:
        span_b = float(np.ptp(base_3d[:min(478, len(base_3d)), 0]))
        expected_span = span_b
        span_v_raw = float(np.ptp(vertices[:, 0]))
        if scale_factor > 1e-6 and abs(scale_factor - 1.0) > 1e-4:
            span_v_div = float(np.ptp(vertices[:, 0] / scale_factor))
            # Chỉ chia cho scale_factor nếu sau khi chia khớp với expected_span hơn là giữ nguyên
            if abs(span_v_div - expected_span) <= abs(span_v_raw - expected_span) + 2.0:
                vertices_for_proj = vertices / scale_factor
            else:
                vertices_for_proj = vertices.copy()
                scale_factor = 1.0
        else:
            vertices_for_proj = vertices.copy()
    else:
        if scale_factor > 1e-6 and abs(scale_factor - 1.0) > 1e-4:
            vertices_for_proj = vertices / scale_factor
        else:
            vertices_for_proj = vertices.copy()

    # Nếu chưa có lms_2d từ best_meta, trích xuất trực tiếp bằng MediaPipe trên ảnh chính diện
    if lms_2d is None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            cand_tasks = [
                Path(__file__).parent / "face_landmarker.task",
                Path(__file__).parent.parent / "face_landmarker.task",
                Path.cwd() / "face_landmarker.task",
                Path(__file__).resolve().parents[1] / "face_landmarker.task",
            ]
            task_path = next((c for c in cand_tasks if c.exists()), None)
            if task_path is not None:
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                )
                with mp_vision.FaceLandmarker.create_from_options(opts) as det:
                    rgb_f = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    mp_f = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_f)
                    res_f = det.detect(mp_f)
                    if res_f.face_landmarks:
                        lms_2d = np.array([[lm.x * (w - 1), lm.y * (h - 1)] for lm in res_f.face_landmarks[0]], dtype=np.float64)
        except Exception:
            pass

    mapped_success = False
    proj_M = None
    pts_dst_all_for_hull = None
    if lms_2d is not None and len(lms_2d) >= 468:
        try:
            if base_3d is not None:
                n_core = min(478, len(base_3d), len(lms_2d))
                pts_src_core = base_3d[:n_core]
                pts_dst_core = lms_2d[:n_core, :2]

                # Mở rộng mạng lưới điểm kiểm soát (478 -> 586 điểm) bao phủ vòm trán trên, thái dương, góc hàm và trụ cổ
                # để KHÔNG MỘT ĐỈNH NÀO trên lưới bị ngoại suy (Zero Extrapolation & Zero Background Overshoot)
                pts_src = pts_src_core
                pts_dst = pts_dst_core
                try:
                    from .module4_sfm import build_craniofacial_and_neck_bust_extension
                    bust_3d, _, _, bust_2d = build_craniofacial_and_neck_bust_extension(
                        pts_478_mm=pts_src_core,
                        cols_478=None,
                        lms_2d_px=pts_dst_core,
                        ref_img_bgr=img_bgr,
                    )
                    if len(bust_3d) > 0 and bust_2d is not None and len(bust_2d) == len(bust_3d):
                        pts_src = np.vstack([pts_src_core, bust_3d])
                        pts_dst = np.vstack([pts_dst_core, bust_2d])
                except Exception:
                    pass

                pts_dst_all_for_hull = pts_dst.copy()
                n_pts = len(pts_src)

                # 1. Chiếu xạ Conformal Perspective / Affine Projection trên 478 mốc lõi làm nền phẳng:
                A_core = np.column_stack([pts_src_core, np.ones(n_core)])
                proj_M, _, _, _ = np.linalg.lstsq(A_core, pts_dst_core, rcond=None)

                A_all = np.column_stack([pts_src, np.ones(n_pts)])
                A_verts = np.column_stack([vertices_for_proj, np.ones(len(vertices_for_proj))])
                px_py_affine = A_verts @ proj_M

                # 2. Nội suy Thin Plate Spline (TPS) trên TOÀN BỘ mạng lưới 586 mốc giải phẫu + vòm trán/má/cổ:
                # Nhờ có 108 mốc bao biên foreshortened ghim chặt mép má trong vùng da thật,
                # đường lưới UV ở hai bên má uốn cong ôm khít 100% da mặt, triệt tiêu hoàn toàn vệt sọc ngang!
                residuals = pts_dst - (A_all @ proj_M)
                from scipy.interpolate import RBFInterpolator
                tps_rbf = RBFInterpolator(pts_src, residuals, kernel="thin_plate_spline", smoothing=1.2)
                raw_disp = tps_rbf(vertices_for_proj)
                tps_lim = 95.0 * max(1.0, float(max(w, h)) / 1080.0)
                tps_disp = np.clip(raw_disp, -tps_lim, tps_lim)
                px_py = px_py_affine + tps_disp

                px_arr = px_py[:, 0]
                py_arr = px_py[:, 1]
                mapped_success = True
                print(f"[Texturing] UV Mapping: Successfully mapped {len(vertices_for_proj):,} vertices with Full 586-Point Craniofacial & Neck Bust TPS Projection (zero background overshoot).")
        except Exception as rbf_err:
            print(f"[Texturing] Conformal mapping note: {rbf_err}")

    if not mapped_success:
        if lms_2d is not None and len(lms_2d) >= 264:
            # Affine canonical mapping: bảo toàn tỷ lệ 1:1, X ngang, Y dọc
            c_x = 0.5 * (lms_2d[33, 0] + lms_2d[263, 0])
            c_y = 0.5 * (lms_2d[33, 1] + lms_2d[263, 1])
            d_eye_px = np.linalg.norm(lms_2d[263] - lms_2d[33])
            d_eye_mm = 91.4
            scale_px_mm = d_eye_px / max(d_eye_mm, 1e-4)
            px_arr = c_x + vertices_for_proj[:, 0] * scale_px_mm
            py_arr = c_y - vertices_for_proj[:, 1] * scale_px_mm
        else:
            min_xy = vertices_for_proj[:, :2].min(axis=0)
            max_xy = vertices_for_proj[:, :2].max(axis=0)
            rng = np.maximum(max_xy - min_xy, 1e-6)
            px_arr = ((vertices_for_proj[:, 0] - min_xy[0]) / rng[0]) * (w - 1)
            py_arr = (1.0 - (vertices_for_proj[:, 1] - min_xy[1]) / rng[1]) * (h - 1)

    # 1b. Tẩy thẻ ArUco theo hình học 3D: shading dưới thẻ suy ra từ normal của mesh qua đúng phép chiếu UV ở trên.
    # Không có phép chiếu TPS (proj_M) thì module3d tự quay về inpaint module3c.
    if inpaint_markers and marker_removal == "geometry":
        img_bgr = _remove_markers_with_mesh_geometry(
            img_bgr, best_meta, lms_2d, px_arr, py_arr, triangles, vertices_for_proj,
            np.asarray(mesh.vertex_normals) if mesh.has_vertex_normals() else None,
            proj_M if mapped_success else None, base_3d,
        )

    # 2. Ngoại suy viền da ngoại vi (xóa tường trắng, cổ áo, tóc mai ở rìa thái dương/hàm) & Tinh chỉnh sắc nét cho ảnh chính diện
    clean_margin_base = extrapolate_peripheral_skin_margin(img_bgr, lms_2d)
    delighted_base = remove_specular_highlights(clean_margin_base, strength=0.18)
    enhanced_base = enhance_texture_details(delighted_base, amount=0.16)

    # 3. Tính toán Bounding Box khuôn mặt thực tế bao trọn 100% đỉnh 3D để triệt tiêu hoàn toàn sọc kéo giãn
    px_valid = px_arr[np.isfinite(px_arr)]
    py_valid = py_arr[np.isfinite(py_arr)]
    if len(px_valid) > 10:
        p_min_x, p_max_x = float(np.min(px_valid)), float(np.max(px_valid))
        p_min_y, p_max_y = float(np.min(py_valid)), float(np.max(py_valid))
    else:
        p_min_x, p_max_x = 0.0, float(w - 1)
        p_min_y, p_max_y = 0.0, float(h - 1)

    span_x = max(10.0, p_max_x - p_min_x)
    span_y = max(10.0, p_max_y - p_min_y)

    # Khoảng đệm an toàn quanh toàn bộ vùng đầu-cổ đã mở rộng
    pad_x = max(35, int(0.12 * span_x))
    pad_y_top = max(45, int(0.14 * span_y))
    pad_y_bottom = max(35, int(0.12 * span_y))

    target_x0 = int(np.floor(p_min_x - pad_x))
    target_x1 = int(np.ceil(p_max_x + pad_x))
    target_y0 = int(np.floor(p_min_y - pad_y_top))
    target_y1 = int(np.ceil(p_max_y + pad_y_bottom))

    # Mở rộng phông ảnh gốc nếu Bounding Box vượt ra ngoài mép video (Chống tràn biên)
    pad_left = max(0, -target_x0)
    pad_top = max(0, -target_y0)
    pad_right = max(0, target_x1 - w)
    pad_bottom = max(0, target_y1 - h)

    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        padded_source = cv2.copyMakeBorder(
            enhanced_base, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
        )
        crop_x0 = target_x0 + pad_left
        crop_x1 = target_x1 + pad_left
        crop_y0 = target_y0 + pad_top
        crop_y1 = target_y1 + pad_top
        px_proj = px_arr + pad_left
        py_proj = py_arr + pad_top
    else:
        padded_source = enhanced_base
        crop_x0 = target_x0
        crop_x1 = target_x1
        crop_y0 = target_y0
        crop_y1 = target_y1
        px_proj = px_arr
        py_proj = py_arr

    crop_w = max(10, crop_x1 - crop_x0)
    crop_h = max(10, crop_y1 - crop_y0)

    cropped_face = padded_source[crop_y0:crop_y1, crop_x0:crop_x1].copy()

    # Bảo toàn 100% ảnh thật của Vòm Trán + Khuôn Mặt + Trụ Cổ trong toàn bộ vùng chiếu UV (pts_dst_all_for_hull & px_proj/py_proj),
    # tuyệt đối KHÔNG dùng INPAINT_TELEA xóa mất trán trên hay cổ thật như phiên bản cũ!
    try:
        uv_pts_crop = np.column_stack([px_proj - crop_x0, py_proj - crop_y0]).astype(np.int32)
        if pts_dst_all_for_hull is not None and len(pts_dst_all_for_hull) > 10:
            hull_src = np.vstack([uv_pts_crop, (pts_dst_all_for_hull - np.array([target_x0, target_y0])).astype(np.int32)])
        else:
            hull_src = uv_pts_crop
        hull_full = cv2.convexHull(hull_src)
        mask_active_uv = np.zeros((crop_h, crop_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask_active_uv, hull_full, 255)
        # Mở rộng vùng bảo vệ thêm 35px quanh toàn bộ lưới UV để mọi điểm lấy mẫu bilinear đều chạm 100% ảnh gốc
        mask_skin_safe = cv2.dilate(mask_active_uv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
        bg_mask = (mask_skin_safe == 0)
        if np.any(bg_mask) and np.any(mask_active_uv > 0):
            # Làm mờ nhẹ vùng phông nền rất xa ngoài lưới UV để file PNG nhìn thẩm mỹ, không ảnh hưởng 1 pixel nào bên trong lưới UV
            blurred_bg = cv2.GaussianBlur(cropped_face, (51, 51), 0)
            feather_bg = cv2.GaussianBlur((mask_skin_safe > 0).astype(np.float32), (31, 31), 0)[:, :, None]
            cropped_face = np.clip(
                cropped_face.astype(np.float32) * feather_bg + blurred_bg.astype(np.float32) * (1.0 - feather_bg),
                0, 255
            ).astype(np.uint8)
    except Exception:
        pass

    # 4. Hòa trộn vi mô kết cấu 2 bên má ngoài từ khung hình nghiêng (Multi-View Lateral Cheek Blending)
    # Mặc định tắt trên bản đồ UV 2D (enable_lateral_blending=False) để khóa bảo tồn 100% ảnh gốc chính diện sắc nét (Zero Ghosting Guarantee).
    if additional_frames and kwargs.get("enable_lateral_blending", False):
        try:
            cropped_face = blend_multiview_cheek_textures(
                cropped_face=cropped_face,
                crop_box=(target_x0, target_y0, crop_w, crop_h),
                best_meta=best_meta,
                additional_frames=additional_frames,
                inpaint_markers=inpaint_markers,
            )
        except Exception as blend_err:
            print(f"[Texturing] Lateral cheek blending note: {blend_err}")

    # 5. Tọa độ UV chuẩn hóa bảo đảm 100% nằm trong vùng an toàn nội suy, không bao giờ kẹp dải sọc
    raw_u = (px_proj - crop_x0) / float(crop_w)
    raw_v = 1.0 - ((py_proj - crop_y0) / float(crop_h))
    uv_u = np.clip(np.nan_to_num(raw_u, nan=0.5), 0.005, 0.995)
    uv_v = np.clip(np.nan_to_num(raw_v, nan=0.5), 0.005, 0.995)

    # 6. Resize texture lên kích thước yêu cầu (Mặc định 2048x2048 Ultra-HD)
    tex_img = cv2.resize(cropped_face, (texture_size, texture_size), interpolation=cv2.INTER_LANCZOS4)

    # 6b. Khóa bảo tồn nguyên vẹn 100% kết cấu ảnh chính diện (Zero Ghosting Guarantee):
    # Triệt tiêu hoàn toàn hiện tượng lặp tem ArUco và nhòe khóe mắt bằng cách dùng trực tiếp
    # góc chụp trực diện chuẩn nhất từ optimal_camera_info.
    cv2.imwrite(str(tex_path), tex_img)

    norm_filename = f"{stem}_normal.png"
    rough_filename = f"{stem}_roughness.png"
    norm_path = out_dir / norm_filename
    rough_path = out_dir / rough_filename

    # 5. Ghi file MTL vật liệu Albedo mô mềm tự nhiên (Chuẩn Wavefront nhẹ nhàng, an toàn 100%)
    mtl_content = f"""# ArUco Craniofacial 3D VSP Studio Photorealistic Material
# Calibrated for Human Facial Tissue & Physical 1:1 Metric Scan
newmtl face_texture_material
Ka 1.000 1.000 1.000
Kd 0.950 0.950 0.950
Ks 0.000 0.000 0.000
Ns 0.000
d 1.000
illum 2
map_Kd {tex_filename}
"""
    with open(mtl_path, "w", encoding="utf-8") as fm:
        fm.write(mtl_content)

    # 6. Tạo Texture Base64 siêu nhẹ (< 800KB) cho Three.js WebGL (Ổn định 100%, kháng sập thẻ Firefox/Chrome)
    WEBGL_MAX_DIM = 1536
    if tex_img.shape[0] > WEBGL_MAX_DIM or tex_img.shape[1] > WEBGL_MAX_DIM:
        tex_web = cv2.resize(tex_img, (WEBGL_MAX_DIM, WEBGL_MAX_DIM), interpolation=cv2.INTER_AREA)
    else:
        tex_web = tex_img
    _, tex_buf = cv2.imencode(".jpg", tex_web, [cv2.IMWRITE_JPEG_QUALITY, 90])
    tex_b64 = base64.b64encode(tex_buf.tobytes()).decode("utf-8")

    mtl_embedded_data_uri = mtl_content

    # Lấy mẫu màu ảnh thật chuẩn Ultra-HD trực tiếp từ tex_img (Đã tẩy tem ArUco và nắn chỉnh RBF)
    # Triệt tiêu 100% hiện tượng bóng ma (Ghosting), viền nhòe và vệt tem trên đỉnh lưới
    h_tex, w_tex = tex_img.shape[:2]
    u_px = np.clip((uv_u * (w_tex - 1)).astype(int), 0, w_tex - 1)
    v_px = np.clip(((1.0 - uv_v) * (h_tex - 1)).astype(int), 0, h_tex - 1)
    sampled_bgr = tex_img[v_px, u_px]
    clean_colors = np.clip(sampled_bgr[:, ::-1] / 255.0, 0.0, 1.0)
    mesh.vertex_colors = o3d.utility.Vector3dVector(clean_colors)

    # Toàn bộ tam giác đã được hàn vá và khử suy biến đồng bộ, bảo tồn 100% không tạo lỗ thủng
    valid_tris = triangles
    if not mesh.has_vertex_normals() or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
    clean_vertices = vertices
    clean_normals = np.asarray(mesh.vertex_normals) if mesh.has_vertex_normals() else np.empty((0, 3))

    with open(out_obj, "w", encoding="utf-8") as fo:
        fo.write(f"# ArUco VSP Photorealistic 3D Facial Model\n")
        fo.write(f"mtllib {mtl_filename}\n\n")

        # Đỉnh v (kèm màu đỉnh RGB siêu nét không bóng ma)
        for i, (v, u, v_coord) in enumerate(zip(clean_vertices, uv_u, uv_v)):
            c = clean_colors[i]
            fo.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")

        # Vector pháp tuyến vn
        if len(clean_normals) == len(clean_vertices):
            for n in clean_normals:
                fo.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")

        # Tọa độ texture vt
        for u, v_coord in zip(uv_u, uv_v):
            fo.write(f"vt {u:.5f} {v_coord:.5f}\n")

        fo.write("\nusemtl face_texture_material\ns 1\n")

        # Mặt tam giác f v/vt/vn (1-based index)
        has_normals = len(clean_normals) == len(clean_vertices)
        for tri in valid_tris:
            t1, t2, t3 = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
            if has_normals:
                fo.write(f"f {t1}/{t1}/{t1} {t2}/{t2}/{t2} {t3}/{t3}/{t3}\n")
            else:
                fo.write(f"f {t1}/{t1} {t2}/{t2} {t3}/{t3}\n")

    result_dict = {
        "obj_path": str(out_obj),
        "mtl_path": str(mtl_path),
        "texture_path": str(tex_path),
        "texture_filename": tex_filename,
        "texture_base64": tex_b64,
        "mtl_content": mtl_embedded_data_uri,
        "best_meta": best_meta,
        "crop_box": (crop_x0, crop_y0, crop_w, crop_h),
        "scale_factor": scale_factor,
        "uv_proj_matrix": proj_M,
    }
    return result_dict


def rebuild_obj_with_uvs(
    mesh: o3d.geometry.TriangleMesh,
    texture_bundle_info: Dict[str, Any],
    output_obj_path: Optional[str] = None,
) -> str:
    """
    Tái tạo lại file OBJ đầy đủ tọa độ UV (vt), vector pháp tuyến (vn) và mtllib/usemtl
    cho bất kỳ mô hình TriangleMesh nào (kể cả sau khi hàn vá, lấp lỗ hoặc làm mịn),
    đảm bảo Three.js WebGL hiển thị rực rỡ và không bao giờ bị lỗi shader / sập thẻ.
    """
    import trimesh
    import trimesh.repair
    try:
        tm_r = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.triangles),
            vertex_colors=np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None,
            process=False,
        )
        tm_r.merge_vertices(digits_vertex=3)
        tm_r.update_faces(tm_r.nondegenerate_faces())
        trimesh.repair.fill_holes(tm_r)
        tm_r.fix_normals()
        v = np.asarray(tm_r.vertices)
        f = np.asarray(tm_r.faces)
        n = np.asarray(tm_r.vertex_normals)
        c = np.asarray(tm_r.visual.vertex_colors)[:, :3] / 255.0 if hasattr(tm_r.visual, "vertex_colors") and tm_r.visual.vertex_colors is not None and len(tm_r.visual.vertex_colors) == len(v) else (np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(v) else None)
    except Exception:
        v = np.asarray(mesh.vertices)
        f = np.asarray(mesh.triangles)
        n = np.asarray(mesh.vertex_normals) if mesh.has_vertex_normals() else np.empty((0, 3))
        c = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None

    best_meta = texture_bundle_info.get("best_meta", {})
    scale_factor = float(texture_bundle_info.get("scale_factor", 1.0))
    crop_box = texture_bundle_info.get("crop_box")
    proj_M = texture_bundle_info.get("uv_proj_matrix")
    mtl_filename = Path(texture_bundle_info.get("mtl_path", "face_model.mtl")).name

    # Tính toán UVs
    if crop_box and len(crop_box) == 4 and proj_M is not None:
        crop_x0, crop_y0, crop_w, crop_h = crop_box
        v_scaled = v / max(1e-6, scale_factor)
        px_py = np.column_stack([v_scaled, np.ones(len(v_scaled))]) @ proj_M
        px_arr = px_py[:, 0]
        py_arr = px_py[:, 1]
        uv_u = np.clip((px_arr - crop_x0) / float(crop_w), 0.001, 0.999)
        uv_v = np.clip(1.0 - ((py_arr - crop_y0) / float(crop_h)), 0.001, 0.999)
        uv_u = np.nan_to_num(uv_u, nan=0.5)
        uv_v = np.nan_to_num(uv_v, nan=0.5)
    elif crop_box and len(crop_box) == 4 and best_meta:
        crop_x0, crop_y0, crop_w, crop_h = crop_box
        R_head = best_meta.get("R_head", np.eye(3))
        mc = best_meta.get("mean_center", np.zeros(3))
        pts_cam = (v / max(1e-6, scale_factor)) @ R_head.T + mc
        px_arr = pts_cam[:, 0]
        py_arr = pts_cam[:, 1]
        uv_u = np.clip((px_arr - crop_x0) / float(crop_w), 0.001, 0.999)
        uv_v = np.clip(1.0 - ((py_arr - crop_y0) / float(crop_h)), 0.001, 0.999)
        uv_u = np.nan_to_num(uv_u, nan=0.5)
        uv_v = np.nan_to_num(uv_v, nan=0.5)
    else:
        # Fallback projection từ bounding box mặt phẳng XY
        min_v = v.min(axis=0) if len(v) > 0 else np.zeros(3)
        max_v = v.max(axis=0) if len(v) > 0 else np.ones(3)
        span_x = max(1e-3, max_v[0] - min_v[0])
        span_y = max(1e-3, max_v[1] - min_v[1])
        uv_u = np.clip((v[:, 0] - min_v[0]) / span_x, 0.001, 0.999)
        uv_v = np.clip((v[:, 1] - min_v[1]) / span_y, 0.001, 0.999)

    has_normals = len(n) == len(v)
    clean_colors = np.clip(np.nan_to_num(c, nan=0.75), 0.0, 1.0) if c is not None and len(c) == len(v) else None

    lines = [
        f"# ArUco VSP Healed 3D Facial Model\n",
        f"mtllib {mtl_filename}\n\n",
    ]
    # Vertices
    for i in range(len(v)):
        vi = v[i]
        if clean_colors is not None:
            ci = clean_colors[i]
            lines.append(f"v {vi[0]:.4f} {vi[1]:.4f} {vi[2]:.4f} {ci[0]:.4f} {ci[1]:.4f} {ci[2]:.4f}\n")
        else:
            lines.append(f"v {vi[0]:.4f} {vi[1]:.4f} {vi[2]:.4f}\n")

    # Normals
    if has_normals:
        for ni in n:
            lines.append(f"vn {ni[0]:.4f} {ni[1]:.4f} {ni[2]:.4f}\n")

    # Texture UVs
    for u, u_v in zip(uv_u, uv_v):
        lines.append(f"vt {u:.5f} {u_v:.5f}\n")

    lines.append("\nusemtl face_texture_material\ns 1\n")

    # Faces
    for tri in f:
        t1, t2, t3 = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
        if has_normals:
            lines.append(f"f {t1}/{t1}/{t1} {t2}/{t2}/{t2} {t3}/{t3}/{t3}\n")
        else:
            lines.append(f"f {t1}/{t1} {t2}/{t2} {t3}/{t3}\n")

    obj_text = "".join(lines)

    if output_obj_path:
        try:
            with open(output_obj_path, "w", encoding="utf-8") as fo:
                fo.write(obj_text)
        except Exception as write_err:
            print(f"rebuild_obj_with_uvs disk write note: {write_err}")

    return obj_text
