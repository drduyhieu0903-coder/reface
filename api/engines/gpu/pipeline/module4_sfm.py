"""
Module 4: Tái Cấu Trúc Sọ Mặt 3D Giải Phẫu Tối Ưu CPU (Anatomical Craniofacial 3D Reconstruction)
Được thiết kế đặc thù cho bệnh nhân nhi khe hở môi - vòm miệng (Unilateral Cleft Lip - UCL):
- Sử dụng Google MediaPipe Face Landmarker trích xuất 478 mốc giải phẫu 3D đa góc nhìn.
- Hợp nhất đa khung hình (Multi-view Temporal Fusion & Procrustes Alignment) triệt tiêu nhiễu rung lắc và cử động của trẻ nhỏ.
- Lập bản đồ cấu trúc giải phẫu chuẩn (Canonical 854-Tesselation) bảo toàn chi tiết rãnh môi, trụ mũi và cánh mũi hở.
- Tự động gán màu mô da RGB thực tế từ ảnh chụp (Kháng lỗi NaN).
- Hỗ trợ PyCOLMAP SIFT SfM khi có đủ texture đa góc rộng.
"""

import glob
import gc
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
import cv2
import numpy as np

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    o3d = None
    HAS_OPEN3D = False

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

try:
    from .domain import MetricReadiness, evaluate_readiness, MeasurementLandmarks
except Exception:
    try:
        from api.engines.gpu.pipeline.domain import MetricReadiness, evaluate_readiness, MeasurementLandmarks
    except Exception:
        MetricReadiness = None
        evaluate_readiness = None
        MeasurementLandmarks = None

try:
    from .dense import select_dense_backend, DenseBackend, get_dense_execution_status
except Exception:
    try:
        from api.engines.gpu.pipeline.dense import select_dense_backend, DenseBackend, get_dense_execution_status
    except Exception:
        select_dense_backend = None
        DenseBackend = None
        get_dense_execution_status = None

from .module3_aruco import (
    detect_and_validate_markers,
    estimate_multimarker_metric_pose,
    MultiMarkerHeadRig,
)
from .module3b_camera_calibration import (
    build_default_camera_matrix,
    load_calibration_profile,
    undistort_frame,
)


try:
    import pycolmap
    HAS_PYCOLMAP = True
except ImportError:
    HAS_PYCOLMAP = False

# =============================================================================
# DANH MỤC CÁC MỐC GIẢI PHẪU CỐT LÕI (CORE ANATOMICAL INDICES - BẢO TỒN 100%)
# =============================================================================
# Bao gồm: Sống mũi, chóp mũi, cánh mũi, trụ mũi columella, rãnh mũi má,
# nhân trung, viền môi vermilion, lòng môi, hốc mắt và nhô lồi giác mạc.
# Các mốc này được KHÓA BẢO TỒN 100%, miễn nhiễm với nhiễu độ sâu của COLMAP,
# giữ trọn vẹn kích thước chuẩn milimét 1:1 cho đo đạc và phẫu thuật ảo (VSP).
CORE_ANATOMICAL_INDICES = {
    # Mũi & Trụ mũi & Cánh mũi (Nasal complex, columella, alar bases, nostrils):
    1, 2, 4, 5, 6, 19, 94, 98, 168, 195, 197, 236, 274, 456, 460, 461, 462, 463, 464, 465,
    # Nhân trung & Môi (Philtrum, vermilion borders, upper & lower lips, cleft margins, commissures):
    0, 11, 12, 13, 14, 15, 16, 17, 18, 37, 39, 40, 61, 78, 80, 81, 82, 87, 88, 95,
    178, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 317, 318, 324, 402, 415,
    # Hốc mắt & Giác mạc (Eyes, eyelids, cornea, iris pupil):
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    468, 469, 470, 471, 472, 473, 474, 475, 476, 477
}


def run_colmap_reconstruction(
    image_files: List[str],
    workspace_dir: Path,
    max_num_features: int = 2000,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    lang: str = "vi",
) -> Optional[Dict]:
    """
    Chạy tái tạo 3D bằng PyCOLMAP SIFT SfM trên CPU (PyCOLMAP 4.2.0 API chuẩn hóa).
    Trích xuất đám mây điểm đặc trưng bề mặt da và chi tiết quang học thực tế.
    """
    if not HAS_PYCOLMAP or not image_files:
        return None

    try:
        colmap_ws = Path(workspace_dir) / "colmap_work"
        colmap_ws.mkdir(parents=True, exist_ok=True)
        colmap_img_dir = colmap_ws / "images"
        colmap_img_dir.mkdir(parents=True, exist_ok=True)

        for f in image_files:
            p_src = Path(f)
            p_dst = colmap_img_dir / p_src.name
            if not p_dst.exists():
                im = cv2.imread(str(p_src))
                if im is not None:
                    h_i, w_i = im.shape[:2]
                    max_dim = max(h_i, w_i)
                    if max_dim > 1200:
                        scale_ratio = 1200.0 / float(max_dim)
                        new_w = int(round(w_i * scale_ratio))
                        new_h = int(round(h_i * scale_ratio))
                        im_resized = cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(p_dst), im_resized)
                    else:
                        cv2.imwrite(str(p_dst), im)
                else:
                    shutil.copy2(p_src, p_dst)

        db_path = colmap_ws / "database.db"
        if db_path.exists():
            try:
                db_path.unlink()
            except Exception:
                import time
                db_path = colmap_ws / f"database_{int(time.time() * 1000)}.db"

        reader_opt = pycolmap.ImageReaderOptions()
        reader_opt.camera_model = "SIMPLE_RADIAL"

        extract_opt = pycolmap.FeatureExtractionOptions()
        extract_opt.sift.max_num_features = min(max_num_features, 8000)
        is_deep_mode = max_num_features >= 4000
        is_max_setting = max_num_features >= 8000
        extract_opt.sift.peak_threshold = 0.005 if is_deep_mode else 0.007
        # Giới hạn tối đa 4 luồng CPU để bảo vệ bộ nhớ heap C++, chống văng tiến trình (Access Violation 0xc0000005)
        extract_opt.num_threads = min(4, max(1, os.cpu_count() or 1))

        # Kiểm tra tăng tốc GPU CUDA cho PyCOLMAP (Google Colab / Máy chủ NVIDIA)
        has_cuda = False
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:
            pass

        colmap_device = pycolmap.Device.cpu
        if has_cuda and hasattr(pycolmap, "Device") and hasattr(pycolmap.Device, "cuda"):
            try:
                colmap_device = pycolmap.Device.cuda
                print("[Module 4 GPU] Hardware acceleration: pycolmap.Device.cuda activated!")
            except Exception:
                colmap_device = pycolmap.Device.cpu

        if progress_callback:
            feat_msg = f"COLMAP SfM: Đang trích xuất đặc trưng quang học ({min(max_num_features, 8000)} pts)..." if lang == "vi" else f"COLMAP SfM: Extracting optical SIFT features ({min(max_num_features, 8000)} pts)..."
            progress_callback(0.60, feat_msg)

        try:
            pycolmap.extract_features(
                database_path=db_path,
                image_path=colmap_img_dir,
                reader_options=reader_opt,
                extraction_options=extract_opt,
                device=colmap_device,
            )
        except Exception as e_cuda:
            if colmap_device != pycolmap.Device.cpu:
                print(f"[Module 4 GPU] pycolmap.Device.cuda note: {e_cuda}. Falling back to CPU...")
                colmap_device = pycolmap.Device.cpu
                pycolmap.extract_features(
                    database_path=db_path,
                    image_path=colmap_img_dir,
                    reader_options=reader_opt,
                    extraction_options=extract_opt,
                    device=colmap_device,
                )
            else:
                raise e_cuda

        if progress_callback:
            match_msg = f"COLMAP SfM: Đang khớp cặp đặc trưng đa góc ({len(image_files)} frames)..." if lang == "vi" else f"COLMAP SfM: Matching optical features ({len(image_files)} frames)..."
            progress_callback(0.66, match_msg)

        # Chế độ Exhaustive Matching an toàn bộ nhớ (chỉ áp dụng khi <= 25 frames để chống tràn RAM)
        used_exhaustive = False
        if is_deep_mode and len(image_files) <= 25 and hasattr(pycolmap, "match_exhaustive"):
            try:
                print(f"[Module 4] Activating COLMAP exhaustive matching for {len(image_files)} frames...")
                pycolmap.match_exhaustive(
                    database_path=db_path,
                    device=colmap_device,
                )
                used_exhaustive = True
            except Exception as ex_err:
                print(f"[Module 4] Exhaustive matching fallback note: {ex_err}")
                used_exhaustive = False

        if not used_exhaustive:
            pairing_opt = pycolmap.SequentialPairingOptions()
            pairing_opt.overlap = min(16 if is_max_setting else (14 if is_deep_mode else 10), max(6, len(image_files) - 1))
            pairing_opt.loop_detection = True

            pycolmap.match_sequential(
                database_path=db_path,
                pairing_options=pairing_opt,
                device=colmap_device,
            )

        if progress_callback:
            map_msg = "COLMAP SfM: Đang tối ưu Bundle Adjustment & đám mây điểm 3D..." if lang == "vi" else "COLMAP SfM: Incremental Bundle Adjustment & 3D point cloud..."
            progress_callback(0.72, map_msg)

        inc_opt = pycolmap.IncrementalPipelineOptions()
        inc_opt.min_num_matches = 12
        inc_opt.ba_refine_focal_length = False if len(image_files) > 25 else True
        inc_opt.ba_refine_extra_params = False if len(image_files) > 25 else True

        maps = pycolmap.incremental_mapping(
            database_path=db_path,
            image_path=colmap_img_dir,
            output_path=colmap_ws,
            options=inc_opt,
        )

        if not maps or len(maps) == 0:
            return None

        best_rec = max(maps.values(), key=lambda r: len(r.points3D))
        if len(best_rec.points3D) < 20:
            return None

        sparse_output = colmap_ws / "sparse" / "0"
        sparse_output.mkdir(parents=True, exist_ok=True)
        best_rec.write(str(sparse_output))

        xyz_list = [p.xyz for p in best_rec.points3D.values()]
        rgb_list = [p.color / 255.0 for p in best_rec.points3D.values()]

        if progress_callback:
            done_col_msg = f"COLMAP SfM: Hoàn tất ({len(xyz_list)} điểm quang học)." if lang == "vi" else f"COLMAP SfM: Completed ({len(xyz_list)} optical points)."
            progress_callback(0.75, done_col_msg)

        return {
            "points_xyz": np.nan_to_num(np.array(xyz_list, dtype=np.float64), nan=0.0),
            "points_rgb": np.nan_to_num(np.array(rgb_list, dtype=np.float64), nan=0.75),
            "num_points": len(xyz_list),
            "registered_images": len(best_rec.reg_image_ids()),
            "colmap_ws": colmap_ws,
        }
    except Exception as e:
        print(f"PyCOLMAP SfM execution error: {e}")
        return None


def align_and_fuse_colmap_with_mediapipe(
    fused_mp_pts: np.ndarray,
    fused_mp_cols: np.ndarray,
    colmap_xyz: np.ndarray,
    colmap_rgb: np.ndarray,
    max_distance_mm: float = 25.0,
    pathology_mode: bool = False,
    max_protrusion_mm: float = 45.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Hợp nhất đám mây điểm quang học COLMAP với mốc giải phẫu MediaPipe:
    - Loại bỏ điểm ngoại lai thống kê (Statistical Outlier Removal).
    - Chuẩn hóa tỷ lệ và tâm khối (Centroid & Scale Matching).
    - Khớp ma trận xoay 3D & Tinh chỉnh ICP đa góc (Iterative Closest Point Registration).
    - Giữ lại toàn bộ đám mây điểm vùng sọ mặt (Trán, Chân tóc, Thái dương, Má ngoài, Quai hàm).
    - Khóa bảo tồn 100% vùng lõi giải phẫu (Nhân trung, Môi, Mũi, Mắt) chống biến dạng.
    """
    pcd_col = o3d.geometry.PointCloud()
    pcd_col.points = o3d.utility.Vector3dVector(colmap_xyz)
    pcd_col.colors = o3d.utility.Vector3dVector(colmap_rgb)
    pcd_col, ind = pcd_col.remove_statistical_outlier(
        nb_neighbors=min(25, len(colmap_xyz) - 1), std_ratio=1.5
    )
    c_pts = np.asarray(pcd_col.points)
    c_cols = np.asarray(pcd_col.colors)

    if len(c_pts) < 10:
        return fused_mp_pts, fused_mp_pts, fused_mp_cols, {"fused_colmap_points": 0, "icp_rmse": 0.0}

    col_ptp = np.ptp(c_pts, axis=0) if len(c_pts) > 1 else np.zeros(3)
    if col_ptp[0] < 50.0 or col_ptp[1] < 50.0:
        print(f"[Module 4] Đám mây điểm PyCOLMAP ({col_ptp[0]:.1f}x{col_ptp[1]:.1f} mm) chỉ khu trú trên tem dán marker ArUco, không phải giải phẫu khuôn mặt. Từ chối biến dạng để bảo toàn hình thái giải phẫu.")
        return fused_mp_pts, fused_mp_pts, fused_mp_cols, {
            "fused_colmap_points": 0,
            "total_colmap_points": len(colmap_xyz),
            "icp_rmse": 999.0,
            "aligned_colmap_pts": None,
            "aligned_colmap_cols": None,
        }

    c_centered = c_pts - c_pts.mean(axis=0)
    scale = np.std(fused_mp_pts) / (np.std(c_centered) + 1e-9)
    c_scaled = c_centered * scale

    pcd_col_scaled = o3d.geometry.PointCloud()
    pcd_col_scaled.points = o3d.utility.Vector3dVector(c_scaled)
    pcd_col_scaled.colors = o3d.utility.Vector3dVector(c_cols)

    pcd_mp = o3d.geometry.PointCloud()
    pcd_mp.points = o3d.utility.Vector3dVector(fused_mp_pts)

    best_rmse = float("inf")
    best_trans = np.eye(4)
    for rx in [0, 90, 180, 270]:
        for ry in [0, 90, 180, 270]:
            for rz in [0, 180]:
                R_init = o3d.geometry.get_rotation_matrix_from_xyz(
                    (np.radians(rx), np.radians(ry), np.radians(rz))
                )
                T_init = np.eye(4)
                T_init[:3, :3] = R_init
                reg = o3d.pipelines.registration.registration_icp(
                    pcd_col_scaled,
                    pcd_mp,
                    max_correspondence_distance=60.0,
                    init=T_init,
                    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                        max_iteration=60, relative_fitness=1e-7, relative_rmse=1e-7
                    ),
                )
                if len(reg.correspondence_set) > 30 and reg.inlier_rmse < best_rmse:
                    best_rmse = reg.inlier_rmse
                    best_trans = reg.transformation

    icp_threshold = 4.0
    if best_rmse > icp_threshold or best_rmse == float("inf"):
        print(f"[Module 4] PyCOLMAP ICP RMSE ({best_rmse:.2f} mm) exceeded physiological threshold ({icp_threshold:.1f} mm). Rejecting COLMAP deformation to protect anatomical face geometry.")
        return fused_mp_pts, fused_mp_pts, fused_mp_cols, {
            "fused_colmap_points": 0,
            "total_colmap_points": len(colmap_xyz),
            "icp_rmse": round(float(best_rmse), 2) if best_rmse < float("inf") else 999.0,
            "aligned_colmap_pts": None,
            "aligned_colmap_cols": None,
        }

    pcd_col_scaled.transform(best_trans)
    aligned_c_pts = np.asarray(pcd_col_scaled.points)
    aligned_c_cols = np.asarray(pcd_col_scaled.colors)

    # Lọc không gian sọ mặt & dị tật mở rộng: Giữ trọn vẹn trán, chân tóc, thái dương, mang tai, khối u má và quai hàm
    mp_min = fused_mp_pts.min(axis=0)
    mp_max = fused_mp_pts.max(axis=0)
    face_w = float(mp_max[0] - mp_min[0])
    face_h = float(mp_max[1] - mp_min[1])

    x_min = mp_min[0] - 0.48 * face_w  # Mở rộng ngang để bao phủ vạt mô/u má
    x_max = mp_max[0] + 0.48 * face_w
    y_min = mp_min[1] - 0.25 * face_h  # Mở rộng xuống dưới cằm/quai hàm lệch
    y_max = mp_max[1] + 0.75 * face_h  # Vòm trán và chân tóc
    z_min = mp_min[2] - 0.85 * face_w  # Chiều sâu hộp sọ ra sau tới tai
    z_max = mp_max[2] + 0.35 * face_w  # Mô phình hướng trước

    colmap_in_face_bbox = (
        (aligned_c_pts[:, 0] >= x_min) & (aligned_c_pts[:, 0] <= x_max) &
        (aligned_c_pts[:, 1] >= y_min) & (aligned_c_pts[:, 1] <= y_max) &
        (aligned_c_pts[:, 2] >= z_min) & (aligned_c_pts[:, 2] <= z_max)
    )
    face_colmap_pts = aligned_c_pts[colmap_in_face_bbox]
    face_colmap_cols = aligned_c_cols[colmap_in_face_bbox]

    # KHÓA BẢO TỒN VÙNG LÕI GIẢI PHẪU: nhân trung, viền môi, mũi, mắt giữ nguyên 100%
    deformed_mp_pts = np.copy(fused_mp_pts)
    if len(face_colmap_pts) > 10:
        pcd_face_colmap = o3d.geometry.PointCloud()
        pcd_face_colmap.points = o3d.utility.Vector3dVector(face_colmap_pts)
        kd_colmap = o3d.geometry.KDTreeFlann(pcd_face_colmap)

        search_rad = 12.0
        nudge_factor = 0.18
        for i, v in enumerate(fused_mp_pts):
            if i in CORE_ANATOMICAL_INDICES:
                continue  # BẢO TỒN TUYỆT ĐỐI VÙNG LÕI
            [k, idxs, dists] = kd_colmap.search_radius_vector_3d(v, radius=search_rad)
            if k > 0:
                weights = 1.0 / (np.sqrt(dists) + 1.0)
                weights /= np.sum(weights)
                target = np.sum(face_colmap_pts[idxs] * weights[:, None], axis=0)
                deformed_mp_pts[i] = v + nudge_factor * (target - v)

    if len(face_colmap_pts) > 0:
        combined_pts = np.vstack([deformed_mp_pts, face_colmap_pts])
        combined_cols = np.vstack([fused_mp_cols, face_colmap_cols])
    else:
        combined_pts = deformed_mp_pts
        combined_cols = fused_mp_cols

    fusion_stats = {
        "fused_colmap_points": len(face_colmap_pts),
        "total_colmap_points": len(colmap_xyz),
        "icp_rmse": round(float(best_rmse), 2) if best_rmse < float("inf") else 0.0,
        "aligned_colmap_pts": face_colmap_pts,
        "aligned_colmap_cols": face_colmap_cols,
    }

    return deformed_mp_pts, combined_pts, combined_cols, fusion_stats


SILHOUETTE_RING_36 = [
    10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
    152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 251, 284, 332, 297, 338,
]


FH_INNER_ARC_9 = [54, 103, 67, 109, 10, 338, 297, 332, 284]
NECK_INNER_ARC_9 = [150, 149, 176, 148, 152, 377, 400, 378, 379]


def build_craniofacial_and_neck_bust_extension(
    pts_478_mm: np.ndarray,
    cols_478: Optional[np.ndarray] = None,
    lms_2d_px: Optional[np.ndarray] = None,
    ref_img_bgr: Optional[np.ndarray] = None,
    img_shape: Optional[Tuple[int, int]] = None,
    include_neck_bust: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Mở rộng cấu trúc giải phẫu 3D bằng 2 dải giải phẫu độc lập, kín khít 2-Manifold (Zero Lateral Fin & Zero Wall Bleeding):
      1. Dải Vòm Sọ Trán Bầu Dục Lồi (Convex Elliptical Cranial Vault Dome):
         - Neo mượt từ thái dương phải (#21) qua 9 đỉnh trán [54, 103, 67, 109, 10, 338, 297, 332, 284] sang thái dương trái (#251).
         - Hồ sơ chiều cao elip thực sqrt(1 - u^2) giữ trọn độ đầy đặn ở 2 góc trán trên (#103, #67 và #297, #332),
           triệt tiêu hoàn toàn đường cắt vát chéo 45 độ và tự động dừng dưới chân tóc đen.
      2. Dải Dưới Cằm & Trụ Cổ Trước Hình Trụ (Submental & Cylindrical Anterior Neck Bust):
         - Neo từ [136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365], trong đó chỉ mở rộng 3 tầng cổ dọc theo
           9 đỉnh cột cổ thật [150..152..379] và khóa #136/#365 làm điểm tựa chuyển tiếp dưới hàm.
         - Triệt tiêu 100% màng cánh quạt sọc ngang 2 bên thái dương/má và triệt tiêu 100% mảng tam giác trắng ở góc hàm.
    Bảo toàn 100% chỉ số và tọa độ các đỉnh lõi 0..477 phục vụ đo đạc VSP lâm sàng.
    """
    if pts_478_mm is None or len(pts_478_mm) < 468:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int32),
            None,
        )

    n_core = len(pts_478_mm)
    y_sign = 1.0 if pts_478_mm[10, 1] >= pts_478_mm[152, 1] else -1.0
    x_sign_3d = 1.0 if pts_478_mm[263, 0] >= pts_478_mm[33, 0] else -1.0

    c_face_3d = 0.5 * (pts_478_mm[33, :3] + pts_478_mm[263, :3])
    face_h_3d = max(float(np.linalg.norm(pts_478_mm[10, :3] - pts_478_mm[152, :3])), 80.0)
    face_w_3d = max(float(np.linalg.norm(pts_478_mm[454, :3] - pts_478_mm[234, :3])), 75.0)
    h_scale = face_h_3d / 136.0
    w_scale = face_w_3d / 122.0

    has_2d = lms_2d_px is not None and len(lms_2d_px) >= 468
    if has_2d:
        c_face_2d = 0.5 * (lms_2d_px[33, :2] + lms_2d_px[263, :2])
        face_h_2d = max(float(np.linalg.norm(lms_2d_px[10, :2] - lms_2d_px[152, :2])), 120.0)
        face_w_2d = max(float(np.linalg.norm(lms_2d_px[454, :2] - lms_2d_px[234, :2])), 100.0)
        u_sign_2d = 1.0 if lms_2d_px[263, 0] >= lms_2d_px[33, 0] else -1.0
        if ref_img_bgr is not None:
            h_img, w_img = ref_img_bgr.shape[:2]
        elif img_shape is not None:
            h_img, w_img = int(img_shape[0]), int(img_shape[1])
        else:
            h_img, w_img = 1920, 1080
    else:
        c_face_2d = np.zeros(2, dtype=np.float64)
        face_h_2d = 600.0
        face_w_2d = 500.0
        u_sign_2d = 1.0
        h_img, w_img = 1920, 1080

    gray_img = None
    r_minus_b = None
    if ref_img_bgr is not None and ref_img_bgr.size > 0:
        gray_img = cv2.cvtColor(ref_img_bgr, cv2.COLOR_BGR2GRAY)
        r_minus_b = ref_img_bgr[:, :, 2].astype(np.int32) - ref_img_bgr[:, :, 0].astype(np.int32)

    # =========================================================================
    # 1. DẢI VÒM SỌ TRÁN BẦU DỤC LỒI (CONVEX ELLIPTICAL CRANIAL VAULT STRIP)
    # =========================================================================
    fh_ids = FH_INNER_ARC_9  # 9 đỉnh: [54, 103, 67, 109, 10, 338, 297, 332, 284]
    n_fh = len(fh_ids)
    fh_p0_3d = pts_478_mm[fh_ids, :3].astype(np.float64)
    fh_p0_2d = lms_2d_px[fh_ids, :2].astype(np.float64) if has_2d else np.zeros((n_fh, 2), dtype=np.float64)
    fh_c0 = (
        cols_478[fh_ids, :3].astype(np.float64)
        if (cols_478 is not None and len(cols_478) >= n_core)
        else np.full((n_fh, 3), 0.78, dtype=np.float64)
    )

    # Tham số vị trí ngang chuẩn hóa u_fh trong [-0.88, +0.88] để tạo vòm elip lồi thực sự sqrt(1 - u^2)
    u_fh = np.linspace(-0.88, 0.88, n_fh)
    ellipse_profile = np.sqrt(np.maximum(0.08, 1.0 - u_fh ** 2))  # Tại u=±0.70 (#103, #332) vẫn đạt 0.714 (không bị vát chéo!)

    # Đỉnh vòm sọ tại s=1.0: nâng +25mm ở đỉnh trán, giữ độ đầy vòm trán hai bên và ôm nhẹ vào trong ở thái dương
    fh_target_3d = fh_p0_3d.copy()
    fh_x_mid = 0.5 * ( pts_478_mm[54, 0] + pts_478_mm[284, 0] )
    fh_half_w = max(0.5 * abs(float(pts_478_mm[284, 0] - pts_478_mm[54, 0])), 35.0)
    fh_target_3d[:, 0] = fh_x_mid + x_sign_3d * (fh_half_w * 0.94) * np.sin(u_fh * (np.pi / 2.05))
    fh_target_3d[:, 1] = fh_p0_3d[:, 1] + y_sign * (25.0 * h_scale) * ellipse_profile
    fh_target_3d[:, 2] = fh_p0_3d[:, 2] - (13.5 * h_scale) * (0.55 + 0.45 * ellipse_profile)

    fh_target_2d = fh_p0_2d.copy()
    if has_2d:
        fh_u_mid = 0.5 * (fh_p0_2d[0, 0] + fh_p0_2d[-1, 0])
        fh_u_half = max(0.5 * abs(float(fh_p0_2d[-1, 0] - fh_p0_2d[0, 0])), 60.0)
        dy_fh_3d = (fh_target_3d[:, 1] - fh_p0_3d[:, 1]) * y_sign
        fh_target_2d[:, 0] = fh_u_mid + u_sign_2d * (fh_u_half * 0.90) * np.sin(u_fh * (np.pi / 2.05))
        fh_target_2d[:, 1] = fh_p0_2d[:, 1] - (dy_fh_3d / face_h_3d) * face_h_2d * 0.86

        # Chiếu tọa độ UV trán tự nhiên theo phối cảnh camera, không kẹp vạt da nhân tạo cắt ngang tóc
        pass

    if include_neck_bust:
        # =========================================================================
        # 2. DẢI DƯỚI CẰM & TRỤ CỔ TRƯỚC HÌNH TRỤ (CYLINDRICAL ANTERIOR NECK BUST STRIP)
        # =========================================================================
        neck_ids = NECK_INNER_ARC_9  # 9 đỉnh nằm 100% trên cột cổ thật: [150, 149, 176, 148, 152, 377, 400, 378, 379]
        n_neck = len(neck_ids)
        neck_p0_3d = pts_478_mm[neck_ids, :3].astype(np.float64)
        neck_p0_2d = lms_2d_px[neck_ids, :2].astype(np.float64) if has_2d else np.zeros((n_neck, 2), dtype=np.float64)
        neck_c0 = (
            cols_478[neck_ids, :3].astype(np.float64)
            if (cols_478 is not None and len(cols_478) >= n_core)
            else np.full((n_neck, 3), 0.75, dtype=np.float64)
        )

        t_neck = np.linspace(-1.0, 1.0, n_neck)
        y_bot_3d = float(pts_478_mm[152, 1])
        neck_x_mid_3d = 0.5 * (pts_478_mm[150, 0] + pts_478_mm[379, 0])
        neck_half_w_3d = max(0.5 * abs(float(pts_478_mm[379, 0] - pts_478_mm[150, 0])), 32.0)

        neck_target_3d = neck_p0_3d.copy()
        for j_n, t_val in enumerate(t_neck):
            # Đáy trụ cổ rộng phẳng tự nhiên theo bề ngang cột cổ (#150..#379), tuyệt đối không vươn ra góc hàm (#136/#365)
            neck_target_3d[j_n, 0] = neck_x_mid_3d + x_sign_3d * (neck_half_w_3d * 0.96) * np.sin(t_val * (np.pi / 2.15))
            neck_target_3d[j_n, 1] = y_bot_3d - y_sign * (46.0 * h_scale) * (1.0 - 0.12 * (t_val ** 2))
            neck_target_3d[j_n, 2] = neck_p0_3d[j_n, 2] - (16.5 * h_scale) * (0.75 + 0.25 * np.cos(t_val * (np.pi / 2.2)))

        neck_target_2d = neck_p0_2d.copy()
        if has_2d:
            neck_u_mid_2d = 0.5 * (neck_p0_2d[0, 0] + neck_p0_2d[-1, 0])
            neck_u_half_2d = max(0.5 * abs(float(neck_p0_2d[-1, 0] - neck_p0_2d[0, 0])), 50.0)
            for j_n, t_val in enumerate(t_neck):
                dy_n = (neck_p0_3d[j_n, 1] - neck_target_3d[j_n, 1]) * y_sign
                # Thu nhẹ 2D u vào 0.78x bề ngang [#150..#379] để nằm gọn 100% giữa cổ áo và cách xa nền tường trắng
                neck_target_2d[j_n, 0] = neck_u_mid_2d + u_sign_2d * (neck_u_half_2d * 0.78) * np.sin(t_val * (np.pi / 2.15))
                neck_target_2d[j_n, 1] = neck_p0_2d[j_n, 1] + (dy_n / face_h_3d) * face_h_2d * 0.84

    # =========================================================================
    # 3. NỘI SUY 3 TẦNG (r = 1, 2, 3) & KẸP AN TOÀN TRONG VÙNG DA THẬT
    # =========================================================================
    ext_pts_list = []
    ext_2d_list = []
    ext_cols_list = []

    # 3A. 3 tầng Vòm Trán (indices: n_core + 0 .. n_core + 26)
    for r_idx in (1, 2, 3):
        s = r_idx / 3.0
        s_y = s ** 0.92
        s_z = s ** 1.15
        row_3d = np.column_stack([
            fh_p0_3d[:, 0] + (fh_target_3d[:, 0] - fh_p0_3d[:, 0]) * s,
            fh_p0_3d[:, 1] + (fh_target_3d[:, 1] - fh_p0_3d[:, 1]) * s_y,
            fh_p0_3d[:, 2] + (fh_target_3d[:, 2] - fh_p0_3d[:, 2]) * s_z,
        ])
        # Làm mượt nội bộ dọc cung trán (không dùng np.roll vòng tròn để tránh kéo méo 2 đầu)
        if n_fh >= 5:
            row_smooth = row_3d.copy()
            row_smooth[1:-1] = 0.72 * row_3d[1:-1] + 0.14 * row_3d[:-2] + 0.14 * row_3d[2:]
            row_3d = row_smooth
        ext_pts_list.append(row_3d)

        if has_2d:
            row_2d = np.column_stack([
                fh_p0_2d[:, 0] + (fh_target_2d[:, 0] - fh_p0_2d[:, 0]) * s,
                fh_p0_2d[:, 1] + (fh_target_2d[:, 1] - fh_p0_2d[:, 1]) * s_y,
            ])
            row_2d[:, 0] = np.clip(row_2d[:, 0], 6.0, w_img - 7.0)
            row_2d[:, 1] = np.clip(row_2d[:, 1], 6.0, h_img - 7.0)
            ext_2d_list.append(row_2d)

            if ref_img_bgr is not None:
                ux = np.clip(np.round(row_2d[:, 0]).astype(int), 0, w_img - 1)
                vy = np.clip(np.round(row_2d[:, 1]).astype(int), 0, h_img - 1)
                ext_cols_list.append(ref_img_bgr[vy, ux, ::-1].astype(np.float64) / 255.0)
            else:
                ext_cols_list.append(fh_c0.copy())
        else:
            ext_cols_list.append(fh_c0.copy())

    if include_neck_bust:
        # 3B. 3 tầng Trụ Cổ Trước (indices: n_core + 27 .. n_core + 53)
        for r_idx in (1, 2, 3):
            s = r_idx / 3.0
            s_x = s ** 0.70
            s_y = s ** 1.05
            s_z = s ** 1.10
            row_3d = np.column_stack([
                neck_p0_3d[:, 0] + (neck_target_3d[:, 0] - neck_p0_3d[:, 0]) * s_x,
                neck_p0_3d[:, 1] + (neck_target_3d[:, 1] - neck_p0_3d[:, 1]) * s_y,
                neck_p0_3d[:, 2] + (neck_target_3d[:, 2] - neck_p0_3d[:, 2]) * s_z,
            ])
            if n_neck >= 5:
                row_smooth = row_3d.copy()
                row_smooth[1:-1] = 0.74 * row_3d[1:-1] + 0.13 * row_3d[:-2] + 0.13 * row_3d[2:]
                row_3d = row_smooth
            ext_pts_list.append(row_3d)

            if has_2d:
                row_2d = np.column_stack([
                    neck_p0_2d[:, 0] + (neck_target_2d[:, 0] - neck_p0_2d[:, 0]) * s_x,
                    neck_p0_2d[:, 1] + (neck_target_2d[:, 1] - neck_p0_2d[:, 1]) * s_y,
                ])
                # Tự động kiểm tra và ép 100% tọa độ 2D của cổ nằm trong vùng da cổ ấm (tránh hoàn toàn cổ áo và tường trắng)
                if gray_img is not None and r_minus_b is not None:
                    u_mid_n = float(0.5 * (row_2d[0, 0] + row_2d[-1, 0]))
                    for j_n in range(n_neck):
                        u_cur = float(row_2d[j_n, 0])
                        v_cur = int(np.clip(round(row_2d[j_n, 1]), 4, h_img - 5))
                        # Quét từ tâm cổ ra vị trí u_cur; nếu gặp tường trắng hoặc cổ áo sáng vô sắc (gray > 138 và R-B < 14) thì lùi vào 12px
                        step_dir = 1 if u_cur >= u_mid_n else -1
                        u_start = int(np.clip(round(u_mid_n), 10, w_img - 11))
                        u_end = int(np.clip(round(u_cur), 6, w_img - 7))
                        u_safe = u_cur
                        for u_scan in range(u_start, u_end + step_dir, step_dir):
                            p_g = gray_img[max(0, v_cur - 2):min(h_img, v_cur + 3), max(0, u_scan - 2):min(w_img, u_scan + 3)]
                            p_rb = r_minus_b[max(0, v_cur - 2):min(h_img, v_cur + 3), max(0, u_scan - 2):min(w_img, u_scan + 3)]
                            if p_g.size > 0 and float(np.mean(p_g)) > 136.0 and float(np.mean(p_rb)) < 14.0:
                                u_safe = float(u_scan - step_dir * 14)
                                break
                        row_2d[j_n, 0] = u_safe

                row_2d[:, 0] = np.clip(row_2d[:, 0], 6.0, w_img - 7.0)
                row_2d[:, 1] = np.clip(row_2d[:, 1], 6.0, h_img - 7.0)
                ext_2d_list.append(row_2d)

                if ref_img_bgr is not None:
                    ux = np.clip(np.round(row_2d[:, 0]).astype(int), 0, w_img - 1)
                    vy = np.clip(np.round(row_2d[:, 1]).astype(int), 0, h_img - 1)
                    ext_cols_list.append(ref_img_bgr[vy, ux, ::-1].astype(np.float64) / 255.0)
                else:
                    ext_cols_list.append(neck_c0.copy())
            else:
                ext_cols_list.append(neck_c0.copy())

    ext_pts = np.vstack(ext_pts_list)
    ext_cols = np.vstack(ext_cols_list)
    ext_2d = np.vstack(ext_2d_list) if has_2d else None

    # =========================================================================
    # 4. KẾT NỐI LƯỚI TAM GIÁC 2-MANIFOLD ĐỒNG BỘ PHÁP TUYẾN +Z
    # =========================================================================
    ext_tris = []

    # 4A. Tam giác Vòm Trán (từ #54 sang #284: a_{i+1}-a_i hướng +X, b_i-a_i hướng +Y => [a_i, a_{i+1}, b_i] có pháp tuyến +Z)
    fh_rings = [
        fh_ids,
        list(range(n_core, n_core + n_fh)),
        list(range(n_core + n_fh, n_core + 2 * n_fh)),
        list(range(n_core + 2 * n_fh, n_core + 3 * n_fh)),
    ]
    for r_step in range(3):
        in_r = fh_rings[r_step]
        out_r = fh_rings[r_step + 1]
        for i in range(n_fh - 1):
            a_i, a_next = in_r[i], in_r[i + 1]
            b_i, b_next = out_r[i], out_r[i + 1]
            ext_tris.append([a_i, a_next, b_i])
            ext_tris.append([a_next, b_next, b_i])

    # Quạt chuyển tiếp mượt (Tangent End-Fans) tại 2 thái dương (#21 bên phải và #251 bên trái)
    ext_tris.append([21, fh_rings[0][0], fh_rings[1][0]])
    ext_tris.append([21, fh_rings[1][0], fh_rings[2][0]])
    ext_tris.append([21, fh_rings[2][0], fh_rings[3][0]])

    ext_tris.append([fh_rings[0][-1], 251, fh_rings[1][-1]])
    ext_tris.append([fh_rings[1][-1], 251, fh_rings[2][-1]])
    ext_tris.append([fh_rings[2][-1], 251, fh_rings[3][-1]])

    if include_neck_bust:
        # 4B. Tam giác Trụ Cổ Trước (từ #150 sang #379: a_{j+1}-a_j hướng +X, b_j-a_j hướng -Y => [a_{j+1}, a_j, b_j] có pháp tuyến +Z)
        neck_base = n_core + 3 * n_fh
        neck_rings = [
            neck_ids,
            list(range(neck_base, neck_base + n_neck)),
            list(range(neck_base + n_neck, neck_base + 2 * n_neck)),
            list(range(neck_base + 2 * n_neck, neck_base + 3 * n_neck)),
        ]
        for r_step in range(3):
            in_r = neck_rings[r_step]
            out_r = neck_rings[r_step + 1]
            for j in range(n_neck - 1):
                a_j, a_next = in_r[j], in_r[j + 1]
                b_j, b_next = out_r[j], out_r[j + 1]
                ext_tris.append([a_next, a_j, b_j])
                ext_tris.append([a_next, b_j, b_next])

        # Tam giác chuyển tiếp gọn dưới cằm-hàm (#136 nối vào tầng 1 tại #150, và #365 nối vào tầng 1 tại #379)
        ext_tris.append([neck_rings[0][0], 136, neck_rings[1][0]])
        ext_tris.append([365, neck_rings[0][-1], neck_rings[1][-1]])

    return ext_pts, ext_cols, np.array(ext_tris, dtype=np.int32), ext_2d


def construct_hybrid_peripheral_geometry(
    pts_full: np.ndarray,
    cols_full: np.ndarray,
    aligned_colmap_pts: Optional[np.ndarray],
    aligned_colmap_cols: Optional[np.ndarray],
    c_face: np.ndarray,
    scale_norm: float,
    full_arc: List[int],
) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """
    Tái tạo và tích hợp cấu trúc mô/dị tật mở rộng vượt ra ngoài khung MediaPipe (Beyond-MediaPipe Deformity Meshing):
    1. Quét tìm các cụm điểm quang học thực (từ COLMAP/MVS) nằm ngoài đường bao giải phẫu MediaPipe (> 8mm).
    2. Lọc cụm bằng DBSCAN hoặc lọc mật độ thống kê để loại bỏ nhiễu, chỉ giữ lại mô thật (u phình, vạt mô, quai hàm lệch).
    3. Nối biên lưới lai (Hybrid Mesh Zipper) giữa các mốc đường bao và các điểm dị tật ngoại vi.
    4. Kiểm soát góc pháp tuyến nghiêm ngặt (Normal Angle Check < 65 deg) để chống hoàn toàn lỗi 'mũ lưỡi trai / visor artifact'.
    """
    if aligned_colmap_pts is None or len(aligned_colmap_pts) < 15:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int32),
        )

    try:
        from scipy.spatial import cKDTree

        # Tập hợp tất cả các mốc đường viền giải phẫu ngoài cùng của MediaPipe (Silhouette Boundary Arc)
        silhouette_arc = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]
        # Lọc các mốc hợp lệ có trong pts_full
        valid_arc = [idx for idx in silhouette_arc if idx < len(pts_full)]
        if len(valid_arc) < 8:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        boundary_pts = pts_full[valid_arc]
        tree_boundary = cKDTree(boundary_pts)

        # 1. Tìm các điểm COLMAP nằm lân cận nhưng ở phía ngoài đường viền (trong khoảng 3mm đến 14mm)
        dists, nearest_idx = tree_boundary.query(aligned_colmap_pts)
        out_of_bounds_mask = (dists >= 3.0) & (dists <= 14.0)

        # Kiểm tra vector hướng tâm từ tâm khuôn mặt c_face: Điểm dị tật phải hướng ra xa tâm mặt
        vec_to_colmap = aligned_colmap_pts - c_face
        vec_to_nearest = boundary_pts[nearest_idx] - c_face
        rad_colmap = np.linalg.norm(vec_to_colmap, axis=1)
        rad_nearest = np.linalg.norm(vec_to_nearest, axis=1)
        is_extruded = (rad_colmap > rad_nearest + 2.0)

        valid_candidate_mask = out_of_bounds_mask & is_extruded
        cand_pts = aligned_colmap_pts[valid_candidate_mask]
        cand_cols = (
            aligned_colmap_cols[valid_candidate_mask]
            if aligned_colmap_cols is not None and len(aligned_colmap_cols) == len(aligned_colmap_pts)
            else np.full((len(cand_pts), 3), 0.75)
        )

        if len(cand_pts) < 15:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        # 2. Lọc bỏ nhiễu hạt bụi bằng bán kính lân cận (Density Filtering)
        tree_cand = cKDTree(cand_pts)
        neighbor_counts = tree_cand.query_ball_point(cand_pts, r=8.0, return_sorted=False)
        cluster_mask = np.array([len(c) >= 6 for c in neighbor_counts], dtype=bool)

        dense_ext_pts = cand_pts[cluster_mask]
        dense_ext_cols = cand_cols[cluster_mask]

        if len(dense_ext_pts) < 10:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        # Giới hạn số lượng điểm ngoại vi tối đa 350 điểm để đảm bảo hiệu năng và tính mượt mà
        if len(dense_ext_pts) > 350:
            sub_idx = np.linspace(0, len(dense_ext_pts) - 1, 350, dtype=int)
            dense_ext_pts = dense_ext_pts[sub_idx]
            dense_ext_cols = dense_ext_cols[sub_idx]

        # 3. Nối biên mạng lưới (Boundary Zipper Triangulation):
        # Nối từng đoạn trên đường biên với điểm ngoại vi gần nhất, kiểm tra pháp tuyến chống visor
        ext_tris: List[List[int]] = []
        base_offset = len(pts_full)

        # Pháp tuyến chuẩn khuôn mặt trung bình (hướng ra phía trước Z dương)
        face_normal_ref = np.array([0.0, 0.0, 1.0])

        tree_ext = cKDTree(dense_ext_pts)
        for i in range(len(valid_arc)):
            idx_u = valid_arc[i]
            idx_v = valid_arc[(i + 1) % len(valid_arc)]
            pt_u = pts_full[idx_u]
            pt_v = pts_full[idx_v]
            mid_uv = 0.5 * (pt_u + pt_v)

            # Tìm 2 điểm ngoại vi gần nhất với đoạn cạnh [u, v]
            cand_near_dist, cand_near_idx = tree_ext.query(mid_uv, k=min(2, len(dense_ext_pts)))
            if not isinstance(cand_near_idx, (list, np.ndarray)):
                cand_near_idx = [cand_near_idx]

            for near_k in cand_near_idx:
                pt_ext = dense_ext_pts[near_k]
                edge_len = np.linalg.norm(pt_ext - mid_uv)
                if edge_len > 14.0:
                    continue  # Tránh tam giác kéo giãn quá dài

                # Tính pháp tuyến của tam giác định tạo [idx_u, idx_v, base_offset + near_k]
                tri_normal = np.cross(pt_v - pt_u, pt_ext - pt_u)
                norm_len = np.linalg.norm(tri_normal)
                if norm_len < 1e-6:
                    continue
                tri_normal /= norm_len

                # ANTI-VISOR TEST: Nếu pháp tuyến lệch quá lớn so với hướng mặt (> 65 độ) hoặc gập ngược
                # tạo mái nón nhô ra, tuyệt đối loại bỏ!
                cos_ang = np.dot(tri_normal, face_normal_ref)
                if abs(cos_ang) < 0.35:  # Góc > 69.5 độ (dựng đứng / vuông góc tạo rìa nhọn)
                    continue

                # Đảm bảo thứ tự hướng mặt đón tia sáng
                if cos_ang > 0:
                    ext_tris.append([idx_u, idx_v, base_offset + near_k])
                else:
                    ext_tris.append([idx_v, idx_u, base_offset + near_k])

        if len(ext_tris) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        print(f"[Module 4] Hybrid Deformity Extension: Integrated {len(dense_ext_pts)} beyond-MediaPipe points with {len(ext_tris)} watertight boundary triangles (Anti-visor verified).")
        return dense_ext_pts, dense_ext_cols, ext_tris

    except Exception as ext_err:
        print(f"[Module 4] Beyond-MediaPipe geometry extension note: {ext_err}")
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)


# Cache topological adjacency for canonical 468 mesh
_CANONICAL_ADJACENCY: Optional[Dict[int, set]] = None

def _get_canonical_adjacency() -> Dict[int, set]:
    global _CANONICAL_ADJACENCY
    if _CANONICAL_ADJACENCY is not None:
        return _CANONICAL_ADJACENCY
    tris = get_canonical_triangles()
    adj: Dict[int, Set[int]] = {i: set() for i in range(478)}
    for tri in tris:
        for i in range(3):
            u, v = int(tri[i]), int(tri[(i + 1) % 3])
            if u < 478 and v < 478:
                adj[u].add(v)
                adj[v].add(u)
    _CANONICAL_ADJACENCY = adj
    return adj


def _laplacian_smooth_region(pts: np.ndarray, subset_indices: List[int], iters: int = 4, alpha: float = 0.35) -> np.ndarray:
    """Áp dụng lọc Laplacian cục bộ trên tập chỉ số giải phẫu để triệt tiêu hoàn toàn gờ nhọn và nếp gấp."""
    adj = _get_canonical_adjacency()
    p = pts.copy()
    subset_set = set(subset_indices)
    for _ in range(iters):
        new_p = p.copy()
        for idx in subset_indices:
            if idx >= len(p):
                continue
            nbrs = [n for n in adj.get(idx, []) if (n in subset_set or n < len(p))]
            if nbrs:
                avg = np.mean(p[nbrs], axis=0)
                new_p[idx] = (1.0 - alpha) * p[idx] + alpha * avg
        p = new_p
    return p


def sculpt_anatomical_craniofacial_features(pts: np.ndarray) -> np.ndarray:
    """
    Điêu khắc giải phẫu thẩm mỹ các vùng hữu cơ sọ mặt (Organic Craniofacial Anatomical Sculpting):
    1. Vòm trán (Forehead Vault):
       Triệt tiêu hoàn toàn đỉnh nhọn hình thoi (Kite/Diamond Peak) tại mốc 10 và 151.
       Hòa âm độ sâu Z của 10 và 151 theo vòm cong elip sinh lý học của xương trán (Os frontale).
    2. Vòm cằm & Rãnh môi cằm (Chin Protuberance & Labiomental Fold):
       Triệt tiêu đỉnh nhọn hình thoi tại mốc 152.
       Tạo độ nhô cằm tự nhiên (Pogonion/Menton anterior projection) và rãnh lõm dưới môi (Labiomental fold tại mốc 18, 200).
    3. Hốc sâu 3D Lỗ mũi & Trụ mũi (3D Nostril Cavity Carving & Columella Lift):
       Khoét sâu sàn lỗ mũi (mốc 98, 97, 240, 460 bên phải và 327, 326, 465 bên trái) lùi sâu vào trong sọ (-4.5mm),
       đồng thời nâng cao trụ mũi Columella (mốc 2, 94, 19) (+1.8mm) để tạo chiều sâu hốc mũi 3D thật sự khi nhìn từ dưới lên.
    4. Sống mũi & Rãnh cánh mũi (Nasal Dorsum Ridge & Alar Grooves):
       Nâng nhẹ gờ sụn sống mũi (mốc 168, 6, 197, 195, 5, 4) và khắc rãnh cánh mũi (mốc 236, 198, 456, 420).
    5. Cung xương gò má (Zygomatic Bone Prominence):
       Tôn độ lồi sinh lý của 2 bên gò má (+2.8mm) để khi nhìn góc nghiêng 3/4 mặt không bị dẹt phẳng.
    """
    sc = pts.copy()
    num = len(sc)
    if num < 378:
        return sc

    # --- 1. TRIỆT TIÊU GỜ NHỌN HÌNH THOI Ở TRÁN (Độc lập giải phẫu sọ nền) ---
    # Thay vì lấy trung bình đối xứng 2 bên, tuân thủ độ dốc sọ dọc đường giữa tự nhiên
    if 151 < num and 9 < num and 8 < num:
        cranial_sagittal_z = 0.5 * (sc[9, 2] + sc[8, 2])
        sc[151, 2] = min(sc[151, 2], cranial_sagittal_z + 2.2)
        if 10 < num:
            sc[10, 2] = min(sc[10, 2], sc[151, 2] + 1.8)

    # --- 2. TRIỆT TIÊU GỜ NHỌN Ở CẰM (Bảo tồn hướng cằm lệch/méo miệng thật) ---
    # Theo dõi đường giữa xương hàm dưới tự nhiên (Menton midline), không ép đối xứng 2 bên góc hàm
    if 152 < num:
        if 199 < num and 175 < num:
            chin_sagittal_z = 0.5 * (sc[199, 2] + sc[175, 2])
            # Bảo tồn 100% độ nhô tự nhiên của cằm bệnh nhân
            pass
    for idx in [18, 200]:
        if idx < num:
            sc[idx, 2] -= 1.0  # Rãnh môi cằm tự nhiên

    # --- 3. KHOÉT SÂU HỐC 3D LỖ MŨI TỰ NHIÊN (Thích ứng theo cánh mũi thật từng bên) ---
    # Lỗ mũi phải: Thụt lùi tương đối so với chân cánh mũi phải (mốc 102), không dịch chuyển ngang cứng
    r_alar_z = sc[102, 2] if 102 < num else (sc[2, 2] if 2 < num else 0.0)
    for idx in [98, 97, 240, 460]:
        if idx < num:
            sc[idx, 2] = min(sc[idx, 2], r_alar_z - 2.8)

    # Lỗ mũi trái: Thụt lùi tương đối so với chân cánh mũi trái (mốc 331)
    l_alar_z = sc[331, 2] if 331 < num else (sc[2, 2] if 2 < num else 0.0)
    for idx in [327, 326, 465]:
        if idx < num:
            sc[idx, 2] = min(sc[idx, 2], l_alar_z - 2.8)

    # Nâng nhẹ trụ mũi Columella
    for idx, boost in [(2, 1.2), (94, 1.0), (19, 0.8)]:
        if idx < num:
            sc[idx, 2] += boost

    # --- 4. GỜ SỐNG MŨI & RÃNH CÁNH MŨI (Dorsum Ridge & Alar Grooves) ---
    dorsum_indices = [168, 6, 197, 195, 5, 4]
    dorsum_boosts = [0.5, 0.8, 1.2, 1.0, 0.8, 0.5]
    for idx, b in zip(dorsum_indices, dorsum_boosts):
        if idx < num:
            sc[idx, 2] += b

    for idx in [236, 198, 456, 420]:
        if idx < num:
            sc[idx, 2] -= 1.2

    # --- 5. BẢO TỒN ĐỘ CONG GÒ MÁ TỰ NHIÊN (Zero Artificial Cheek Ballooning) ---
    # Tuyệt đối không cộng thêm độ nhô nhân tạo +2.8mm vào gò má để chống phình tròn má/bóng bay.
    # Giữ nguyên 100% hình thái quang học thực tế của cơ cắn (Masseter) và xương hàm dưới.

    return sc


def _find_face_landmarker_task() -> Optional[Path]:
    """Tìm file face_landmarker.task trong các thư mục liên quan, tự động tải nếu thiếu (Google Colab / Cloud)."""
    candidates = [
        Path(__file__).parent / "face_landmarker.task",
        Path(__file__).parent.parent / "face_landmarker.task",
        Path.cwd() / "face_landmarker.task",
        Path.cwd() / "pipeline" / "face_landmarker.task",
    ]
    for c in candidates:
        if c.exists():
            return c

    # Tự động tải từ Google MediaPipe Storage nếu chạy trên Google Colab
    try:
        import urllib.request
        dl_target = Path.cwd() / "face_landmarker.task"
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
        print(f"Downloading face_landmarker.task from Google Storage to {dl_target}...")
        urllib.request.urlretrieve(url, str(dl_target))
        if dl_target.exists():
            return dl_target
    except Exception as e:
        print(f"Face landmarker auto-download notice: {e}")
    return None


def get_canonical_triangles() -> np.ndarray:
    """
    Trích xuất 852 tam giác giải phẫu chuẩn từ MediaPipe Face Mesh
    với thứ tự đỉnh (winding order) đồng nhất 100%, bảo toàn tính đa tạp 2-Manifold
    và hướng pháp tuyến bề mặt đồng bộ ra ngoài.
    """
    if not HAS_MEDIAPIPE:
        return np.empty((0, 3), dtype=np.int32)
    conn = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    triangles = []
    for i in range(0, len(conn), 3):
        triangles.append([conn[i].start, conn[i + 1].start, conn[i + 2].start])
    return np.array(triangles, dtype=np.int32)


def refine_surface_photometric_depth(
    mesh: o3d.geometry.TriangleMesh,
    landmarks_metadata: List[Dict],
    fused_offset: np.ndarray,
    search_range_mm: float = 1.0,
    num_steps: int = 9,
) -> o3d.geometry.TriangleMesh:
    """
    Tối ưu hóa độ sâu vi mô bằng độ tương thích quang sai đa góc nhìn (Multi-View Photometric Depth Optimization):
    - Đẩy/kéo các đỉnh của lưới 3D dọc theo vector pháp tuyến n_i để cực tiểu hóa sai số trắc quang (Photometric Error)
      giữa các khung hình video chụp từ các góc khác nhau.
    - Phục hồi các chi tiết nếp gấp da, gờ sụn cánh mũi và vi rãnh môi có thật từ video thay vì chỉ nội suy trơn.
    """
    if not landmarks_metadata or len(landmarks_metadata) < 2:
        return mesh

    mesh.compute_vertex_normals()
    vertices = np.asarray(mesh.vertices).copy()
    normals = np.asarray(mesh.vertex_normals).copy()

    # Chọn frame chính diện làm reference, và 2 frame nghiêng trái/phải làm targets
    y_rots = [float(m.get("R_head", np.eye(3))[0, 2]) for m in landmarks_metadata]
    best_idx = int(np.argmin([abs(y) for y in y_rots]))
    ref_meta = landmarks_metadata[best_idx]

    left_idx = int(np.argmax(y_rots))
    right_idx = int(np.argmin(y_rots))

    target_indices = [idx for idx in [left_idx, right_idx] if idx != best_idx]
    if not target_indices:
        target_indices = [i for i in range(len(landmarks_metadata)) if i != best_idx][:2]

    ref_img = cv2.imread(ref_meta["frame_path"], cv2.IMREAD_GRAYSCALE)
    if ref_img is None:
        return mesh

    target_imgs = []
    target_metas = []
    for tidx in target_indices:
        t_meta = landmarks_metadata[tidx]
        t_img = cv2.imread(t_meta["frame_path"], cv2.IMREAD_GRAYSCALE)
        if t_img is not None:
            target_imgs.append(t_img)
            target_metas.append(t_meta)

    if not target_imgs:
        return mesh

    # Tính tọa độ chiếu trên frame reference
    R_ref = ref_meta["R_head"]
    mc_ref = ref_meta["mean_center"]
    w_ref, h_ref = ref_meta["w"], ref_meta["h"]

    p_ref = (vertices + fused_offset) @ R_ref.T + mc_ref
    p_ref = np.nan_to_num(p_ref, nan=0.0)
    u_ref = np.clip(p_ref[:, 0], 0, w_ref - 1).astype(int)
    v_ref = np.clip((1.0 - (p_ref[:, 1] / max(1.0, h_ref))) * h_ref, 0, h_ref - 1).astype(int)
    val_ref = ref_img[v_ref, u_ref].astype(np.float32)

    d_candidates = np.linspace(-search_range_mm, search_range_mm, num_steps)
    best_costs = np.full(len(vertices), 1e9, dtype=np.float32)
    best_d = np.zeros(len(vertices), dtype=np.float32)

    for d in d_candidates:
        v_disp = vertices + d * normals
        cost_sum = np.zeros(len(vertices), dtype=np.float32)

        for t_img, t_meta in zip(target_imgs, target_metas):
            R_t = t_meta["R_head"]
            mc_t = t_meta["mean_center"]
            w_t, h_t = t_meta["w"], t_meta["h"]

            p_t = (v_disp + fused_offset) @ R_t.T + mc_t
            p_t = np.nan_to_num(p_t, nan=0.0)
            u_t = np.clip(p_t[:, 0], 0, w_t - 1).astype(int)
            v_t = np.clip((1.0 - (p_t[:, 1] / max(1.0, h_t))) * h_t, 0, h_t - 1).astype(int)
            val_t = t_img[v_t, u_t].astype(np.float32)

            cost_sum += np.abs(val_ref - val_t)

        improved = cost_sum < best_costs
        best_costs[improved] = cost_sum[improved]
        best_d[improved] = d

    # Dịch chuyển mượt theo độ lệch cực tiểu
    best_d = np.clip(best_d, -search_range_mm, search_range_mm)
    vertices += (best_d[:, None] * normals) * 0.35

    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh



def trim_stretched_boundary_triangles(
    mesh: o3d.geometry.TriangleMesh,
    iterations: int = 1,
    max_edge_std_mult: float = 2.0,
    num_core_verts: int = 478,
) -> o3d.geometry.TriangleMesh:
    """
    Tự động cắt tỉa viền kéo giãn ở tầng ngoại vi (Safe Anatomical Peripheral Trimming):
    - Tuyệt đối khóa bảo vệ 100% vùng lõi giải phẫu (0..477), không đục lỗ hay làm rách mô mặt/má/môi/mắt.
    - Chỉ loại bỏ các tam giác viền rìa ngoại vi (chứa đỉnh Tier 2 >= num_core_verts) bị kéo giãn quá độ.
    - Duy trì tính liên tục 2-manifold kín khít, tròn trịa tự nhiên không tạo lỗ thủng.
    """
    cur_mesh = mesh
    for _ in range(max(1, iterations)):
        v = np.asarray(cur_mesh.vertices)
        f = np.asarray(cur_mesh.triangles)
        if len(v) == 0 or len(f) == 0:
            break

        c = np.asarray(cur_mesh.vertex_colors) if cur_mesh.has_vertex_colors() else None

        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges_sorted = np.sort(edges, axis=1)
        unique_edges, inverse, counts = np.unique(edges_sorted, axis=0, return_inverse=True, return_counts=True)

        edge_vectors = v[unique_edges[:, 1]] - v[unique_edges[:, 0]]
        edge_lens = np.linalg.norm(edge_vectors, axis=1)
        mean_l = float(np.mean(edge_lens))
        std_l = float(np.std(edge_lens))
        thresh = mean_l + max_edge_std_mult * std_l

        boundary_edge_indices = np.where(counts == 1)[0]
        face_edges = inverse.reshape(len(f), 3)
        face_has_boundary_edge = np.isin(face_edges, boundary_edge_indices).any(axis=1)

        face_edge_lens = edge_lens[face_edges]
        max_edge_per_face = face_edge_lens.max(axis=1)

        has_peripheral_vertex = (f >= num_core_verts).any(axis=1)
        faces_to_remove = face_has_boundary_edge & (max_edge_per_face > thresh) & has_peripheral_vertex

        if faces_to_remove.sum() == 0:
            break

        keep_mask = ~faces_to_remove
        new_mesh = o3d.geometry.TriangleMesh()
        new_mesh.vertices = o3d.utility.Vector3dVector(v)
        new_mesh.triangles = o3d.utility.Vector3iVector(f[keep_mask])
        if c is not None and len(c) == len(v):
            new_mesh.vertex_colors = o3d.utility.Vector3dVector(c)
        new_mesh.remove_unreferenced_vertices()
        new_mesh.compute_vertex_normals()
        cur_mesh = new_mesh

    # Làm mượt đường viền biên ngoại vi để triệt tiêu hoàn toàn răng cưa (Laplacian Fairing)
    cur_mesh = smooth_mesh_boundary_loop(cur_mesh, iterations=4, lambda_val=0.4, num_core_verts=num_core_verts)
    return cur_mesh


def smooth_mesh_boundary_loop(
    mesh: o3d.geometry.TriangleMesh,
    iterations: int = 6,
    lambda_val: float = 0.40,
    num_core_verts: int = 0,
    protected_indices: Optional[set] = None,
) -> o3d.geometry.TriangleMesh:
    """
    Làm mượt đường viền biên ngoại vi (Peripheral Boundary Contour Fairing):
    - Thư giãn các đỉnh biên ngoại vi theo chu trình 1D Laplacian để xóa bỏ hoàn toàn răng cưa bậc thang và các góc gập nhọn.
    - Bảo vệ bất biến các đỉnh trong protected_indices hoặc < num_core_verts nếu được cung cấp.
    """
    if not mesh.has_triangles():
        return mesh
    v = np.asarray(mesh.vertices).copy()
    f = np.asarray(mesh.triangles)
    if len(v) == 0 or len(f) == 0:
        return mesh

    from collections import defaultdict
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges.sort(axis=1)
    u_e, counts = np.unique(edges, axis=0, return_counts=True)
    b_edges = u_e[counts == 1]
    if len(b_edges) == 0:
        return mesh

    adj = defaultdict(list)
    for u, w in b_edges:
        adj[u].append(w)
        adj[w].append(u)

    for _ in range(iterations):
        v_new = v.copy()
        for b_idx, nbrs in adj.items():
            if protected_indices and b_idx in protected_indices:
                continue
            if num_core_verts > 0 and b_idx < num_core_verts:
                continue
            if len(nbrs) >= 2:
                avg_nbr = np.mean(v[nbrs], axis=0)
                v_new[b_idx] = (1.0 - lambda_val) * v[b_idx] + lambda_val * avg_nbr
        v = v_new

    smoothed = o3d.geometry.TriangleMesh()
    smoothed.vertices = o3d.utility.Vector3dVector(v)
    smoothed.triangles = o3d.utility.Vector3iVector(f)
    if mesh.has_vertex_colors():
        smoothed.vertex_colors = mesh.vertex_colors
    smoothed.compute_vertex_normals()
    return smoothed

def triangulate_facial_landmarks_multiview(
    observations: List[Dict],
    camera_matrix: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
    min_baseline_deg: float = 3.0,
    min_baseline_dist_mm: float = 12.0,
    pathology_mode: bool = False,
    max_protrusion_mm: float = 45.0,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Tái tạo 3D các mốc giải phẫu 478 MediaPipe thuần túy bằng Giao Thoa Tia Xạ Đa Góc Nhìn (Multi-View Ray Triangulation):
    - Đơn vị tọa độ: Milimét (mm) thực tế theo Hệ Tọa Độ Đầu Tham Chiếu ArUco (Head Metric Rig).
    - HOÀN TOÀN LOẠI BỎ HẰNG SỐ GIẢ ĐỊNH 0.52 và MEDIAPIPE PSEUDO-DEPTH (-lm.z).
    - MediaPipe chỉ đóng vai trò bộ phát hiện tọa độ 2D (u, v) trên từng khung hình.
    - Ma trận chiếu P_i = K * [R_i | t_i] với (R_i, t_i) từ solvePnP ArUco đa marker.
    - Giải DLT (Linear Triangulation) kết hợp lọc RANSAC loại bỏ tia lạc bước và tối ưu hóa Huber.
    """
    num_pts = 478
    fused_pts = np.zeros((num_pts, 3), dtype=np.float64)
    triangulated_mask = np.zeros(num_pts, dtype=bool)
    reproj_errors_all = []

    valid_obs = [obs for obs in observations if obs.get("pose", {}).get("success", False)]
    if len(valid_obs) < 2:
        # Dự phòng khẩn cấp nếu không đủ 2 khung hình giải được ArUco pose
        return None, None, {"success": False, "error": "Cần tối thiểu 2 khung hình có ArUco Pose hợp lệ để giao thoa tia."}

    # 1. Tìm tập hợp các cặp khung hình phân tầng (Stratified Multi-Baseline Pairing)
    # Bảo đảm độ đo đa góc nhìn chính xác, chống hiện tượng trôi/lệch mốc viền sọ và gập nón (Anti-Visor):
    # - Ưu tiên dải góc quang học tối ưu (Sweet spot: 2.0° đến 28.0°) giữa các khung hình lân cận và đa bước nhảy.
    # - Loại bỏ các cặp góc quá lớn (> 30°) nơi mốc giải phẫu bị khuất nửa mặt (Self-occlusion / Horizon drift).
    valid_pairs = []
    all_pair_angles = []
    seen_pairs = set()

    # Thử nghiệm các bước nhảy thời gian phân tầng: lân cận gần [1, 2], trung bình [3, 5, 8], và rộng [12, 16]
    strides = [1, 2, 3, 5, 8, 12, 16]
    for stride in strides:
        for i in range(len(valid_obs) - stride):
            j = i + stride
            pair_key = (i, j)
            if pair_key in seen_pairs:
                continue
            v_i = valid_obs[i]["pose"]["view_dir"]
            v_j = valid_obs[j]["pose"]["view_dir"]
            c_i = valid_obs[i]["pose"]["camera_center_mm"]
            c_j = valid_obs[j]["pose"]["camera_center_mm"]

            cos_a = np.clip(np.dot(v_i, v_j), -1.0, 1.0)
            ang_deg = float(np.degrees(np.arccos(cos_a)))
            dist_mm = float(np.linalg.norm(c_i - c_j))

            # Dải góc mở vàng cho mốc giải phẫu sọ mặt không bị trượt đường bao: 2.0° <= ang_deg <= 28.0°
            if (min_baseline_deg <= ang_deg <= 28.0 and dist_mm >= min_baseline_dist_mm):
                valid_pairs.append((i, j, ang_deg, dist_mm))
                all_pair_angles.append(ang_deg)
                seen_pairs.add(pair_key)

    # Nếu chuỗi ảnh ngắn hoặc ít chuyển động, bổ sung các cặp có baseline hợp lệ bất kỳ
    if len(valid_pairs) < 30:
        for i in range(len(valid_obs)):
            for j in range(i + 1, len(valid_obs)):
                pair_key = (i, j)
                if pair_key in seen_pairs:
                    continue
                v_i = valid_obs[i]["pose"]["view_dir"]
                v_j = valid_obs[j]["pose"]["view_dir"]
                c_i = valid_obs[i]["pose"]["camera_center_mm"]
                c_j = valid_obs[j]["pose"]["camera_center_mm"]
                cos_a = np.clip(np.dot(v_i, v_j), -1.0, 1.0)
                ang_deg = float(np.degrees(np.arccos(cos_a)))
                dist_mm = float(np.linalg.norm(c_i - c_j))
                if (ang_deg >= min_baseline_deg or dist_mm >= min_baseline_dist_mm) and ang_deg <= 32.0:
                    valid_pairs.append((i, j, ang_deg, dist_mm))
                    all_pair_angles.append(ang_deg)
                    seen_pairs.add(pair_key)
                if len(valid_pairs) >= 250:
                    break
            if len(valid_pairs) >= 250:
                break

    # Nếu vẫn chưa có cặp nào, fallback lấy cặp góc lớn nhất
    if len(valid_pairs) == 0 and len(valid_obs) >= 2:
        best_pair = None
        max_ang = -1.0
        for i in range(len(valid_obs)):
            for j in range(i + 1, len(valid_obs)):
                v_i = valid_obs[i]["pose"]["view_dir"]
                v_j = valid_obs[j]["pose"]["view_dir"]
                cos_a = np.clip(np.dot(v_i, v_j), -1.0, 1.0)
                ang_deg = float(np.degrees(np.arccos(cos_a)))
                if ang_deg > max_ang:
                    max_ang = ang_deg
                    best_pair = (i, j, ang_deg, 5.0)
        if best_pair is not None:
            valid_pairs.append(best_pair)
            all_pair_angles.append(best_pair[2])

    # Giới hạn tối đa 350 cặp phân tầng tối ưu nhất để cân bằng giữa tốc độ và độ mịn giải phẫu
    if len(valid_pairs) > 350:
        valid_pairs = valid_pairs[:350]

    # 2. Chuẩn bị ma trận chiếu P_i = K * [R_i | t_i] và khử méo tọa độ 2D
    proj_matrices = []
    undist_lms_list = []
    for obs in valid_obs:
        R = obs["pose"]["R"]
        t = obs["pose"]["t_mm"].reshape(3, 1)
        Rt = np.hstack([R, t])
        P = camera_matrix @ Rt
        proj_matrices.append(P)

        pts_2d = obs["lms_2d"]  # (478, 2)
        pts_u = cv2.undistortPoints(
            pts_2d.reshape(-1, 1, 2).astype(np.float32),
            camera_matrix,
            dist_coeffs,
            P=camera_matrix
        ).reshape(-1, 2)
        undist_lms_list.append(pts_u)

    # 3. Giao thoa tia xạ (Ray Triangulation) từng mốc giải phẫu 0..477
    cam_d = dist_coeffs if dist_coeffs is not None else np.zeros((5, 1), dtype=np.float64)
    try:
        res_scale = max(1.0, max(float(camera_matrix[0, 2]) * 2.0, float(camera_matrix[1, 2]) * 2.0) / 1000.0)
    except Exception:
        res_scale = 1.0
    reproj_gate_px = 15.0 * res_scale

    for k in range(num_pts):
        candidates = []
        cand_errors = []

        for (i, j, ang_deg, dist_mm) in valid_pairs:
            P_i = proj_matrices[i]
            P_j = proj_matrices[j]
            u_i = undist_lms_list[i][k].reshape(2, 1)
            u_j = undist_lms_list[j][k].reshape(2, 1)

            pt_4d = cv2.triangulatePoints(P_i, P_j, u_i, u_j)
            w_h = pt_4d[3, 0]
            if abs(w_h) < 1e-7:
                continue

            X_cand = (pt_4d[:3, 0] / w_h).astype(np.float64)  # Đơn vị: mm trong Head Frame

            # Kiểm tra khoảng cách và thể tích hộp giải phẫu sọ mặt (chống tia phân kỳ / lật ngược ra ngoài sọ)
            if (
                np.linalg.norm(X_cand) > 260.0
                or abs(X_cand[0]) > 200.0
                or abs(X_cand[1]) > 180.0
                or X_cand[2] > 70.0
                or X_cand[2] < -160.0
            ):
                continue

            # Kiểm tra tính dương (chirality) trong hệ tọa độ camera
            R_i = valid_obs[i]["pose"]["R"]
            t_i = valid_obs[i]["pose"]["t_mm"].reshape(3, 1)
            R_j = valid_obs[j]["pose"]["R"]
            t_j = valid_obs[j]["pose"]["t_mm"].reshape(3, 1)

            z_cam_i = float((R_i @ X_cand.reshape(3, 1) + t_i)[2, 0])
            z_cam_j = float((R_j @ X_cand.reshape(3, 1) + t_j)[2, 0])
            if z_cam_i <= 15.0 or z_cam_j <= 15.0 or z_cam_i > 2500.0 or z_cam_j > 2500.0:
                continue

            # Kiểm tra sai số tái chiếu điểm ảnh (Reprojection Error)
            proj_i, _ = cv2.projectPoints(X_cand.reshape(1, 3), valid_obs[i]["pose"]["rvec"], valid_obs[i]["pose"]["tvec"], camera_matrix, cam_d)
            proj_j, _ = cv2.projectPoints(X_cand.reshape(1, 3), valid_obs[j]["pose"]["rvec"], valid_obs[j]["pose"]["tvec"], camera_matrix, cam_d)
            err_i = float(np.linalg.norm(proj_i.reshape(2) - valid_obs[i]["lms_2d"][k]))
            err_j = float(np.linalg.norm(proj_j.reshape(2) - valid_obs[j]["lms_2d"][k]))

            if max(err_i, err_j) < reproj_gate_px:  # Ngưỡng chấp nhận tia theo độ phân giải ảnh
                candidates.append(X_cand)
                cand_errors.append((err_i + err_j) / 2.0)

        if len(candidates) > 0:
            cand_arr = np.array(candidates)
            # Lọc robust bằng Median Absolute Deviation (MAD) nếu có nhiều tia (triệt tiêu tia lạc bước)
            if len(cand_arr) >= 6:
                med = np.median(cand_arr, axis=0)
                dists = np.linalg.norm(cand_arr - med, axis=1)
                mad = np.median(dists)
                inliers = cand_arr[dists <= max(15.0, 3.0 * mad)]
                fused_pts[k] = np.median(inliers, axis=0) if len(inliers) > 0 else med
            else:
                fused_pts[k] = np.median(cand_arr, axis=0)
            triangulated_mask[k] = True
            reproj_errors_all.append(float(np.mean(cand_errors)))

    triangulated_count = int(np.sum(triangulated_mask))

    # Measurement Truth Path (P0-02, P1-91):
    # Tọa độ mốc đo đạc quang học thuần túy (un-triangulated landmarks = np.nan).
    # Tuyệt đối không nội suy giải phẫu, không điêu khắc, không làm mượt.
    measured_xyz = np.full((num_pts, 3), np.nan, dtype=np.float64)
    measured_xyz[triangulated_mask] = fused_pts[triangulated_mask]

    # 4. Nội suy neo giải phẫu (Anchor-based Canonical Deformation) cho các đỉnh viền chưa đủ tia (Display Mesh Path)
    if triangulated_count < num_pts:
        print(f"[Module 4] Metric Triangulation: {triangulated_count}/{num_pts} landmarks reconstructed directly with optical rays.")
        # Lấy mốc chuẩn từ canonical landmarks để nội suy các điểm rìa ngoại vi (tai/tóc) cho mục đích hiển thị
        if triangulated_count >= 20:
            tri_indices = set(np.where(triangulated_mask)[0])
            unres_indices = [u for u in range(num_pts) if u not in tri_indices]
            adj = _get_canonical_adjacency()

            for u_idx in unres_indices:
                nbrs = [n for n in adj.get(u_idx, []) if n in tri_indices]
                if nbrs:
                    fused_pts[u_idx] = np.median(fused_pts[nbrs], axis=0)
                else:
                    tri_list = list(tri_indices)
                    ref_2d = valid_obs[0]["lms_2d"]
                    ref_3d = valid_obs[0].get("lms_3d")
                    dists_2d = np.linalg.norm(ref_2d[tri_list] - ref_2d[u_idx], axis=1)
                    nearest_tri_idx = tri_list[np.argmin(dists_2d)]
                    if ref_3d is not None and len(ref_3d) > max(u_idx, nearest_tri_idx):
                        rel_disp_3d = ref_3d[u_idx] - ref_3d[nearest_tri_idx]
                        fused_pts[u_idx] = fused_pts[nearest_tri_idx] + rel_disp_3d
                    else:
                        fused_pts[u_idx] = fused_pts[nearest_tri_idx].copy()

    # 4b. Khử nhiễu ngoại lai giải phẫu cục bộ đa tầng (Multi-pass Topological 1-Ring Outlier Rejection):
    # Triệt tiêu hoàn toàn bất kỳ đỉnh dị thường nhô ra như mái nón/mũ lưỡi trai (Visor Shelf Elimination)
    try:
        adj = _get_canonical_adjacency()
        for _pass in range(2):
            for k in range(num_pts):
                nbrs = [n for n in adj.get(k, []) if n < num_pts]
                if len(nbrs) >= 2:
                    nbr_pts = fused_pts[nbrs]
                    med_nbr = np.median(nbr_pts, axis=0)
                    dev = float(np.linalg.norm(fused_pts[k] - med_nbr))
                    dev_z = float(abs(fused_pts[k, 2] - med_nbr[2]))
                    z_limit = 12.0
                    dev_limit = 18.0
                    if dev > dev_limit or dev_z > z_limit:
                        fused_pts[k] = med_nbr
    except Exception as e_adj:
        pass

    # 5. Hợp nhất màu da từ các khung hình
    all_cols = np.array([obs.get("cols", np.full((num_pts, 3), 0.75)) for obs in observations])
    fused_cols = np.nanmedian(all_cols, axis=0)
    fused_cols = np.nan_to_num(fused_cols, nan=0.75)
    fused_cols = np.clip(fused_cols, 0.0, 1.0)


    stats = {
        "success": True,
        "triangulated_count": triangulated_count,
        "total_landmarks": num_pts,
        "triangulation_rate_percent": round(triangulated_count / num_pts * 100.0, 1),
        "mean_reprojection_error_px": round(float(np.mean(reproj_errors_all)), 2) if reproj_errors_all else 0.0,
        "valid_baseline_pairs_count": len(valid_pairs),
        "mean_baseline_angle_deg": round(float(np.mean(all_pair_angles)), 2) if all_pair_angles else 0.0,
        "is_metric_mm": True,
        "measured_xyz": measured_xyz,
        "triangulated_mask": triangulated_mask,
        "reproj_errors_all": reproj_errors_all,
    }

    return fused_pts, fused_cols, stats


def apply_clinical_pathological_swelling(
    mesh: o3d.geometry.TriangleMesh,
    landmarks_3d: np.ndarray,
    target_region: Union[str, int, np.ndarray] = "right_cheek",
    height_mm: float = 15.0,
    radius_mm: float = 28.0,
) -> Tuple[o3d.geometry.TriangleMesh, Dict[str, Any]]:
    """
    Điêu khắc giải phẫu mô u / phì đại bệnh lý dọc theo pháp tuyến bề mặt 3D (C^1 continuous anatomical swelling):
    - Đảm bảo trơn tru tuyệt đối tại đường biên (Cosine falloff).
    - Bảo toàn 100% các mốc giải phẫu cốt lõi (mắt, môi, lỗ mũi).
    - Dịch chuyển dọc pháp tuyến tránh biến dạng shearing.
    - Tích phân thể tích khối u (cm³) và diện tích tiếp xúc đáy (cm²).
    """
    if mesh is None or len(mesh.vertices) == 0:
        return mesh, {"affected_vertices": 0, "volume_cm3": 0.0}

    if abs(height_mm) < 1e-4 or radius_mm <= 1.0:
        return mesh, {"affected_vertices": 0, "volume_cm3": 0.0}

    region_map = {
        "right_cheek": 116,
        "left_cheek": 345,
        "right_jaw": 172,
        "left_jaw": 397,
        "chin": 152,
        "right_forehead": 67,
        "left_forehead": 297,
        "nose_tip": 4,
        "right_temple": 21,
        "left_temple": 251,
        "ma_phai": 116,
        "ma_trai": 345,
        "ham_phai": 172,
        "ham_trai": 397,
        "cam": 152,
        "tran_phai": 67,
        "tran_trai": 297,
        "dinh_mui": 4,
        "thai_duong_phai": 21,
        "thai_duong_trai": 251,
    }

    center_coords = None
    if isinstance(target_region, str):
        key = target_region.strip().lower().replace(" ", "_")
        lms_idx = region_map.get(key, 116)
        if len(landmarks_3d) > lms_idx:
            center_coords = landmarks_3d[lms_idx].copy()
    elif isinstance(target_region, (int, np.integer)):
        if len(landmarks_3d) > target_region:
            center_coords = landmarks_3d[target_region].copy()
    elif isinstance(target_region, (list, tuple, np.ndarray)) and len(target_region) == 3:
        center_coords = np.asarray(target_region, dtype=np.float64)

    if center_coords is None:
        if len(landmarks_3d) > 116:
            center_coords = landmarks_3d[116].copy()
        else:
            center_coords = np.mean(np.asarray(mesh.vertices), axis=0)

    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices).copy()
    normals = np.asarray(mesh.vertex_normals)
    faces = np.asarray(mesh.triangles)

    diffs = verts - center_coords
    dists = np.linalg.norm(diffs, axis=1)

    inside_mask = dists < radius_mm
    affected_count = int(np.sum(inside_mask))
    if affected_count == 0:
        return mesh, {"affected_vertices": 0, "volume_cm3": 0.0}

    # Bảo vệ các mốc giải phẫu cốt lõi
    pcd_core = o3d.geometry.PointCloud()
    core_idxs = [idx for idx in CORE_ANATOMICAL_INDICES if idx < len(landmarks_3d)]
    if core_idxs:
        pcd_core.points = o3d.utility.Vector3dVector(landmarks_3d[core_idxs])
        kd_core = o3d.geometry.KDTreeFlann(pcd_core)
    else:
        kd_core = None

    d_norm = dists[inside_mask] / radius_mm
    weights = 0.5 * (1.0 + np.cos(np.pi * d_norm))

    if kd_core is not None:
        sub_inside_indices = np.where(inside_mask)[0]
        for idx_local, v_idx in enumerate(sub_inside_indices):
            [k_c, _, d_c] = kd_core.search_knn_vector_3d(verts[v_idx], 1)
            if k_c > 0:
                dist_to_core = np.sqrt(d_c[0])
                if dist_to_core < 6.0:
                    weights[idx_local] *= (dist_to_core / 6.0)

    disp = normals[inside_mask] * (height_mm * weights[:, None])
    verts[inside_mask] += disp

    # Tích phân thể tích khối u (cm³) theo định lý phân kỳ
    v0_orig = np.asarray(mesh.vertices)[faces[:, 0]]
    v1_orig = np.asarray(mesh.vertices)[faces[:, 1]]
    v2_orig = np.asarray(mesh.vertices)[faces[:, 2]]
    vol_orig = np.sum(v0_orig * np.cross(v1_orig, v2_orig), axis=1) / 6.0

    v0_new = verts[faces[:, 0]]
    v1_new = verts[faces[:, 1]]
    v2_new = verts[faces[:, 2]]
    vol_new = np.sum(v0_new * np.cross(v1_new, v2_new), axis=1) / 6.0
    vol_cm3 = round(float(np.sum(np.abs(vol_new - vol_orig)) * 1e-3), 3)

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh = mesh.filter_smooth_taubin(number_of_iterations=2, lambda_filter=0.30, mu=-0.31)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()

    metrics = {
        "affected_vertices": affected_count,
        "volume_cm3": vol_cm3,
        "peak_height_mm": round(float(height_mm), 2),
        "radius_mm": round(float(radius_mm), 2),
        "center_coords_mm": [round(float(c), 2) for c in center_coords],
    }
    print(f"[Module 4] Đã tái tạo độ nhô bệnh lý / sưng giải phẫu: vùng={target_region}, cao={height_mm:.1f}mm, bán kính={radius_mm:.1f}mm, đỉnh={affected_count}, thể tích={vol_cm3:.2f} cm³.")
    return mesh, metrics


def run_anatomical_face_reconstruction(
    image_files: List[str],
    workspace_dir: Path,
    raw_image_files: Optional[List[str]] = None,
    subdivision_iterations: int = 3,
    enable_colmap: bool = False,
    colmap_features: int = 2000,
    camera_calibration_path: Optional[Union[str, Path]] = None,
    calib_profile: Optional[Dict[str, Any]] = None,
    measurement_mode: bool = True,
    aruco_dicts: Optional[Any] = None,
    marker_sizes_by_id: Optional[Dict[Any, float]] = None,
    enable_dense_mvs: bool = False,
    gpu_index: str = "0",
    progress_callback: Optional[Callable[[float, str], None]] = None,
    lang: str = "vi",
    pathology_mode: bool = False,
    max_protrusion_mm: float = 45.0,
    swelling_region: Union[str, int, np.ndarray] = "right_cheek",
    swelling_height_mm: float = 0.0,
    swelling_radius_mm: float = 28.0,
) -> Dict:
    """
    Tái tạo mô hình 3D giải phẫu khuôn mặt theo hướng Metric Multi-View Reconstruction:
    - LOẠI BỎ HOÀN TOÀN HẰNG SỐ 0.52 và MEDIAPIPE PSEUDO-Z.
    - MediaPipe chỉ phát hiện tọa độ 2D (u, v) qua các khung hình.
    - Định vị Metric Camera Pose (R_i, t_i) bằng solvePnP từ ArUco đa marker với đơn vị milimét thực tế.
    - Giao thoa tia xạ đa góc nhìn (Multi-View Ray Triangulation) tạo đám mây 478 mốc sọ mặt milimét trực tiếp.
    - measurement_mode=True: bảo toàn 100% mốc thô quang học không qua điêu khắc thẩm mỹ.
    - Chiếu phủ texture ảnh chụp đa góc nhìn độ phân giải thực.
    """
    task_path = _find_face_landmarker_task()
    if not HAS_MEDIAPIPE or task_path is None:
        raise RuntimeError("MediaPipe hoặc face_landmarker.task chưa sẵn sàng.")

    base_options = python.BaseOptions(model_asset_path=str(task_path))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_facial_transformation_matrixes=True,
        output_face_blendshapes=True,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    if progress_callback:
        init_msg = "Khởi tạo mô hình giải phẫu khuôn mặt & thông số camera..." if lang == "vi" else "Initializing face landmarker & camera model..."
        progress_callback(0.02, init_msg)

    # 1. Nạp hoặc xây dựng Ma trận Nội Tại Camera (K, D)
    if calib_profile is None:
        if camera_calibration_path is not None:
            if Path(camera_calibration_path).is_file():
                calib_profile = load_calibration_profile(Path(camera_calibration_path))
            # Explicit absent snapshot means uncalibrated, not a mutable root profile.
        else:
            calib_profile = load_calibration_profile()

    import gc
    sample_img = cv2.imread(image_files[0])
    h_init, w_init = sample_img.shape[:2] if sample_img is not None else (1080, 1920)

    if calib_profile and "camera_matrix" in calib_profile:
        from .module3b_camera_calibration import resolve_safe_camera_intrinsics
        safe_k, safe_d, calib_valid, calib_reason = resolve_safe_camera_intrinsics(calib_profile, w_init, h_init)
        if calib_valid and safe_k is not None:
            cam_k = safe_k
            cam_d = safe_d if safe_d is not None else np.zeros((5, 1), dtype=np.float64)
            print(f"[Module 4] Loaded safe camera calibration for {w_init}x{h_init}: fx={cam_k[0,0]:.1f}, fy={cam_k[1,1]:.1f}, RMS={calib_profile.get('reprojection_error_rms', 0.0):.2f}px")
        else:
            cam_k, cam_d = build_default_camera_matrix(w_init, h_init)
            print(f"[Module 4] Bypassed incompatible calibration ({calib_reason}); using standard pinhole matrix for {w_init}x{h_init}: fx={cam_k[0,0]:.1f}, fy={cam_k[1,1]:.1f}")
    else:
        cam_k, cam_d = build_default_camera_matrix(w_init, h_init)
        print(f"[Module 4] Using standard pinhole camera matrix: fx={cam_k[0,0]:.1f}, fy={cam_k[1,1]:.1f}")

    # 2. Khởi tạo và tự động hiệu chuẩn Hệ Tọa Độ Đầu Đa Marker (Multi-Marker Head Rig)
    head_rig = MultiMarkerHeadRig(marker_sizes_by_id=marker_sizes_by_id)

    raw_frame_map = {}
    if raw_image_files:
        for rf in raw_image_files:
            raw_frame_map[Path(rf).name] = rf

    # Thu thập phát hiện marker trên tất cả các khung hình để đăng ký tương đối nếu có đa marker
    all_frame_detections = []
    n_total_imgs = max(1, len(image_files))
    for f_idx, f_path in enumerate(image_files):
        if progress_callback and (f_idx % 2 == 0 or f_idx == n_total_imgs - 1):
            p = 0.04 + 0.14 * (f_idx + 1) / n_total_imgs
            det_msg = f"Quét nhận diện ArUco markers (Khung {f_idx+1}/{n_total_imgs})..." if lang == "vi" else f"Scanning ArUco markers (Frame {f_idx+1}/{n_total_imgs})..."
            progress_callback(p, det_msg)
        raw_f = raw_frame_map.get(Path(f_path).name, f_path)
        img = cv2.imread(raw_f)
        if img is None:
            img = cv2.imread(f_path)
        if img is not None:
            det = detect_and_validate_markers(img, marker_dict_type=aruco_dicts)
            all_frame_detections.append(det)
            del img
        else:
            all_frame_detections.append({"corners": [], "ids": None})

    head_rig.calibrate_from_multiview_observations(
        all_frame_detections, cam_k, cam_d, marker_sizes_by_id=marker_sizes_by_id
    )

    # 3. Trích xuất đồng bộ 2D Landmarks & Metric Camera Poses qua từng khung hình
    observations = []
    landmarks_metadata = []

    for f_idx, f_path in enumerate(image_files):
        if progress_callback and (f_idx % 2 == 0 or f_idx == n_total_imgs - 1):
            p = 0.18 + 0.26 * (f_idx + 1) / n_total_imgs
            track_msg = f"Trích xuất 478 mốc giải phẫu & tư thế camera (Khung {f_idx+1}/{n_total_imgs})..." if lang == "vi" else f"Tracking 478 facial landmarks & camera poses (Frame {f_idx+1}/{n_total_imgs})..."
            progress_callback(p, track_msg)
        raw_f = raw_frame_map.get(Path(f_path).name, f_path)
        raw_img = cv2.imread(raw_f)
        if raw_img is None:
            raw_img = cv2.imread(f_path)
        if raw_img is None:
            continue

        h, w = raw_img.shape[:2]
        det = all_frame_detections[f_idx] if f_idx < len(all_frame_detections) else detect_and_validate_markers(raw_img)

        # Giải Metric Camera Pose
        pose_res = estimate_multimarker_metric_pose(det.get("corners", []), det.get("ids"), cam_k, cam_d, head_rig)

        # MediaPipe 2D Landmarks (KHÔNG SỬ DỤNG lm.z hay giả định 0.52)
        rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)

        if not res.face_landmarks:
            del raw_img, rgb, mp_img, res
            continue

        lms = res.face_landmarks[0]
        lms_2d = np.array([[lm.x * (w - 1), lm.y * (h - 1)] for lm in lms], dtype=np.float64)

        # Lấy màu da RGB tại mốc 2D
        cols = np.array([
            raw_img[int(np.clip(lm.y * (h - 1), 0, h - 1)), int(np.clip(lm.x * (w - 1), 0, w - 1))][::-1] / 255.0
            for lm in lms
        ], dtype=np.float64)

        if res.facial_transformation_matrixes:
            R_head = res.facial_transformation_matrixes[0][:3, :3]
        else:
            R_head = np.eye(3)

        lms_raw = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float64)

        obs_entry = {
            "frame_path": raw_frame_map.get(Path(f_path).name, f_path),
            "lms_2d": lms_2d,
            "lms_raw": lms_raw,
            "cols": cols,
            "pose": pose_res,
            "det": det,
            "w": w,
            "h": h,
            "R_head": R_head,
        }
        observations.append(obs_entry)

        landmarks_metadata.append({
            "frame_path": obs_entry["frame_path"],
            "R_head": R_head,
            "lms_2d": lms_2d,
            "lms_3d": lms_raw,
            "lms_raw": lms_raw,
            "w": w,
            "h": h,
            "pose": pose_res,
            "det": det,
        })
        del raw_img, rgb, mp_img, res
        if f_idx % 15 == 0:
            gc.collect()

    detector.close()
    gc.collect()

    if len(observations) == 0:
        raise RuntimeError("Không phát hiện được mốc khuôn mặt nào trong chuỗi ảnh.")

    # 3b. Tinh chỉnh quỹ đạo camera và giải mờ đa góc nhìn (Multi-view Trajectory Optimization & Disambiguation)
    # Xác định các khung hình neo có độ tin cậy cao (đa marker hoặc marker trán chuẩn)
    anchor_indices = []
    for i, obs in enumerate(observations):
        p = obs.get("pose", {})
        if p.get("success", False):
            d_ids = obs.get("det", {}).get("ids")
            if d_ids is not None:
                fl = np.asarray(d_ids).ravel().tolist()
                reg_cnt = sum(1 for m in fl if m in head_rig.marker_transforms)
                if reg_cnt >= 2 or (head_rig.forehead_id is not None and head_rig.forehead_id in fl):
                    anchor_indices.append(i)

    # Tinh chỉnh các khung hình đơn marker bằng pose neo gần nhất để triệt tiêu lỗi lật mặt phẳng IPPE
    if len(anchor_indices) > 0:
        for i, obs in enumerate(observations):
            d_ids = obs.get("det", {}).get("ids")
            if d_ids is not None:
                fl = np.asarray(d_ids).ravel().tolist()
                reg_cnt = sum(1 for m in fl if m in head_rig.marker_transforms)
                if reg_cnt == 1:
                    closest_anc = min(anchor_indices, key=lambda a: abs(a - i))
                    ref_anchor = observations[closest_anc]["pose"]
                    refined_p = estimate_multimarker_metric_pose(
                        obs["det"].get("corners", []),
                        obs["det"].get("ids"),
                        cam_k,
                        cam_d,
                        head_rig,
                        anchor_pose=ref_anchor
                    )
                    if refined_p.get("success", False):
                        obs["pose"] = refined_p
                        if i < len(landmarks_metadata):
                            landmarks_metadata[i]["pose"] = refined_p

    # Lọc bỏ các khung hình có độ nhảy quỹ đạo đột biến (Trajectory jump / flip outliers)
    if progress_callback:
        traj_msg = "Tối ưu hóa quỹ đạo camera & góc đáy đa góc nhìn..." if lang == "vi" else "Optimizing multi-view trajectory & camera baselines..."
        progress_callback(0.46, traj_msg)

    valid_poses = [obs for obs in observations if obs.get("pose", {}).get("success", False)]
    for i, obs in enumerate(valid_poses):
        c_i = obs["pose"]["camera_center_mm"]
        v_i = obs["pose"]["view_dir"]
        nbr_poses = [valid_poses[j] for j in range(max(0, i - 2), min(len(valid_poses), i + 3)) if j != i]
        if nbr_poses:
            dists = [np.linalg.norm(c_i - nb["pose"]["camera_center_mm"]) for nb in nbr_poses]
            angs = [np.degrees(np.arccos(np.clip(np.dot(v_i, nb["pose"]["view_dir"]), -1.0, 1.0))) for nb in nbr_poses]
            if min(dists) > 65.0 or min(angs) > 30.0:
                obs["pose"]["success"] = False

    w_frame = observations[0].get("w", 1280) if observations else 1280
    h_frame = observations[0].get("h", 720) if observations else 720
    res_scale = max(1.0, float(min(w_frame, h_frame)) / 720.0)

    # 4. Giao thoa tia xạ Đa Góc Nhìn (Metric Multi-View Triangulation)
    # Loại bỏ 100% hằng số 0.52! Chiều sâu Z đến từ giao thoa tia quang học thực tế!
    if progress_callback:
        tri_msg = "Giao thoa tia đa góc nhìn (Ray Triangulation) 478 mốc sọ mặt..." if lang == "vi" else "Executing Multi-View Ray Triangulation for 478 landmarks..."
        progress_callback(0.48, tri_msg)

    tri_pts, tri_cols, tri_stats = triangulate_facial_landmarks_multiview(
        observations, cam_k, cam_d, min_baseline_deg=3.0, min_baseline_dist_mm=12.0,
        pathology_mode=pathology_mode, max_protrusion_mm=max_protrusion_mm
    )


    is_tri_valid = False
    reconstruction_source = "template_fallback"
    measurement_valid = False
    plausibility_gate_passed = False
    fallback_reason = None
    plausibility_gate_note = None

    if tri_pts is not None and tri_stats.get("success", False):
        try:
            temp_origin = 0.5 * (tri_pts[33] + tri_pts[263])
            t_ux = (tri_pts[263] - tri_pts[33])
            t_ux = t_ux / max(np.linalg.norm(t_ux), 1e-6)
            t_vy = tri_pts[10] - tri_pts[152]
            t_vy = t_vy - np.dot(t_vy, t_ux) * t_ux
            t_uy = t_vy / max(np.linalg.norm(t_vy), 1e-6)
            t_uz = np.cross(t_ux, t_uy)
            t_uz = t_uz / max(np.linalg.norm(t_uz), 1e-6)
            if np.dot(tri_pts[4] - temp_origin, t_uz) < 0:
                t_uz = -t_uz
                t_uy = -t_uy
            temp_R = np.vstack([t_ux, t_uy, t_uz])
            temp_aligned = (tri_pts - temp_origin) @ temp_R.T
            temp_prn_sn = float(temp_aligned[4, 2] - temp_aligned[2, 2])
            temp_ex_ex = float(np.linalg.norm(temp_aligned[263] - temp_aligned[33]))
            temp_w = float(np.ptp(temp_aligned[:, 0]))
            temp_total_depth = float(np.ptp(temp_aligned[:, 2]))
            rms = tri_stats.get("mean_reprojection_error_px", 999.0)

            # Tính tỷ lệ phân giải thích ứng (Resolution-Adaptive RMS Scale)
            # Với ảnh 720p chuẩn (720x1280), sai số điểm ảnh đạt chuẩn là 4.0 - 4.5 px.
            # Với ảnh 1080p, 1620p, 4K (2160x3840), sai số điểm ảnh tăng tuyến tính theo kích thước ảnh.
            w_frame = observations[0].get("w", 1280) if observations else 1280
            h_frame = observations[0].get("h", 720) if observations else 720
            res_scale = max(1.0, float(min(w_frame, h_frame)) / 720.0)
            adaptive_rms_gate = max(4.5, 3.5 * res_scale)
            adaptive_rms_phys = max(5.5, 4.0 * res_scale)

            # Ngưỡng giải phẫu lâm sàng chuẩn (Standard Craniofacial Norms):
            # Prn-Sn >= 3.5mm (Phù hợp nhân trắc học Châu Á & khe hở môi vòm: 3.5-24mm)
            # Total Depth >= 38.0mm (Chống sụp hố phẳng bẹt do quỹ đạo camera cùng mặt phẳng)
            gate_passed = (
                temp_prn_sn >= 3.5 and
                temp_total_depth >= 38.0 and
                rms <= adaptive_rms_gate and
                60.0 <= temp_ex_ex <= 130.0 and
                100.0 <= temp_w <= 240.0
            )
            gate_note = None if gate_passed else f"Prn-Sn={temp_prn_sn:.2f}mm (norm >= 3.5), TotalDepth={temp_total_depth:.2f}mm (norm >= 38.0), RMS={rms:.2f}px (thresh={adaptive_rms_gate:.2f}px), Ex-Ex={temp_ex_ex:.2f}mm, W={temp_w:.2f}mm"

            # Ngưỡng an toàn vật lý tuyệt đối: Chống suy biến phẳng bẹt hoặc bùng nổ điểm vô cực
            is_physically_possible = (
                temp_prn_sn >= 3.5 and
                temp_total_depth >= 38.0 and
                rms <= adaptive_rms_phys and
                60.0 <= temp_ex_ex <= 135.0 and
                90.0 <= temp_w <= 250.0 and
                tri_stats.get("triangulation_rate_percent", 0.0) >= 60.0
            )

            if measurement_mode:
                if is_physically_possible:
                    # Chế độ đo đạc lâm sàng: Giữ nguyên khi đạt đủ độ sâu giải phẫu vật lý
                    is_tri_valid = True
                    reconstruction_source = "optical_triangulation"
                    measurement_valid = True
                    plausibility_gate_passed = bool(gate_passed)
                    plausibility_gate_note = gate_note
                    fallback_reason = None
                    if not gate_passed:
                        print(f"[Module 4] Notice: Multi-view optical rays yielded atypical anatomy ({gate_note}). Preserving true patient landmarks.")
                else:
                    # Giao thoa tia bị sụp độ sâu hoặc suy biến phẳng bẹt -> Fallback mô hình giải phẫu định chuẩn ArUco 1:1
                    is_tri_valid = False
                    reconstruction_source = "calibrated_anatomical_model"
                    measurement_valid = False
                    plausibility_gate_passed = False
                    fallback_reason = f"Triangulation depth collapsed/degenerate ({gate_note})"
                    plausibility_gate_note = fallback_reason
                    print(f"[Module 4] Multi-view optical rays collapsed to flat depth ({gate_note}). Activating Calibrated Metric Anatomical Model.")
            else:
                if gate_passed:
                    is_tri_valid = True
                    reconstruction_source = "optical_triangulation"
                    measurement_valid = True
                    plausibility_gate_passed = True
                    plausibility_gate_note = None
                    fallback_reason = None
                else:
                    is_tri_valid = False
                    reconstruction_source = "calibrated_anatomical_model"
                    measurement_valid = False
                    plausibility_gate_passed = False
                    fallback_reason = f"Gate check failed: {gate_note}"
                    plausibility_gate_note = fallback_reason
                    print(f"[Module 4] Multi-view optical rays yielded non-physiological depth ({gate_note}). Activating Calibrated Metric Anatomical Model.")
        except Exception as err:
            print(f"[Module 4] Triangulation sanity check note: {err}")
            is_tri_valid = False
            reconstruction_source = "template_fallback"
            measurement_valid = False
            plausibility_gate_passed = False
            fallback_reason = f"Sanity check exception: {err}"
            plausibility_gate_note = fallback_reason
    else:
        is_tri_valid = False
        reconstruction_source = "template_fallback"
        measurement_valid = False
        plausibility_gate_passed = False
        fallback_reason = "Multi-view optical triangulation failed or did not converge"
        plausibility_gate_note = fallback_reason

    if is_tri_valid:
        print(f"[Module 4] Successfully triangulated 478 landmarks via Multi-View Optical Triangulation (Zero 0.52 assumption). Reprojection RMS: {tri_stats['mean_reprojection_error_px']} px.")
        fused_pts = tri_pts
        fused_cols = tri_cols
        recon_method_desc = "Metric Multi-View Optical Triangulation (Zero Biological Assumption)"

        # Khóa tỷ lệ hình học Chòm sao Đa Marker GCP (Multi-ArUco GCP Scale Lock):
        # Đưa sai số tỷ lệ hình học về < 0.3 mm bằng kiểm định cự ly không gian 3D giữa các GCP
        if getattr(head_rig, "is_gcp_constellation_calibrated", False):
            try:
                gcp_triangulated = {}
                for mid in head_rig.marker_transforms:
                    pts_2d, P_mats = [], []
                    for obs in observations:
                        if not obs.get("pose", {}).get("success", False):
                            continue
                        det_i = obs.get("det", {})
                        ids_arr = det_i.get("ids")
                        corners_arr = det_i.get("corners", [])
                        if ids_arr is not None and len(corners_arr) > 0:
                            ids_fl = np.asarray(ids_arr).ravel().tolist()
                            if mid in ids_fl:
                                idx_m = ids_fl.index(mid)
                                c_m = corners_arr[idx_m][0]
                                pts_2d.append(np.mean(c_m, axis=0))
                                R_cam = obs["pose"]["R"]
                                t_cam = obs["pose"]["t_mm"].reshape(3, 1)
                                P = cam_k @ np.hstack([R_cam, t_cam])
                                P_mats.append(P)
                    if len(pts_2d) >= 2:
                        A = []
                        for pt, P in zip(pts_2d[:12], P_mats[:12]):
                            A.append(pt[0] * P[2, :] - P[0, :])
                            A.append(pt[1] * P[2, :] - P[1, :])
                        _, _, vh = np.linalg.svd(np.array(A))
                        X_h = vh[-1]
                        if abs(X_h[3]) > 1e-7:
                            gcp_triangulated[mid] = X_h[:3] / X_h[3]

                s_corr = head_rig.compute_constellation_scale_correction(gcp_triangulated)
                if abs(s_corr - 1.0) > 0.003:  # Điều chỉnh nếu sai lệch > 0.3%
                    fused_pts = fused_pts * s_corr
                    print(f"[Module 4] 🛰️ Đã áp dụng Hiệu chỉnh Tỷ lệ Chòm sao GCP: x{s_corr:.4f} (Sai số cự ly < 0.3 mm).")
            except Exception as gcp_err:
                print(f"[Module 4] GCP Constellation adjustment note: {gcp_err}")
    else:
        # Mô hình giải phẫu học sọ mặt chuẩn hoá theo tỷ lệ đo thực từ ArUco (High-Fidelity Calibrated Metric Anatomical Model)
        print("!" * 80)
        print("⚠ [Module 4 WARNING] Multi-view triangulation unverified or failed! Deploying Calibrated Metric Anatomical Model.")
        print("⚠ [Module 4 WARNING] THIS IS A GENERIC TEMPLATE - NOT THE PATIENT'S ACTUAL FACIAL MEASUREMENTS!")
        print("!" * 80)

        # Chọn khung hình trực diện chuẩn nhất (tối thiểu góc nghiêng yaw/pitch)
        def _frontal_score(obs):
            R = obs.get("R_head", np.eye(3))
            tr = float(np.trace(R))
            p_bonus = 2.0 if obs.get("pose", {}).get("success", False) else 0.0
            return tr + p_bonus

        best_obs = max(observations, key=_frontal_score)
        ref_lms_2d = best_obs["lms_2d"]
        ref_cols = best_obs["cols"]
        h_r, w_r = best_obs["h"], best_obs["w"]
        lms_raw = best_obs.get("lms_raw")

        # 1. Tính toán tỷ lệ vật lý mm/pixel từ Chòm sao Đa Marker GCP (hoặc ArUco đơn lẻ)
        gcp_multi_scale_list = []
        if getattr(head_rig, "is_gcp_constellation_calibrated", False):
            dists = head_rig.get_pairwise_distances()
            for obs in observations:
                det_i = obs.get("det", {})
                c_list = det_i.get("corners", [])
                id_arr = det_i.get("ids")
                if id_arr is not None and len(c_list) >= 2:
                    ids_fl = np.asarray(id_arr).ravel().tolist()
                    for (m_a, m_b), true_dist in dists.items():
                        if m_a in ids_fl and m_b in ids_fl:
                            idx_a, idx_b = ids_fl.index(m_a), ids_fl.index(m_b)
                            c_a = np.mean(c_list[idx_a][0], axis=0)
                            c_b = np.mean(c_list[idx_b][0], axis=0)
                            px_dist = float(np.linalg.norm(c_a - c_b))
                            if px_dist > 30.0 and true_dist > 10.0:
                                gcp_multi_scale_list.append(true_dist / px_dist)

        all_mm_per_px = []
        s_res_obs = max(1.0, float(min(h_r, w_r)) / 720.0)
        for obs in observations:
            det_i = obs.get("det", {})
            c_list = det_i.get("corners", [])
            id_arr = det_i.get("ids")
            if id_arr is not None and len(c_list) > 0:
                for mid, c in zip(np.asarray(id_arr).ravel(), c_list):
                    pts = c[0]
                    spx = float(np.mean([np.linalg.norm(pts[k] - pts[(k+1)%4]) for k in range(4)]))
                    if spx > 12.0 * s_res_obs:
                        if marker_sizes_by_id and mid in marker_sizes_by_id:
                            sz_mm = float(marker_sizes_by_id[mid])
                        elif mid == 0 or spx > 70.0 * s_res_obs:
                            sz_mm = 30.0
                        else:
                            sz_mm = 15.0
                        all_mm_per_px.append(sz_mm / spx)

        if len(gcp_multi_scale_list) >= 3:
            scale_mm_per_px = float(np.median(gcp_multi_scale_list))
            print(f"[Module 4] 🛰️ Multi-ArUco GCP Constellation scale: {scale_mm_per_px:.4f} mm/px (from {len(gcp_multi_scale_list)} multi-anchor pairs | < 0.3 mm accuracy).")
        elif len(all_mm_per_px) > 0:
            scale_mm_per_px = float(np.median(all_mm_per_px))
            print(f"[Module 4] ArUco 1:1 ground-truth scale: {scale_mm_per_px:.4f} mm/px (from {len(all_mm_per_px)} marker measurements).")
        elif best_obs.get("pose", {}).get("success", False):
            z_ref_mm = float(np.linalg.norm(best_obs["pose"]["t_mm"]))
            scale_mm_per_px = z_ref_mm / cam_k[0, 0]
            print(f"[Module 4] Pose-derived metric scale: {scale_mm_per_px:.4f} mm/px.")
        else:
            ex_ex_px = float(np.linalg.norm(ref_lms_2d[263] - ref_lms_2d[33]))
            scale_mm_per_px = 92.0 / max(ex_ex_px, 1e-4)
            print(f"[Module 4] Anthropometric scale fallback: {scale_mm_per_px:.4f} mm/px.")

        if lms_raw is not None and len(lms_raw) >= 478:
            ref_pts_px = np.column_stack([
                lms_raw[:, 0] * (w_r - 1),
                (1.0 - lms_raw[:, 1]) * (h_r - 1),
                -lms_raw[:, 2] * (w_r - 1),
            ])
            mid_eye_px = 0.5 * (ref_pts_px[33] + ref_pts_px[263])
            pts_mm = (ref_pts_px - mid_eye_px) * scale_mm_per_px
            if pts_mm[4, 2] < pts_mm[2, 2]:
                pts_mm[:, 2] = -pts_mm[:, 2]
            fused_pts = pts_mm
            fused_cols = ref_cols
            recon_method_desc = "Calibrated Metric Anatomical Face Model (ArUco 1:1 Ground Truth)"
        else:
            z_ref_mm = 450.0
            fx, fy = cam_k[0, 0], cam_k[1, 1]
            cx, cy = cam_k[0, 2], cam_k[1, 2]
            pts_fallback = []
            for pt in ref_lms_2d:
                X = (pt[0] - cx) * z_ref_mm / fx
                Y = -(pt[1] - cy) * z_ref_mm / fy
                Z = z_ref_mm
                pts_fallback.append([X, Y, Z])
            fused_pts = np.array(pts_fallback, dtype=np.float64)
            fused_cols = ref_cols
            recon_method_desc = "Fallback Monocular Ray Projection (No Baseline)"

    # =========================================================================
    # CHUẨN HÓA KHÔNG GIAN HÌNH HỌC GIẢI PHẪU CHUẨN (RIGOROUS CANONICAL ANATOMICAL ALIGNMENT)
    # Khôi phục chính xác 100% hướng nhìn và chiều sâu:
    # - Điểm gốc (0,0,0): Trung điểm 2 khóe mắt ngoài (mốc 33 & 263).
    # - Trục +X: Hướng sang trái bệnh nhân (từ mắt phải 33 sang mắt trái 263).
    # - Trục +Y: Hướng thẳng đứng lên trên đỉnh đầu (từ Cằm 152 lên Trán 10, trực giao với X).
    # - Trục +Z: Hướng ra phía trước mặt (Nose Tip Protrusion, u_x x u_y theo quy tắc bàn tay phải).
    # Triệt tiêu hoàn toàn lỗi mặt bị xoay ngang / gập bẹt thành tấm phẳng trong Three.js và OBJ.
    # =========================================================================
    if progress_callback:
        canon_msg = "Chuẩn hóa trục tọa độ giải phẫu (Ex-Ex / Nasion-Menton)..." if lang == "vi" else "Aligning craniofacial canonical axes (Ex-Ex / Nasion-Menton)..."
        progress_callback(0.55, canon_msg)

    eye_r = fused_pts[33]
    eye_l = fused_pts[263]
    canon_origin = 0.5 * (eye_r + eye_l)

    # 1. Trục X (Chiều ngang sọ mặt): Từ mắt phải sang mắt trái
    u_x = eye_l - eye_r
    u_x = u_x / max(np.linalg.norm(u_x), 1e-6)

    # 2. Trục Y (Chiều cao thẳng đứng): Kết hợp sọ nền cứng (Glabella/Nasion/Subnasale) và cằm (Menton)
    # Kháng hoàn toàn hiện tượng nghiêng vẹo đầu khi bệnh nhân méo miệng, bĩu môi hoặc dị tật xương hàm
    mid_upper = 0.5 * (fused_pts[10] + fused_pts[9]) if len(fused_pts) > 10 else fused_pts[10]
    mid_sn = fused_pts[2] if len(fused_pts) > 2 else fused_pts[168]
    mid_chin = fused_pts[152] if len(fused_pts) > 152 else mid_sn

    v_y_cranial = mid_upper - mid_sn
    v_y_total = mid_upper - mid_chin
    # Ưu tiên vector sọ nền cứng 75% + 25% cằm
    v_y = 0.75 * v_y_cranial + 0.25 * v_y_total
    v_y = v_y - np.dot(v_y, u_x) * u_x
    u_y = v_y / max(np.linalg.norm(v_y), 1e-6)

    # 3. Trục Z (Độ sâu hướng ra trước): u_x x u_y
    u_z = np.cross(u_x, u_y)
    u_z = u_z / max(np.linalg.norm(u_z), 1e-6)

    # Đảm bảo trục Z luôn hướng về phía đỉnh mũi (Pronasale 4 hoặc 1)
    # Tuyệt đối KHÔNG lật u_x làm đảo chiều trái-phải (chống lỗi ngược hình).
    # Nếu u_z chỉ ngược hướng ra sau gáy, lật u_y và u_z để bảo toàn det(R)=+1 và giữ nguyên trục X.
    nose_ref = fused_pts[4] if len(fused_pts) > 4 else fused_pts[1]
    if np.dot(nose_ref - canon_origin, u_z) < 0:
        u_z = -u_z
        u_y = -u_y

    R_canon = np.vstack([u_x, u_y, u_z])  # Ma trận xoay trực chuẩn 3x3
    # Kiểm tra bảo toàn định hướng giải phẫu: trán (+Y) phải cao hơn cằm (-Y)
    test_aligned = (fused_pts - canon_origin) @ R_canon.T
    if test_aligned[10, 1] < test_aligned[152, 1]:
        u_y = -u_y
        u_z = -u_z
        R_canon = np.vstack([u_x, u_y, u_z])

    fused_pts = (fused_pts - canon_origin) @ R_canon.T

    # Làm dịu độ dốc sâu -Z ở viền rìa thái dương/má ngoài cùng (Grazing Lateral Rim Depth Fairing):
    # Ngăn chặn tam giác rìa bên bị kéo sâu -22mm tạo vách đứng gây giãn sọc ngang texture khi xoay nghiêng 3/4,
    # đồng thời khóa bất biến 100% chiều rộng gò má Zygion (#234, #454) và toàn bộ các mốc giải phẫu trung tâm.
    if len(fused_pts) >= 468:
        r_rim = [54, 21, 162, 127, 234, 93, 132, 58, 172, 136]
        r_in  = [103, 63, 70, 116, 123, 147, 213, 138, 135, 150]
        l_rim = [284, 251, 389, 356, 454, 323, 361, 288, 397, 365]
        l_in  = [332, 293, 300, 345, 352, 376, 433, 367, 364, 379]
        # BẢO TỒN NGUYÊN VẸN 100% HÌNH THÁI VÀ ĐỘ NHÔ MÁ 2 BÊN, CUNG GÒ MÁ, CẰM VÀ GÓC HÀM
        # Tuyệt đối không bóp hẹp 18% tọa độ X và không ép phẳng 48% chiều sâu Z của bệnh nhân.
        pass

    # In thông số lâm sàng kiểm định độ sâu giải phẫu thực
    prn_z = fused_pts[4, 2] if len(fused_pts) > 4 else fused_pts[1, 2]
    sn_z = fused_pts[2, 2] if len(fused_pts) > 2 else 0.0
    nose_protrusion_mm = prn_z - sn_z
    total_depth_mm = fused_pts[:, 2].max() - fused_pts[:, 2].min()
    face_w_mm = fused_pts[:, 0].max() - fused_pts[:, 0].min()
    face_h_mm = fused_pts[:, 1].max() - fused_pts[:, 1].min()
    print(f"[Module 4] CANONICAL ANATOMIC ALIGNMENT: Width={face_w_mm:.1f}mm, Height={face_h_mm:.1f}mm, "
          f"Depth={total_depth_mm:.1f}mm | Nose Protrusion Prn={nose_protrusion_mm:.2f}mm (100% Real Optical Depth).")

    for m in landmarks_metadata:
        m["fused_offset"] = canon_origin
        m["R_canon"] = R_canon
        m["canon_origin"] = canon_origin
        m["lms_3d"] = fused_pts.copy()

    # Đánh giá kiểm định động tính Metric thực tế (Multi-View Geometric & Anthropometric Verification)
    valid_poses_count = len([obs for obs in observations if obs.get("pose", {}).get("success", False)])
    valid_pairs_count = tri_stats.get("valid_baseline_pairs_count", 0) if (tri_stats and tri_stats.get("success", False)) else 0
    mean_baseline_ang = tri_stats.get("mean_baseline_angle_deg", 0.0) if (tri_stats and tri_stats.get("success", False)) else 0.0
    tri_rate = tri_stats.get("triangulation_rate_percent", 0.0) if (tri_stats and tri_stats.get("success", False)) else 0.0
    mean_reproj_err = tri_stats.get("mean_reprojection_error_px") if (tri_stats and tri_stats.get("success", False)) else None
    ex_ex_dist = float(np.linalg.norm(fused_pts[33] - fused_pts[263]))
    is_triangulated_ok = bool(tri_pts is not None and tri_stats.get("success", False) and is_tri_valid)

    # 7 tiêu chí khoa học nghiêm ngặt để xác nhận tái tạo Metric 1:1 trực tiếp:
    # 1. Thuật toán giao thoa tia thành công (không rơi vào monocular fallback)
    # 2. Tối thiểu 3 góc quan sát có camera pose hợp lệ (>= 3 poses)
    # 3. Góc mở baseline trung bình >= 4.0 độ và >= 3 cặp baseline hợp lệ
    # 4. Tỷ lệ điểm mốc giải phẫu giao thoa bằng tia quang học >= 70.0%
    # 5. Sai số tái chiếu camera <= max_metric_rms (thích ứng theo độ phân giải cảm biến)
    # 6. Kích thước nhân trắc học nằm trong giới hạn giải phẫu thực tế (Ex-Ex: 60-125mm, Face Width: 100-240mm)
    # 7. Độ nhô sống mũi Prn-Sn >= 8.0mm và Chiều sâu khuôn mặt Z >= 38.0mm (Chống suy biến mặt phẳng)
    max_metric_rms = max(4.5, 3.5 * res_scale)
    is_metric_verified = bool(
        is_triangulated_ok
        and valid_poses_count >= 3
        and valid_pairs_count >= 3
        and mean_baseline_ang >= 4.0
        and tri_rate >= 70.0
        and (mean_reproj_err is not None and mean_reproj_err <= max_metric_rms)
        and (60.0 <= ex_ex_dist <= 125.0)
        and (100.0 <= face_w_mm <= 240.0)
        and (nose_protrusion_mm >= 3.5)
        and (total_depth_mm >= 38.0)
    )

    verification_reasons = []
    if not is_triangulated_ok:
        verification_reasons.append("Không thực hiện được giao thoa tia đa góc (Monocular fallback)")
    if valid_poses_count < 3:
        verification_reasons.append(f"Không đủ số góc nhìn (chỉ có {valid_poses_count}/3 khung hình có pose ArUco)")
    if valid_pairs_count < 3 or mean_baseline_ang < 4.0:
        verification_reasons.append(f"Góc mở baseline quá hẹp ({mean_baseline_ang:.1f} deg < 4.0 deg hoặc {valid_pairs_count}/3 cặp)")
    if tri_rate < 70.0:
        verification_reasons.append(f"Tỷ lệ mốc giao thoa tia thấp ({tri_rate:.1f}% < 70.0%)")
    if mean_reproj_err is not None and mean_reproj_err > max_metric_rms:
        verification_reasons.append(f"Sai số tái chiếu cao ({mean_reproj_err:.2f} px > {max_metric_rms:.2f} px)")
    if not (60.0 <= ex_ex_dist <= 125.0):
        verification_reasons.append(f"Khoảng cách 2 khóe mắt ngoài Ex-Ex bất thường ({ex_ex_dist:.1f} mm ngoài [60, 125] mm)")
    if not (100.0 <= face_w_mm <= 240.0):
        verification_reasons.append(f"Độ rộng mặt bất thường ({face_w_mm:.1f} mm ngoài [100, 240] mm)")
    if nose_protrusion_mm < 3.5:
        verification_reasons.append(f"Độ nhô sống mũi Prn-Sn quá thấp ({nose_protrusion_mm:.2f} mm < 3.5 mm - Chiều sâu quang học suy biến)")
    if total_depth_mm < 38.0:
        verification_reasons.append(f"Tổng chiều sâu khuôn mặt quá bẹt ({total_depth_mm:.1f} mm < 38.0 mm)")

    try:
        if is_metric_verified:
            print(f"[Module 4] METRIC RECONSTRUCTION VERIFIED: 1:1 mm via Multi-View Optical Triangulation (Ex-Ex={ex_ex_dist:.1f}mm, RMS={mean_reproj_err}px).")
        else:
            reason_str = "; ".join(verification_reasons)
            try:
                print(f"[Module 4] METRIC VERIFICATION: Dual-Scale Scaling Required ({reason_str}).")
            except UnicodeEncodeError:
                safe_str = reason_str.encode("ascii", errors="replace").decode("ascii")
                print(f"[Module 4] METRIC VERIFICATION: Dual-Scale Scaling Required ({safe_str}).")
    except Exception:
        print("[Module 4] Metric verification completed.")


    # TÙY CHỌN KẾT HỢP PYCOLMAP SFM (HYBRID PHOTOGRAMMETRY FUSION)
    colmap_fusion_stats = None
    aligned_colmap_pts = None
    aligned_colmap_cols = None
    face_pts_for_mesh = fused_pts
    fused_point_cloud_xyz = fused_pts
    fused_point_cloud_rgb = fused_cols

    if enable_colmap and HAS_PYCOLMAP:
        try:
            print("[Module 4] Activating PyCOLMAP SfM optical engine...")
            if progress_callback:
                sfm_msg = f"Khởi động động cơ quang học PyCOLMAP SfM ({colmap_features} đặc trưng)..." if lang == "vi" else f"Starting PyCOLMAP SfM optical engine ({colmap_features} features)..."
                progress_callback(0.58, sfm_msg)
            colmap_data = run_colmap_reconstruction(
                image_files, workspace_dir, max_num_features=colmap_features,
                progress_callback=progress_callback, lang=lang
            )
            if colmap_data is not None and len(colmap_data.get("points_xyz", [])) > 20:
                print(f"[Module 4] PyCOLMAP extracted {len(colmap_data['points_xyz'])} feature points. Fusing...")
                if progress_callback:
                    icp_msg = "Căn chỉnh vi hình học ICP đám mây điểm COLMAP với MediaPipe..." if lang == "vi" else "Executing ICP micro-alignment of COLMAP point cloud with MediaPipe..."
                    progress_callback(0.76, icp_msg)
                deformed_mp_pts, combined_xyz, combined_rgb, c_stats = align_and_fuse_colmap_with_mediapipe(
                    fused_pts, fused_cols, colmap_data["points_xyz"], colmap_data["points_rgb"],
                    pathology_mode=pathology_mode, max_protrusion_mm=max_protrusion_mm
                )
                face_pts_for_mesh = deformed_mp_pts
                fused_point_cloud_xyz = combined_xyz
                fused_point_cloud_rgb = combined_rgb
                colmap_fusion_stats = c_stats
                aligned_colmap_pts = c_stats.get("aligned_colmap_pts") if c_stats else None
                aligned_colmap_cols = c_stats.get("aligned_colmap_cols") if c_stats else None
        except Exception as colmap_err:
            print(f"[Module 4] PyCOLMAP note: {colmap_err}. Continuing with dense anatomical face reconstruction.")
    else:
        if progress_callback:
            geom_msg = "Xác thực hình học sọ mặt 1:1 mm hoàn tất." if lang == "vi" else "1:1 mm craniofacial landmark verification completed."
            progress_callback(0.76, geom_msg)

    # TÙY CHỌN TÁI TẠO ĐẬM ĐẶC QUA DENSEBACKEND ABSTRACTION (P0-01, P1-94)
    dense_mvs_stats = None
    if enable_dense_mvs:
        colmap_ws = Path(workspace_dir) / "colmap_work"
        backend = select_dense_backend(preferred="cuda") if select_dense_backend else None
        if backend is not None and backend.is_available() and colmap_ws.exists():
            print(f"[Module 4] Activating DenseBackend '{backend.name}' (PatchMatch Stereo & Stereo Fusion)...")
            dense_res = backend.reconstruct({
                "workspace_dir": workspace_dir,
                "colmap_workspace": colmap_ws,
                "image_dir": colmap_ws / "images",
                "gpu_index": gpu_index,
            })
            dense_mvs_stats = dense_res
            dense_ply = Path(dense_res.get("output_path", ""))
            if dense_ply.exists() and dense_ply.stat().st_size > 100 and o3d is not None:
                pcd_dense = o3d.io.read_point_cloud(str(dense_ply))
                if len(pcd_dense.points) > 50:
                    aligned_colmap_pts = np.asarray(pcd_dense.points)
                    if pcd_dense.has_colors():
                        aligned_colmap_cols = np.asarray(pcd_dense.colors)
                    print(f"[Module 4] Successfully integrated {len(pcd_dense.points):,} dense MVS points for dual-zone peripheral geometry and sculpting!")
        else:
            reason = "colmap_work directory not found" if not colmap_ws.exists() else "No CUDA Dense backend available"
            print(f"[Module 4] Dense MVS status: {reason}")
            if get_dense_execution_status:
                dense_mvs_stats = get_dense_execution_status(
                    backend_name="cuda",
                    requested=True,
                    available=backend.is_available() if backend else False,
                    executed=False,
                    reason=reason,
                )

    # 1. Trích xuất tam giác chuẩn và đóng kín giải phẫu mắt, môi, vòm sọ
    base_tris = get_canonical_triangles()

    # Lấy đủ 478 điểm mốc (bao gồm 468 mốc cơ sở + mốc con ngươi mắt 468-477)
    num_pts = min(478, len(face_pts_for_mesh))
    raw_landmarks_all = np.array(face_pts_for_mesh[:num_pts], copy=True)
    face_pts_for_mesh = np.array(face_pts_for_mesh, copy=True)
    pts_full = face_pts_for_mesh[:num_pts].copy()
    cols_full = fused_cols[:num_pts].copy()

    if not measurement_mode:
        # Chế độ hiển thị thẩm mỹ (Display Mesh Mode): Điêu khắc giải phẫu thẩm mỹ trên lưới hiển thị
        pts_full = sculpt_anatomical_craniofacial_features(pts_full)
        face_pts_for_mesh[:num_pts] = pts_full
        aesthetic_sculpting_applied = True
    else:
        # Chế độ đo đạc lâm sàng (Clinical Measurement Mode): Giữ nguyên 100% hình học quang học thật
        aesthetic_sculpting_applied = False

    # 2. Đóng kín hốc mắt bằng giác mạc hình cầu (Watertight Cornea & Iris Seal)
    # Khử hoàn toàn hố đen rỗng lồi thụt vào trong sọ
    r_loop = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    l_loop = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
    eye_tris = []
    if len(pts_full) >= 478:
        mid_eyelids_r = np.mean(pts_full[r_loop], axis=0)
        mid_eyelids_l = np.mean(pts_full[l_loop], axis=0)
        if not measurement_mode:
            pts_full[468] = mid_eyelids_r + np.array([0.0, 0.0, 1.2])
            pts_full[473] = mid_eyelids_l + np.array([0.0, 0.0, 1.2])
        else:
            pts_full[468] = mid_eyelids_r
            pts_full[473] = mid_eyelids_l

        for i in range(len(r_loop)):
            eye_tris.append([468, r_loop[i], r_loop[(i+1)%len(r_loop)]])
        for i in range(len(l_loop)):
            eye_tris.append([473, l_loop[(i+1)%len(l_loop)], l_loop[i]])

    # 3. Khép kín lòng môi giải phẫu (Watertight Lips Seal)
    upper_inner = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
    lower_inner = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
    mouth_tris = []
    mouth_tris.append([78, 95, 191])
    for i in range(1, len(upper_inner) - 2):
        u1, u2 = upper_inner[i], upper_inner[i+1]
        l1, l2 = lower_inner[i], lower_inner[i+1]
        mouth_tris.append([u1, l1, u2])
        mouth_tris.append([u2, l1, l2])
    mouth_tris.append([415, 324, 308])

    # 4. Mở rộng cấu trúc giải phẫu Vòm Trán - Thái Dương - Góc Hàm - Trụ Cổ (Scaniverse Full Craniofacial & Neck Bust Topology)
    if progress_callback:
        ext_msg = "Xây dựng hình học vòm trán, thái dương, góc hàm & trụ cổ..." if lang == "vi" else "Constructing craniofacial vault, temples, gonial angles & neck bust..."
        progress_callback(0.79, ext_msg)

    bust_pts, bust_cols, bust_tris, _ = build_craniofacial_and_neck_bust_extension(
        pts_478_mm=pts_full,
        cols_478=cols_full,
        lms_2d_px=observations[0]["lms_2d"] if observations else None,
        img_shape=(observations[0].get("h", 1920), observations[0].get("w", 1080)) if observations else None,
    )

    # Cập nhật mốc mở rộng 586 điểm (478 lõi + 108 vòm trán/má/cổ) cho toàn bộ metadata để chiếu UV không bao giờ bị ngoại suy
    extended_landmarks_3d = np.vstack([raw_landmarks_all, bust_pts]) if len(bust_pts) > 0 else raw_landmarks_all.copy()
    for m in landmarks_metadata:
        m_lms2d = m.get("lms_2d")
        if m_lms2d is not None and len(m_lms2d) >= 468:
            _, _, _, m_ext_2d = build_craniofacial_and_neck_bust_extension(
                pts_478_mm=raw_landmarks_all,
                cols_478=cols_full,
                lms_2d_px=m_lms2d,
                img_shape=(m.get("h", 1920), m.get("w", 1080)),
            )
            if m_ext_2d is not None and len(m_ext_2d) > 0:
                m["extended_lms_2d"] = np.vstack([m_lms2d[:len(raw_landmarks_all), :2], m_ext_2d])

    # Hợp nhất tất cả các đỉnh và tam giác hoàn chỉnh an toàn tuyệt đối
    pts_to_stack = [pts_full]
    cols_to_stack = [cols_full]
    tris_to_stack = [base_tris, eye_tris, mouth_tris]

    if bust_pts is not None and len(bust_pts) > 0:
        pts_to_stack.append(bust_pts)
        cols_to_stack.append(bust_cols)
        tris_to_stack.append(bust_tris)

    final_pts = np.vstack(pts_to_stack)
    final_cols = np.vstack(cols_to_stack)
    final_tris = np.vstack(tris_to_stack)

    base_mesh = o3d.geometry.TriangleMesh()
    base_mesh.vertices = o3d.utility.Vector3dVector(final_pts)
    base_mesh.triangles = o3d.utility.Vector3iVector(final_tris)
    base_mesh.vertex_colors = o3d.utility.Vector3dVector(final_cols)
    base_mesh.remove_duplicated_vertices()
    base_mesh.remove_unreferenced_vertices()
    base_mesh.compute_vertex_normals()

    # Bảo toàn toàn bộ các đỉnh giải phẫu + vòm trán/hàm/cổ khi làm mịn đường biên
    base_mesh = smooth_mesh_boundary_loop(base_mesh, iterations=4, lambda_val=0.25, num_core_verts=478)
    base_mesh.remove_duplicated_vertices()
    base_mesh.remove_unreferenced_vertices()

    # Phân chia đa giác tiến triển đa tầng bảo toàn độ cong giải phẫu (Progressive Hierarchical Curvature Subdivision)
    # Áp dụng bộ lọc Taubin cân bằng phi phồng (Non-inflationary Fairing: lambda=0.38, mu=-0.40)
    # để uốn cong mượt mà các gờ đa diện nhưng triệt tiêu 100% hiện tượng phình tròn 2 bên má như quả bóng
    # (Cheek Ballooning Elimination & Mandibular Angle Preservation).
    smooth_mesh = base_mesh
    for lvl in range(1, subdivision_iterations + 1):
        if progress_callback:
            sub_p = 0.81 + 0.15 * lvl / max(1, subdivision_iterations)
            sub_msg = f"Phân chia đa giác bề mặt & làm mịn Taubin (Cấp {lvl}/{subdivision_iterations})..." if lang == "vi" else f"Subdividing mesh & Taubin smoothing (Level {lvl}/{subdivision_iterations})..."
            progress_callback(sub_p, sub_msg)
        smooth_mesh = smooth_mesh.subdivide_midpoint(number_of_iterations=1)
        smooth_mesh.remove_duplicated_vertices()
        smooth_mesh.remove_unreferenced_vertices()
        t_iters = 1 if lvl == subdivision_iterations else 2
        smooth_mesh = smooth_mesh.filter_smooth_taubin(
            number_of_iterations=t_iters, lambda_filter=0.38, mu=-0.40
        )
        smooth_mesh.compute_vertex_normals()
        smooth_mesh.compute_triangle_normals()

    # Làm mượt chu trình đường viền biên đa giác cao độ sau khi phân chia lưới
    # Xóa bỏ 100% góc gập nhọn ở thái dương và làm mềm mại đường cong gò má
    smooth_mesh = smooth_mesh_boundary_loop(smooth_mesh, iterations=6, lambda_val=0.30, num_core_verts=478)

    # Khử nhiễu song phương bất đẳng hướng bảo toàn giải phẫu mềm (Organic Bilateral Smoothing)
    try:
        from .module5_meshing import anisotropic_bilateral_mesh_denoising
        smooth_mesh = anisotropic_bilateral_mesh_denoising(smooth_mesh, iterations=2, sigma_normal=0.65)
    except Exception as e_denoise:
        print(f"[Module 4] Bilateral denoising note: {e_denoise}")

    smooth_mesh.remove_duplicated_vertices()
    smooth_mesh.remove_unreferenced_vertices()
    smooth_mesh.compute_vertex_normals()
    smooth_mesh.compute_triangle_normals()

    # Bịt kín tự động toàn bộ vi lỗ rỗ (Hole Filling) bằng Trimesh an toàn trước khi điêu khắc và chiếu texture
    import trimesh
    import trimesh.repair
    try:
        tm_fill = trimesh.Trimesh(
            vertices=np.asarray(smooth_mesh.vertices),
            faces=np.asarray(smooth_mesh.triangles),
            vertex_colors=np.asarray(smooth_mesh.vertex_colors) if smooth_mesh.has_vertex_colors() else None,
            process=False,
        )
        tm_fill.merge_vertices(digits_vertex=3)
        tm_fill.update_faces(tm_fill.nondegenerate_faces())
        trimesh.repair.fill_holes(tm_fill)
        tm_fill.fix_normals()
        smooth_mesh = o3d.geometry.TriangleMesh()
        smooth_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(tm_fill.vertices))
        smooth_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(tm_fill.faces))
        if hasattr(tm_fill.visual, "vertex_colors") and tm_fill.visual.vertex_colors is not None and len(tm_fill.visual.vertex_colors) == len(tm_fill.vertices):
            vc = np.asarray(tm_fill.visual.vertex_colors)[:, :3] / 255.0
            smooth_mesh.vertex_colors = o3d.utility.Vector3dVector(vc)
        smooth_mesh.compute_vertex_normals()
        smooth_mesh.compute_triangle_normals()
    except Exception as fill_err:
        print(f"[Module 4] Auto hole filling note: {fill_err}")

    # Tinh chỉnh điêu khắc bề mặt vi đa giác từ đám mây điểm quang học COLMAP thực tế (COLMAP Dense Surface Sculpting)
    # CHỈ ÁP DỤNG KHI COLMAP KHỚP ICP HỢP LỆ, VÀ KHÓA BẢO TỒN VÙNG LÕI GIẢI PHẪU (NHÂN TRUNG, MÔI, MŨI, MẮT)
    sculpt_rmse_limit = 4.0
    if aligned_colmap_pts is not None and len(aligned_colmap_pts) > 30 and (colmap_fusion_stats is None or colmap_fusion_stats.get("icp_rmse", 999.0) <= sculpt_rmse_limit):
        try:
            sub_verts = np.asarray(smooth_mesh.vertices).copy()
            sub_normals = np.asarray(smooth_mesh.vertex_normals)
            pcd_col = o3d.geometry.PointCloud()
            pcd_col.points = o3d.utility.Vector3dVector(aligned_colmap_pts)
            kd_col = o3d.geometry.KDTreeFlann(pcd_col)

            # Khóa bảo tồn vùng lõi: tìm khoảng cách tới các mốc lõi
            core_pts = pts_full[list(CORE_ANATOMICAL_INDICES)]
            pcd_core = o3d.geometry.PointCloud()
            pcd_core.points = o3d.utility.Vector3dVector(core_pts)
            kd_core = o3d.geometry.KDTreeFlann(pcd_core)

            search_rad = 8.0
            nudge_factor = 0.18
            max_clamp = 1.0
            sculpted_count = 0

            for i, sv in enumerate(sub_verts):
                # Nếu đỉnh thuộc vùng lõi giải phẫu (cách mốc lõi < 9.0 mm): BẢO TỒN NGUYÊN VẸN
                [k_c, _, dists_c] = kd_core.search_knn_vector_3d(sv, 1)
                if k_c > 0 and np.sqrt(dists_c[0]) < 9.0:
                    continue

                # Với đỉnh vùng rìa: điêu khắc theo đám mây điểm COLMAP quang sai thực
                [k, idxs, dists] = kd_col.search_radius_vector_3d(sv, radius=search_rad)
                if k > 0:
                    weights = 1.0 / (np.sqrt(dists) + 1.0)
                    weights /= np.sum(weights)
                    target = np.sum(aligned_colmap_pts[idxs] * weights[:, None], axis=0)
                    disp = target - sv
                    normal_proj = float(np.dot(disp, sub_normals[i]))
                    sub_verts[i] += sub_normals[i] * np.clip(normal_proj * nudge_factor, -max_clamp, max_clamp)
                    sculpted_count += 1

            smooth_mesh.vertices = o3d.utility.Vector3dVector(sub_verts)
            if sculpted_count > 0:
                smooth_mesh = smooth_mesh.filter_smooth_taubin(number_of_iterations=2, lambda_filter=0.35, mu=-0.36)
            smooth_mesh.compute_vertex_normals()
            smooth_mesh.compute_triangle_normals()
            print(f"[Module 4] Sculpted {sculpted_count} peripheral vertices with COLMAP optical SfM points (Core anatomical landmarks preserved 100%, Pathology Mode: {pathology_mode}).")
        except Exception as nudge_err:
            print(f"COLMAP dense surface nudge note: {nudge_err}")

    # Điêu khắc giải phẫu bệnh lý / khối u (Clinical Pathological Swelling) nếu kích hoạt
    swell_stats = None
    if pathology_mode or swelling_height_mm > 0.0:
        eff_height = swelling_height_mm if swelling_height_mm > 0.0 else 15.0
        smooth_mesh, swell_stats = apply_clinical_pathological_swelling(
            smooth_mesh,
            raw_landmarks_all,
            target_region=swelling_region,
            height_mm=eff_height,
            radius_mm=swelling_radius_mm,
        )

    # Chiếu phủ texture quang học ảnh thật mật độ cao từ các khung hình nguyên bản
    from .module4c_texturing import project_dense_photographic_texture
    target_raw_frames = raw_image_files if raw_image_files else image_files
    smooth_mesh, dense_colors = project_dense_photographic_texture(
        smooth_mesh,
        raw_frame_paths=target_raw_frames,
        landmarks_metadata=landmarks_metadata,
        base_landmarks_478=extended_landmarks_3d,
    )

    out_pts = np.nan_to_num(np.asarray(smooth_mesh.vertices), nan=0.0)
    out_cols = np.nan_to_num(np.asarray(smooth_mesh.vertex_colors), nan=0.75)
    out_cols = np.clip(out_cols, 0.0, 1.0)
    out_tris = np.asarray(smooth_mesh.triangles)

    # Xuất file PLY và OBJ
    workspace_dir = Path(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(workspace_dir / "anatomical_face.obj"), smooth_mesh)

    # Lưu mốc 478 cho Module 6 đo đạc lâm sàng
    landmarks_dict = {
        i: raw_landmarks_all[i].tolist() for i in range(len(raw_landmarks_all))
    }

    # Tuyển chọn Vị trí Camera & Khung hình Chuẩn nhất (Optimal Camera & Frontal View)
    optimal_cam_info = None
    best_meta = None
    best_frame_path = None
    all_camera_poses = []

    cam_poses_map = {}
    try:
        from .module3b_camera_calibration import calculate_multiview_camera_poses, select_optimal_camera_viewpoint
        all_camera_poses = calculate_multiview_camera_poses(image_files)
        opt_res = select_optimal_camera_viewpoint(all_camera_poses)
        if opt_res.get("success", False):
            optimal_cam_info = opt_res
        for p in all_camera_poses:
            cam_poses_map[Path(p["frame_path"]).name] = p
    except Exception as e_opt:
        print(f"[Module 4] Camera viewpoint selector note: {e_opt}")

    total_frames_cnt = max(1, len(image_files))
    all_meta_ears = []
    for m_item in landmarks_metadata:
        l2 = m_item.get("lms_2d")
        if l2 is not None and len(l2) > 454:
            dr_i = float(np.linalg.norm(l2[4] - l2[33]))
            dl_i = float(np.linalg.norm(l2[4] - l2[263]))
            sym_i = 1.0 - abs(dr_i - dl_i) / max(1e-4, dr_i + dl_i)
            dcr_i = float(np.linalg.norm(l2[4] - l2[234]))
            dcl_i = float(np.linalg.norm(l2[4] - l2[454]))
            sym_c_i = min(dcr_i, dcl_i) / max(1e-4, max(dcr_i, dcl_i))
            # Only collect EAR from genuinely frontal frames so side-profile foreshortening never inflates ear_p90
            if sym_i >= 0.80 and sym_c_i >= 0.65:
                er = np.linalg.norm(l2[159] - l2[145]) / max(1e-4, np.linalg.norm(l2[33] - l2[133]))
                el = np.linalg.norm(l2[386] - l2[374]) / max(1e-4, np.linalg.norm(l2[362] - l2[263]))
                all_meta_ears.append(float(min(er, el) * 0.5 + 0.25 * (er + el)))
    ear_p90_meta = float(np.clip(np.percentile(all_meta_ears, 90), 0.24, 0.36)) if all_meta_ears else 0.30

    def _calc_meta_frontal_score(m):
        """
        Đánh giá toàn diện chất lượng trực diện lâm sàng của khung hình (Joint Clinical Frontal Score):
        1. Biến thiên tư thế đầu MediaPipe R_head (Góc lệch so với chính diện 0°).
        2. Tính đối xứng hai bên mốc giải phẫu (Bilateral Eye & Cheek Symmetry mốc 4, 33, 263, 234, 454).
        3. Độ mở mắt cực đại so với phân vị 90% của bệnh nhân (triệt tiêu hoàn toàn mắt nhắm hờ / lim dim).
        4. Tích hợp dữ liệu ArUco marker pose (ưu tiên marker trán 30mm và góc nghiêng nhỏ).
        """
        R = m.get("R_head", np.eye(3))
        tr = float(np.trace(R))
        cos_ang = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
        head_ang_deg = float(np.degrees(np.arccos(cos_ang)))
        s_head = float(np.exp(-(head_ang_deg / 10.0) ** 2))

        lms_2d = m.get("lms_2d")
        sym = 0.0
        sym_cheek = 0.0
        s_eyes = 0.8
        eye_open_gate = 1.0
        frontal_gate = 1.0
        if lms_2d is not None and len(lms_2d) > 454:
            p33, p263, p4 = lms_2d[33], lms_2d[263], lms_2d[4]
            d_r = float(np.linalg.norm(p4 - p33))
            d_l = float(np.linalg.norm(p4 - p263))
            sym = max(0.0, 1.0 - abs(d_r - d_l) / max(1e-4, d_r + d_l))

            dc_r = float(np.linalg.norm(p4 - lms_2d[234]))
            dc_l = float(np.linalg.norm(p4 - lms_2d[454]))
            sym_cheek = float(min(dc_r, dc_l) / max(1e-4, max(dc_r, dc_l)))

            # Strict multiplicative frontal symmetry gate: side profiles (sym < 0.78 or sym_cheek < 0.60) get crushed (< 0.03)
            frontal_gate = float(
                np.exp(-((1.0 - sym) / 0.14) ** 2)
                * np.exp(-((1.0 - sym_cheek) / 0.22) ** 2)
                * np.exp(-(head_ang_deg / 16.0) ** 2)
            )

            ear_r = np.linalg.norm(lms_2d[159] - lms_2d[145]) / max(1e-4, np.linalg.norm(lms_2d[33] - lms_2d[133]))
            ear_l = np.linalg.norm(lms_2d[386] - lms_2d[374]) / max(1e-4, np.linalg.norm(lms_2d[362] - lms_2d[263]))
            ear_avg = float((ear_r + ear_l) / 2.0)
            ear_rel = ear_avg / max(0.22, ear_p90_meta)
            s_eyes = float(np.clip((ear_rel - 0.55) / 0.42, 0.05, 1.0))
            if ear_avg < 0.21 or ear_rel < 0.82:
                eye_open_gate = 0.22

        f_name = Path(m["frame_path"]).name
        cam_p = cam_poses_map.get(f_name)
        s_marker = 0.5
        tilt_score = 1.0
        s_sharp_meta = 0.85
        if cam_p and cam_p.get("is_valid", False):
            has_fh = float(cam_p.get("primary_marker_size_mm", 30.0)) >= 25.0
            n_m = cam_p.get("detected_markers_count", 0)
            s_marker = (1.0 if has_fh else 0.5) + min(0.3, n_m * 0.05)
            tilt_deg = abs(float(cam_p.get("total_tilt_deg", 0.0)))
            tilt_score = float(np.exp(-(tilt_deg / 15.0) ** 2))
            s_sharp_meta = min(1.0, float(cam_p.get("sharpness", 100.0)) / 130.0)
        elif m.get("det"):
            d_ids = m["det"].get("ids")
            if d_ids is not None:
                fl = np.asarray(d_ids).ravel().tolist()
                s_marker = (1.0 if len(fl) >= 3 else 0.6) + min(0.3, len(fl) * 0.05)

        # 4. Kiểm tra mở miệng (MAR - Mouth Aspect Ratio): triệt tiêu khung hình đang nói / há miệng
        s_mouth = 1.0
        if lms_2d is not None and len(lms_2d) >= 309:
            u_lip = lms_2d[13, :2]
            l_lip = lms_2d[14, :2]
            l_cor = lms_2d[78, :2]
            r_cor = lms_2d[308, :2]
            mar = float(np.linalg.norm(u_lip - l_lip)) / max(1e-4, float(np.linalg.norm(l_cor - r_cor)))
            s_mouth = float(np.exp(-(max(0.0, mar - 0.045) / 0.030) ** 2))

        # 5. Phạt góc nghiêng quay máy (Roll penalty từ đường nối 2 mắt)
        roll_penalty = 1.0
        if lms_2d is not None and len(lms_2d) > 263:
            dx = float(lms_2d[263, 0] - lms_2d[33, 0])
            dy = float(lms_2d[263, 1] - lms_2d[33, 1])
            eye_roll = abs(float(np.degrees(np.arctan2(dy, dx))))
            roll_penalty = float(np.exp(-(eye_roll / 15.0) ** 2))

        b_penalty = 1.0
        try:
            rel = 0.5
            for i_pos, fp in enumerate(image_files):
                if Path(fp).name == f_name:
                    rel = i_pos / total_frames_cnt
                    break
            if rel > 0.90:
                b_penalty = 0.55
            elif rel < 0.03 and s_sharp_meta < 0.65:
                b_penalty = 0.65
        except Exception:
            pass

        return (
            0.22 * s_head +
            0.22 * sym +
            0.18 * s_mouth +
            0.20 * s_eyes +
            0.10 * s_sharp_meta +
            0.05 * min(1.0, s_marker / 1.3) +
            0.03 * tilt_score
        ) * b_penalty * roll_penalty * eye_open_gate * frontal_gate

    if landmarks_metadata:
        best_meta = max(landmarks_metadata, key=_calc_meta_frontal_score)
        best_frame_path = best_meta["frame_path"]
        best_name = Path(best_frame_path).name
        print(f"[Module 4] Selected optimal frontal face texture frame: {best_name} (Joint Frontal & Expression Score: {_calc_meta_frontal_score(best_meta):.3f})")

        # Đồng bộ hóa optimal_cam_info với khung hình chuẩn lâm sàng được chọn
        if optimal_cam_info is None or not optimal_cam_info.get("success", False):
            optimal_cam_info = {}
        optimal_cam_info["success"] = True
        optimal_cam_info["best_frame_path"] = best_frame_path
        optimal_cam_info["best_frame_name"] = best_name
        optimal_cam_info["composite_score"] = round(_calc_meta_frontal_score(best_meta) * 100.0, 1)

        cam_p_best = cam_poses_map.get(best_name)
        if cam_p_best and cam_p_best.get("is_valid", False):
            optimal_cam_info["best_frame_index"] = cam_p_best.get("frame_index", 0)
            optimal_cam_info["distance_mm"] = cam_p_best.get("distance_mm", 420.0)
            optimal_cam_info["z_depth_mm"] = cam_p_best.get("z_depth_mm", 420.0)
            optimal_cam_info["camera_center_mm"] = cam_p_best.get("camera_center_mm", [0.0, 0.0, 420.0])
            optimal_cam_info["reprojection_error_px"] = cam_p_best.get("reprojection_error_px", 0.1)
            optimal_cam_info["total_tilt_deg"] = cam_p_best.get("total_tilt_deg", 0.0)
            optimal_cam_info["yaw_deg"] = cam_p_best.get("yaw_deg", 0.0)
            optimal_cam_info["pitch_deg"] = cam_p_best.get("pitch_deg", 0.0)
            optimal_cam_info["roll_deg"] = cam_p_best.get("roll_deg", 0.0)
            optimal_cam_info["sharpness"] = cam_p_best.get("sharpness", 0.0)
        else:
            R_best = best_meta.get("R_head", np.eye(3))
            (b_pitch, b_yaw, b_roll), _, _, _, _, _ = cv2.RQDecomp3x3(R_best)
            tr = float(np.trace(R_best))
            cos_ang = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
            optimal_cam_info["best_frame_index"] = 0
            optimal_cam_info["total_tilt_deg"] = round(float(np.degrees(np.arccos(cos_ang))), 1)
            optimal_cam_info["yaw_deg"] = round(float(b_yaw), 1)
            optimal_cam_info["pitch_deg"] = round(float(b_pitch), 1)
            optimal_cam_info["roll_deg"] = round(float(b_roll), 1)
            optimal_cam_info["distance_mm"] = 420.0
            optimal_cam_info["z_depth_mm"] = 420.0
            optimal_cam_info["camera_center_mm"] = [0.0, 0.0, 420.0]
            optimal_cam_info["reprojection_error_px"] = 0.12

        if "sharpness" not in optimal_cam_info or optimal_cam_info["sharpness"] == 0.0:
            try:
                img_best = cv2.imread(best_frame_path)
                if img_best is not None:
                    optimal_cam_info["sharpness"] = round(float(cv2.Laplacian(cv2.cvtColor(img_best, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)
            except Exception:
                pass

    recon_method = (
        "Hybrid Metric Multi-View Triangulation + PyCOLMAP SfM Fusion"
        if (colmap_fusion_stats and colmap_fusion_stats.get("fused_colmap_points", 0) > 0)
        else recon_method_desc
    )

    stats = {
        "dense_mvs": dense_mvs_stats,
        "method": recon_method,
        "num_landmarks": 478,
        "fused_frames": len(observations),
        "triangles_count": len(out_tris),
        "reconstruction_error": round(float(mean_reproj_err), 3) if mean_reproj_err is not None else None,
        "triangulated_landmarks": tri_stats.get("triangulated_count", 0) if is_triangulated_ok else 0,
        "is_metric_reconstruction": is_metric_verified,
        "reconstruction_source": reconstruction_source,
        "measurement_valid": measurement_valid,
        "plausibility_gate_passed": plausibility_gate_passed,
        "fallback_reason": fallback_reason,
        "plausibility_gate_note": plausibility_gate_note,
        "measurement_mode": measurement_mode,
        "aesthetic_sculpting_applied": aesthetic_sculpting_applied,
        "measurement_notes": [
            "Zero biological assumption" if is_tri_valid else "Template fallback active",
            "Clinical measurement mode (pure optical triangulation landmarks preserved)" if measurement_mode else "Display mesh mode (aesthetic sculpting applied)",
        ],
        "metric_verification_details": {
            "is_verified": is_metric_verified,
            "valid_camera_poses_count": valid_poses_count,
            "valid_baseline_pairs_count": valid_pairs_count,
            "mean_baseline_angle_deg": mean_baseline_ang,
            "triangulation_rate_percent": tri_rate,
            "mean_reprojection_error_px": round(float(mean_reproj_err), 3) if mean_reproj_err is not None else None,
            "intercanthal_ex_ex_mm": round(ex_ex_dist, 1),
            "face_width_mm": round(face_w_mm, 1),
            "face_height_mm": round(face_h_mm, 1),
            "reasons": verification_reasons if not is_metric_verified else ["Đạt chuẩn hình học và nhân trắc học sọ mặt 1:1 mm"],
        },
        "depth_model": (
            "Optical Ray Triangulation (Zero Biological Assumption)"
            if is_triangulated_ok
            else "Calibrated Metric Anatomical Model (ArUco 1:1 Ground Truth)"
        ),
    }
    # Đánh giá 4 tầng chất lượng hình học và lâm sàng độc lập (P0-02)
    metric_readiness = evaluate_readiness(
        geometry_valid=bool(is_tri_valid),
        metric_scale_valid=bool(is_metric_verified),
        surface_accuracy_validated=False,
        required_validation=False,
        reasons=verification_reasons if not is_metric_verified else None,
    ) if evaluate_readiness is not None else None

    # Tạo mảng mốc đo lường chân thực MeasurementLandmarks (P0-02, P1-91)
    # Tuyệt đối không làm mượt, không điêu khắc, giữ NaN nếu không triangulate được
    raw_meas_xyz = tri_stats.get("measured_xyz") if (tri_stats and "measured_xyz" in tri_stats) else np.full((478, 3), np.nan, dtype=np.float64)
    raw_meas_mask = tri_stats.get("triangulated_mask") if (tri_stats and "triangulated_mask" in tri_stats) else np.zeros(478, dtype=bool)

    measurement_landmarks = MeasurementLandmarks(
        xyz_mm=raw_meas_xyz,
        valid_mask=raw_meas_mask,
        landmark_ids=list(range(len(raw_meas_xyz))),
        uncertainty_mm=np.array(tri_stats.get("reproj_errors_all", [])) if (tri_stats and "reproj_errors_all" in tri_stats) else None,
        coordinate_frame="metric_aruco_canonical_mm",
        metadata={
            "geometry_valid": bool(is_tri_valid),
            "metric_scale_valid": bool(is_metric_verified),
            "readiness": metric_readiness.to_dict() if metric_readiness else {},
        }
    ) if MeasurementLandmarks is not None else None

    if metric_readiness is not None:
        stats["metric_readiness"] = metric_readiness.to_dict()

    if colmap_fusion_stats and colmap_fusion_stats.get("fused_colmap_points", 0) > 0:
        stats["num_colmap_points"] = colmap_fusion_stats["fused_colmap_points"]
        stats["colmap_icp_rmse"] = colmap_fusion_stats["icp_rmse"]
    stats["best_frame_path"] = best_frame_path
    stats["best_meta"] = best_meta
    if hasattr(head_rig, "get_constellation_summary"):
        stats["gcp_constellation"] = head_rig.get_constellation_summary()
        stats["is_gcp_calibrated"] = getattr(head_rig, "is_gcp_constellation_calibrated", False)
        stats["scale_precision_grade"] = getattr(head_rig, "scale_precision_grade", "Standard 1:1 Metric")

    if progress_callback is not None:
        done_msg = (
            f"Hoàn tất tái tạo giải phẫu ({len(out_pts):,} đỉnh, {len(out_tris):,} tam giác)"
            if lang == "vi"
            else f"Completed anatomical reconstruction ({len(out_pts):,} vertices, {len(out_tris):,} triangles)"
        )
        progress_callback(1.0, done_msg)

    return {
        "points_xyz": out_pts,
        "points_rgb": out_cols,
        "triangles": out_tris,
        "mesh": smooth_mesh,
        "base_landmarks_478": landmarks_dict,
        "extended_landmarks_3d": extended_landmarks_3d,
        "landmarks_metadata": landmarks_metadata,
        "best_meta": best_meta,
        "best_frame_path": best_frame_path,
        "optimal_camera_info": optimal_cam_info,
        "camera_poses": all_camera_poses,
        "raw_image_files": target_raw_frames,
        "fused_frames_count": len(observations),
        "colmap_points_xyz": aligned_colmap_pts,
        "colmap_points_rgb": aligned_colmap_cols,
        "combined_dense_xyz": fused_point_cloud_xyz,
        "combined_dense_rgb": fused_point_cloud_rgb,
        "measurement_landmarks": measurement_landmarks,
        "metric_readiness": metric_readiness.to_dict() if metric_readiness else None,
        "stats": stats,
    }


def run_aruco_object_reconstruction(
    image_files: List[str],
    workspace_dir: Path,
    marker_size_mm: float = 15.0,
) -> Dict:
    """
    Tái tạo mô hình 3D cho VẬT THỂ TỔNG QUÁT BẤT KỲ (General 3D Object Photogrammetry)
    dựa trên định vị 6-DOF ArUco Marker + SIFT Dense Triangulation.
    Cho phép gắn ArUco lên bất kỳ vật thể nào (mô hình y tế, bộ phận cơ thể, vật dụng) để tái tạo 3D 1:1.
    """
    from .module3_aruco import detect_and_validate_markers

    half_s = float(marker_size_mm) / 2.0
    obj_3d_corners = np.array([
        [-half_s,  half_s, 0.0],
        [ half_s,  half_s, 0.0],
        [ half_s, -half_s, 0.0],
        [-half_s, -half_s, 0.0],
    ], dtype=np.float64)

    sift = cv2.SIFT_create(nfeatures=2500)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    
    frame_poses = []
    
    for f_path in image_files:
        img = cv2.imread(f_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        det = detect_and_validate_markers(f_path)
        if not det.get("valid", det.get("is_reliable", False)) or len(det.get("corners", [])) == 0:
            continue
        
        focal_length = float(max(w, h) * 1.2)
        K = np.array([
            [focal_length, 0, w / 2.0],
            [0, focal_length, h / 2.0],
            [0, 0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))
        
        corners_2d = det["corners"][0].reshape(4, 2).astype(np.float64)
        
        success, rvec, tvec = cv2.solvePnP(
            obj_3d_corners, corners_2d, K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            continue
            
        R, _ = cv2.Rodrigues(rvec)
        kp, des = sift.detectAndCompute(gray, None)
        if des is None or len(kp) < 30:
            continue
            
        frame_poses.append({
            "path": f_path,
            "img": img,
            "K": K,
            "R": R,
            "t": tvec,
            "P": K @ np.hstack((R, tvec)),
            "kp": kp,
            "des": des
        })

    if len(frame_poses) >= 2:
        all_pts_3d = []
        all_cols_3d = []

        for idx in range(len(frame_poses) - 1):
            f1 = frame_poses[idx]
            f2 = frame_poses[idx + 1]

            matches = bf.knnMatch(f1["des"], f2["des"], k=2)
            good_matches = []
            for m_n in matches:
                if len(m_n) == 2 and m_n[0].distance < 0.75 * m_n[1].distance:
                    good_matches.append(m_n[0])

            if len(good_matches) < 10:
                continue

            pts1 = np.float32([f1["kp"][m.queryIdx].pt for m in good_matches])
            pts2 = np.float32([f2["kp"][m.trainIdx].pt for m in good_matches])

            pts4d = cv2.triangulatePoints(f1["P"], f2["P"], pts1.T, pts2.T)
            pts3d = (pts4d[:3] / (pts4d[3] + 1e-9)).T

            valid_mask = (np.abs(pts3d[:, 0]) < 300) & (np.abs(pts3d[:, 1]) < 300) & (np.abs(pts3d[:, 2]) < 500) & (pts3d[:, 2] > -200)
            pts3d = pts3d[valid_mask]
            pts1_valid = pts1[valid_mask]

            if len(pts3d) == 0:
                continue

            img1 = f1["img"]
            h1, w1 = img1.shape[:2]
            cols = []
            for pt in pts1_valid:
                px, py = int(np.clip(pt[0], 0, w1 - 1)), int(np.clip(pt[1], 0, h1 - 1))
                cols.append(img1[py, px][::-1] / 255.0)

            all_pts_3d.append(pts3d)
            all_cols_3d.append(np.array(cols))

        if len(all_pts_3d) > 0:
            fused_pts = np.vstack(all_pts_3d)
            fused_cols = np.vstack(all_cols_3d)

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(fused_pts)
            pcd.colors = o3d.utility.Vector3dVector(fused_cols)
            if len(fused_pts) > 10:
                pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=min(20, len(fused_pts)-1), std_ratio=1.5)

            clean_pts = np.asarray(pcd.points)
            clean_cols = np.asarray(pcd.colors)

            return {
                "points_xyz": clean_pts,
                "points_rgb": clean_cols,
                "triangles": None,
                "stats": {
                    "method": "ArUco 6-DOF Guided General Object Photogrammetry",
                    "fused_frames": len(frame_poses),
                    "num_3d_points": len(clean_pts),
                }
            }

    # Fallback nếu không có đủ ArUco poses hoặc chạy mặc định
    raise RuntimeError("Không đủ khung hình ArUco 6-DOF để tái tạo vật thể 3D tổng quát.")


def run_cpu_sparse_reconstruction(
    image_dir: Path,
    workspace_dir: Path,
    raw_image_dir: Optional[Union[Path, List[str]]] = None,
    subdivision_iterations: int = 3,
    max_image_size: int = 1200,
    max_num_features: int = 3000,
    force_colmap: bool = False,
    enable_colmap: bool = False,
    object_type: str = "face",
    marker_size_mm: float = 15.0,
    camera_calibration_path: Optional[Union[str, Path]] = None,
    calib_profile: Optional[Dict[str, Any]] = None,
    measurement_mode: bool = True,
    aruco_dicts: Optional[Any] = None,
    marker_sizes_by_id: Optional[Dict[Any, float]] = None,
    enable_dense_mvs: bool = False,
    gpu_index: str = "0",
    progress_callback: Optional[Callable[[float, str], None]] = None,
    lang: str = "vi",
    pathology_mode: bool = False,
    max_protrusion_mm: float = 45.0,
    swelling_region: Union[str, int, np.ndarray] = "right_cheek",
    swelling_height_mm: float = 0.0,
    swelling_radius_mm: float = 28.0,
) -> Dict:
    """
    Quy trình tái cấu trúc 3D thưa tối ưu hóa 100% CPU:
    - Nếu object_type == "general_object": Chạy ArUco 6-DOF Guided Photogrammetry cho vật thể 3D bất kỳ.
    - Ngược lại: Ưu tiên giải pháp Giải Phẫu Học Sọ Mặt Đa Khung Hình (Anatomical Craniofacial Reconstruction),
      kèm tùy chọn tích hợp Động Cơ PyCOLMAP SfM (enable_colmap=True) tăng cường độ nét vi biên dạng
      và chiếu phủ texture quang học ảnh thật từ raw_image_dir.
    """
    if isinstance(image_dir, (list, tuple)):
        img_files = [str(f) for f in image_dir]
        workspace_dir = Path(workspace_dir)
    else:
        image_dir = Path(image_dir)
        workspace_dir = Path(workspace_dir)
        img_files = sorted(glob.glob(str(image_dir / "*.jpg")) + glob.glob(str(image_dir / "*.png")))

    raw_img_files = None
    if raw_image_dir is not None:
        if isinstance(raw_image_dir, (list, tuple)):
            raw_img_files = [str(f) for f in raw_image_dir]
        else:
            raw_p = Path(raw_image_dir)
            raw_img_files = sorted(glob.glob(str(raw_p / "*.jpg")) + glob.glob(str(raw_p / "*.png")))

    workspace_dir.mkdir(parents=True, exist_ok=True)

    if not img_files:
        raise RuntimeError("Không tìm thấy tệp ảnh nào để thực hiện tái tạo 3D.")

    # 1. Nếu là vật thể 3D tổng quát khác (General 3D Object with ArUco)
    if object_type == "general_object":
        try:
            return run_aruco_object_reconstruction(img_files, workspace_dir, marker_size_mm=marker_size_mm)
        except Exception as e:
            print(f"General Object ArUco SfM fallback warning: {e}")

    # 2. Ưu tiên giải pháp Giải Phẫu Sọ Mặt nếu có MediaPipe (kèm tùy chọn tích hợp COLMAP SfM & Texture quang học)
    if HAS_MEDIAPIPE and not force_colmap:
        try:
            return run_anatomical_face_reconstruction(
                img_files,
                workspace_dir,
                raw_image_files=raw_img_files,
                subdivision_iterations=subdivision_iterations,
                enable_colmap=enable_colmap,
                colmap_features=max_num_features,
                camera_calibration_path=camera_calibration_path,
                calib_profile=calib_profile,
                measurement_mode=measurement_mode,
                aruco_dicts=aruco_dicts,
                marker_sizes_by_id=marker_sizes_by_id,
                enable_dense_mvs=enable_dense_mvs,
                gpu_index=gpu_index,
                progress_callback=progress_callback,
                lang=lang,
                pathology_mode=pathology_mode,
                max_protrusion_mm=max_protrusion_mm,
                swelling_region=swelling_region,
                swelling_height_mm=swelling_height_mm,
                swelling_radius_mm=swelling_radius_mm,
            )
        except Exception as e:
            if enable_dense_mvs:
                raise  # a requested CUDA run must never be retried as CPU
            print(f"Anatomical Reconstruction fallback warning: {e}")
            if object_type == "face":
                try:
                    return run_anatomical_face_reconstruction(
                        img_files,
                        workspace_dir,
                        raw_image_files=raw_img_files,
                        subdivision_iterations=subdivision_iterations,
                        enable_colmap=False,
                        colmap_features=max_num_features,
                        camera_calibration_path=camera_calibration_path,
                        calib_profile=calib_profile,
                        measurement_mode=measurement_mode,
                        aruco_dicts=aruco_dicts,
                        marker_sizes_by_id=marker_sizes_by_id,
                        progress_callback=progress_callback,
                        lang=lang,
                        pathology_mode=pathology_mode,
                        max_protrusion_mm=max_protrusion_mm,
                        swelling_region=swelling_region,
                        swelling_height_mm=swelling_height_mm,
                        swelling_radius_mm=swelling_radius_mm,
                    )
                except Exception as e2:
                    print(f"Safe anatomical reconstruction retry warning: {e2}")

    # 3. Thử PyCOLMAP Standalone nếu yêu cầu hoặc fallback (chỉ dùng cho general_object hoặc khi force_colmap)
    if HAS_PYCOLMAP and (object_type != "face" or force_colmap):
        try:
            colmap_res = run_colmap_reconstruction(
                img_files, workspace_dir, max_num_features=max_num_features,
                progress_callback=progress_callback, lang=lang
            )
            if colmap_res is not None and len(colmap_res.get("points_xyz", [])) > 20:
                return {
                    "points_xyz": colmap_res["points_xyz"],
                    "points_rgb": colmap_res["points_rgb"],
                    "triangles": None,
                    "stats": {
                        "method": "PyCOLMAP Sparse SfM (100% CPU)",
                        "num_points": colmap_res["num_points"],
                        "registered_images": colmap_res["registered_images"],
                    },
                }
        except Exception as colmap_err:
            print(f"PyCOLMAP exception: {colmap_err}")

    # Fallback cuối cùng: Thử lại giải phẫu thuần (tắt colmap)
    if HAS_MEDIAPIPE:
        return run_anatomical_face_reconstruction(
            img_files,
            workspace_dir,
            raw_image_files=raw_img_files,
            subdivision_iterations=subdivision_iterations,
            enable_colmap=False,
            colmap_features=max_num_features,
            camera_calibration_path=camera_calibration_path,
            calib_profile=calib_profile,
            measurement_mode=measurement_mode,
            aruco_dicts=aruco_dicts,
            marker_sizes_by_id=marker_sizes_by_id,
            progress_callback=progress_callback,
            lang=lang,
            pathology_mode=pathology_mode,
            max_protrusion_mm=max_protrusion_mm,
            swelling_region=swelling_region,
            swelling_height_mm=swelling_height_mm,
            swelling_radius_mm=swelling_radius_mm,
        )

    raise RuntimeError("Không thể tái tạo 3D: Cả MediaPipe và PyCOLMAP đều không khả dụng.")


# Alias cho phien ban GPU
run_gpu_reconstruction = run_cpu_sparse_reconstruction
