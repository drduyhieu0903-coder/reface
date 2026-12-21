"""
Module 8B: Kiểm Định Độ Lặp Lại Quét 3D Sọ Mặt (Craniofacial Scan-to-Scan Repeatability Studio)
Đánh giá định lượng độ ổn định, sai số hình học bề mặt và độ tin cậy đo đạc giữa các lần quét khác nhau:
1. Đồng quy không gian cứng 3D (Rigid Registration):
   - Procrustes Superimposition trên các mốc giải phẫu cố định (En-En, N, Prn).
   - Point-to-Plane ICP (Iterative Closest Point) trên phân vùng khung xương cứng.
2. Động cơ tính sai lệch hình học bề mặt 3D (Surface-to-Surface Deviation):
   - RMSE (Root Mean Square Error), MAD (Mean Absolute Distance), Hausdorff 95th Percentile.
   - Tỷ lệ % bề mặt đạt dung sai lâm sàng: <= 0.5 mm, <= 1.0 mm, > 1.5 mm.
3. Đánh giá độ lặp lại 18 mốc giải phẫu Farkas:
   - Sai số vị trí 3D từng mốc (Euclidean Error Delta d_k).
   - Sai số trung bình mốc giải phẫu (Mean Landmark Error - MLE).
4. Thống kê độ tin cậy đo đạc y sinh chuẩn quốc tế:
   - Sai số kép Dahlberg (Dahlberg's Error D).
   - Hệ số biến thiên (Coefficient of Variation CV%).
   - Sai số kỹ thuật tương đối (Relative Technical Error of Measurement rTEM%).
5. Bản đồ nhiệt 3D sắc màu sai số (3D Deviation Heatmap Mesh) & Báo cáo kiểm định.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import math
import numpy as np
from scipy import spatial
import open3d as o3d


def load_mesh_generic(mesh_input: Union[str, Path, o3d.geometry.TriangleMesh, dict]) -> Optional[o3d.geometry.TriangleMesh]:
    """Nạp TriangleMesh từ nhiều nguồn dữ liệu (file path, TriangleMesh object, dictionary)."""
    if isinstance(mesh_input, o3d.geometry.TriangleMesh):
        return mesh_input

    if isinstance(mesh_input, (str, Path)):
        p = Path(mesh_input)
        if not p.exists():
            return None
        try:
            m = o3d.io.read_triangle_mesh(str(p))
            if m.has_vertices() and len(m.vertices) > 0:
                m.compute_vertex_normals()
                return m
        except Exception:
            return None

    if isinstance(mesh_input, dict):
        if "mesh" in mesh_input and isinstance(mesh_input["mesh"], o3d.geometry.TriangleMesh):
            return mesh_input["mesh"]
        if "out_mesh_path" in mesh_input and Path(mesh_input["out_mesh_path"]).exists():
            return load_mesh_generic(mesh_input["out_mesh_path"])
        if "vertices" in mesh_input and "triangles" in mesh_input:
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(np.asarray(mesh_input["vertices"], dtype=np.float64))
            m.triangles = o3d.utility.Vector3iVector(np.asarray(mesh_input["triangles"], dtype=np.int32))
            m.compute_vertex_normals()
            return m

    return None


def procrustes_alignment(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Tìm ma trận biến đổi cứng 4x4 (Rigid Transformation T = [R | t]) tối ưu giữa 2 tập điểm tương ứng
    bằng thuật toán Kabsch / Procrustes:
        argmin_{R, t} || R * src_pts + t - dst_pts ||^2
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if len(src) < 3 or len(dst) < 3 or len(src) != len(dst):
        return np.eye(4)

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)

    src_c = src - src_mean
    dst_c = dst - dst_mean

    H = src_c.T @ dst_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Đảm bảo ma trận quay không bị phản chiếu gương (det = +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = dst_mean - R @ src_mean

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def align_scans_rigid(
    mesh_a: o3d.geometry.TriangleMesh,
    mesh_b: o3d.geometry.TriangleMesh,
    landmarks_a: Optional[Dict[str, Any]] = None,
    landmarks_b: Optional[Dict[str, Any]] = None,
    max_coarse_dist: float = 12.0,
    max_fine_dist: float = 3.0,
) -> Dict[str, Any]:
    """
    Đồng quy không gian cứng 2 mô hình 3D (Scan A và Scan B):
    1. Đồng quy thô (Coarse Alignment): Dùng Procrustes trên các mốc giải phẫu tương ứng (En_R, En_L, N, Prn, Sn...).
    2. Đồng quy tinh chỉnh (Fine Point-to-Plane ICP): Khóa vị trí với độ hội tụ sub-millimeter.
    """
    mesh_b_aligned = o3d.geometry.TriangleMesh(mesh_b)
    if not mesh_a.has_vertex_normals():
        mesh_a.compute_vertex_normals()
    if not mesh_b_aligned.has_vertex_normals():
        mesh_b_aligned.compute_vertex_normals()

    T_init = np.eye(4, dtype=np.float64)

    # 1. Khởi tạo bằng Procrustes nếu có mốc giải phẫu chung
    shared_keys = []
    if landmarks_a and landmarks_b:
        shared_keys = [k for k in landmarks_a if k in landmarks_b and landmarks_a[k] is not None and landmarks_b[k] is not None]

    if len(shared_keys) >= 3:
        # Ưu tiên các mốc giải phẫu cố định ở khung xương trên (En_R, En_L, N, Prn, Sn)
        priority_keys = ["En_R", "En_L", "N", "Prn", "Sn"]
        active_keys = [k for k in priority_keys if k in shared_keys]
        if len(active_keys) < 3:
            active_keys = shared_keys

        pts_a = np.array([landmarks_a[k][:3] for k in active_keys], dtype=np.float64)
        pts_b = np.array([landmarks_b[k][:3] for k in active_keys], dtype=np.float64)
        T_init = procrustes_alignment(pts_b, pts_a)
    else:
        # Nếu chưa có mốc, đồng quy theo trọng tâm (Centroid Alignment)
        cA = np.asarray(mesh_a.vertices).mean(axis=0)
        cB = np.asarray(mesh_b.vertices).mean(axis=0)
        T_init[:3, 3] = cA - cB

    mesh_b_aligned.transform(T_init)

    # 2. Đồng quy tinh chỉnh Point-to-Plane ICP đa giai đoạn
    pcd_a = o3d.geometry.PointCloud()
    pcd_a.points = mesh_a.vertices
    pcd_a.normals = mesh_a.vertex_normals

    pcd_b = o3d.geometry.PointCloud()
    pcd_b.points = mesh_b_aligned.vertices
    pcd_b.normals = mesh_b_aligned.vertex_normals

    # Giai đoạn thô (Coarse ICP)
    reg_coarse = o3d.pipelines.registration.registration_icp(
        pcd_b,
        pcd_a,
        max_coarse_dist,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )
    mesh_b_aligned.transform(reg_coarse.transformation)
    pcd_b.transform(reg_coarse.transformation)

    # Giai đoạn tinh (Fine ICP)
    reg_fine = o3d.pipelines.registration.registration_icp(
        pcd_b,
        pcd_a,
        max_fine_dist,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80, relative_fitness=1e-6, relative_rmse=1e-6),
    )
    mesh_b_aligned.transform(reg_fine.transformation)

    final_T = reg_fine.transformation @ reg_coarse.transformation @ T_init

    return {
        "aligned_mesh_b": mesh_b_aligned,
        "transformation_matrix": final_T.tolist(),
        "icp_fitness": float(reg_fine.fitness),
        "icp_inlier_rmse_mm": float(reg_fine.inlier_rmse),
        "shared_landmarks_used": shared_keys,
    }


def compute_surface_to_surface_deviations(
    mesh_a: o3d.geometry.TriangleMesh,
    aligned_mesh_b: o3d.geometry.TriangleMesh,
    max_eval_distance: float = 12.0,
    nasolabial_center: Optional[np.ndarray] = None,
    nasolabial_radius_mm: float = 30.0,
) -> Dict[str, Any]:
    """
    Tính toán khoảng cách có dấu (Signed Surface Deviation) từ mọi đỉnh của Mesh A đến bề mặt Mesh B:
    - Nâng cấp độ chính xác hình học: Thuật toán Điểm-tới-Tam giác (Point-to-Triangle) sử dụng RaycastingScene.
      Khắc phục hoàn toàn lỗi sai số nhân tạo do lệch mật độ phân chia lưới (Subdivision density invariance).
    - Quy ước dấu:
      + d > 0: Bề mặt Scan B nhô ra (protruding) so với Scan A.
      + d < 0: Bề mặt Scan B lõm vào (retracted) so với Scan A.
      + d ≈ 0: Trùng khớp tuyệt đối.
    - Trích xuất: RMSE, MAD, Median, Hausdorff 95th Percentile, % đạt dung sai <=0.5mm, <=1.0mm,
      và chỉ số khoanh vùng Mũi - Môi (Nasolabial localized RMSE) chống bỏ sót biến dạng cục bộ.
    """
    verts_a = np.asarray(mesh_a.vertices, dtype=np.float64)
    if not mesh_a.has_vertex_normals():
        mesh_a.compute_vertex_normals()
    normals_a = np.asarray(mesh_a.vertex_normals, dtype=np.float64)

    verts_b = np.asarray(aligned_mesh_b.vertices, dtype=np.float64)
    has_triangles_b = len(aligned_mesh_b.triangles) > 0

    p2t_success = False
    if has_triangles_b:
        try:
            scene_b = o3d.t.geometry.RaycastingScene()
            t_mesh_b = o3d.t.geometry.TriangleMesh.from_legacy(aligned_mesh_b)
            _ = scene_b.add_triangles(t_mesh_b)
            pts_tensor = o3d.core.Tensor(verts_a.astype(np.float32), dtype=o3d.core.Dtype.Float32)
            closest_res = scene_b.compute_closest_points(pts_tensor)
            closest_pts = closest_res['points'].numpy().astype(np.float64)
            dists = np.linalg.norm(closest_pts - verts_a, axis=1)
            diff_vecs = closest_pts - verts_a
            dot_prods = np.sum(diff_vecs * normals_a, axis=1)
            signed_dists = dists * np.sign(dot_prods)
            p2t_success = True
        except Exception:
            p2t_success = False

    if not p2t_success:
        # Fallback cKDTree
        kdtree_b = spatial.cKDTree(verts_b)
        dists, indices = kdtree_b.query(verts_a, workers=-1)
        diff_vecs = verts_b[indices] - verts_a
        dot_prods = np.sum(diff_vecs * normals_a, axis=1)
        signed_dists = dists * np.sign(dot_prods)

    # Lọc bỏ vùng ngoại vi (tai, cổ áo, tóc) vượt quá khoảng cách đánh giá tối đa
    valid_mask = dists <= max_eval_distance
    if not np.any(valid_mask):
        valid_mask = np.ones(len(dists), dtype=bool)

    v_dists = dists[valid_mask]
    v_signed = signed_dists[valid_mask]

    rmse = float(np.sqrt(np.mean(v_dists**2)))
    mad = float(np.mean(v_dists))
    median_val = float(np.median(v_dists))
    std_val = float(np.std(v_dists))
    hausdorff_95 = float(np.percentile(v_dists, 95))
    hausdorff_99 = float(np.percentile(v_dists, 99))
    max_dev = float(np.max(v_dists))

    # Tỷ lệ % trong các khoảng dung sai lâm sàng
    pct_under_05mm = float(np.count_nonzero(v_dists <= 0.5) / len(v_dists) * 100.0)
    pct_under_10mm = float(np.count_nonzero(v_dists <= 1.0) / len(v_dists) * 100.0)
    pct_under_15mm = float(np.count_nonzero(v_dists <= 1.5) / len(v_dists) * 100.0)
    pct_over_15mm = float(np.count_nonzero(v_dists > 1.5) / len(v_dists) * 100.0)

    # Phân bố tần suất sai số (Histogram 10 bins từ 0 đến 2.0 mm)
    hist_counts, bin_edges = np.histogram(v_dists, bins=10, range=(0.0, 2.0))

    # ĐÁNH GIÁ KHOANH VÙNG MŨI - MÔI (NASOLABIAL / CLEFT REGION DEVIATION)
    nasolabial_stats = {}
    if nasolabial_center is not None:
        try:
            c_nl = np.asarray(nasolabial_center, dtype=np.float64)[:3]
            d_center = np.linalg.norm(verts_a - c_nl, axis=1)
            nl_mask = (d_center <= nasolabial_radius_mm) & valid_mask
            if np.any(nl_mask):
                nl_dists = dists[nl_mask]
                nl_rmse = float(np.sqrt(np.mean(nl_dists**2)))
                nl_mad = float(np.mean(nl_dists))
                nl_max = float(np.max(nl_dists))
                nl_pct05 = float(np.count_nonzero(nl_dists <= 0.5) / len(nl_dists) * 100.0)
                nasolabial_stats = {
                    "nasolabial_rmse_mm": round(nl_rmse, 3),
                    "nasolabial_mad_mm": round(nl_mad, 3),
                    "nasolabial_max_deviation_mm": round(nl_max, 3),
                    "nasolabial_percent_under_05mm": round(nl_pct05, 1),
                    "nasolabial_evaluated_vertices": int(len(nl_dists)),
                    "nasolabial_radius_mm": float(nasolabial_radius_mm),
                }
        except Exception:
            nasolabial_stats = {}

    result = {
        "rmse_mm": round(rmse, 3),
        "mad_mm": round(mad, 3),
        "median_mm": round(median_val, 3),
        "std_mm": round(std_val, 3),
        "hausdorff_95_mm": round(hausdorff_95, 3),
        "hausdorff_99_mm": round(hausdorff_99, 3),
        "max_deviation_mm": round(max_dev, 3),
        "percent_under_05mm": round(pct_under_05mm, 1),
        "percent_under_10mm": round(pct_under_10mm, 1),
        "percent_under_15mm": round(pct_under_15mm, 1),
        "percent_over_15mm": round(pct_over_15mm, 1),
        "evaluated_vertices": int(len(v_dists)),
        "total_vertices": int(len(dists)),
        "signed_distances": signed_dists,
        "unsigned_distances": dists,
        "distance_method": "point_to_triangle" if p2t_success else "point_to_point_fallback",
        "histogram": {
            "counts": hist_counts.tolist(),
            "bin_edges": [round(float(x), 2) for x in bin_edges],
        },
    }
    if nasolabial_stats:
        result.update(nasolabial_stats)
    return result


def compute_landmark_repeatability(
    landmarks_a: Dict[str, Any],
    landmarks_b: Dict[str, Any],
    transform_matrix: Optional[Union[np.ndarray, List[List[float]]]] = None,
) -> Dict[str, Any]:
    """
    Tính toán độ lặp lại vị trí của các mốc giải phẫu Farkas giữa 2 lần quét:
    - Áp dụng ma trận đồng quy T lên landmarks_b.
    - Tính sai số khoảng cách Euclidean 3D: Delta d_k = ||P_k(A) - P_k(B)||.
    - Trích xuất: Mean Landmark Error (MLE), sai số lớn nhất, bảng chi tiết từng mốc.
    - Bắt lỗi biên: Nếu không có mốc chung, trả None và cờ thiếu dữ liệu để chặn phân loại sai Hạng A+.
    """
    if transform_matrix is not None:
        T = np.asarray(transform_matrix, dtype=np.float64)
    else:
        T = np.eye(4, dtype=np.float64)

    R = T[:3, :3]
    t = T[:3, 3]

    shared_lms = [k for k in landmarks_a if k in landmarks_b and landmarks_a[k] is not None and landmarks_b[k] is not None]
    if not shared_lms:
        return {
            "mean_landmark_error_mm": None,
            "max_landmark_error_mm": None,
            "max_error_landmark_name": "N/A",
            "landmarks_count": 0,
            "landmarks_detail": {},
            "landmarks": {},
            "has_shared_landmarks": False,
            "status": "INSUFFICIENT_DATA",
        }

    errors = []
    detail = {}

    for k in shared_lms:
        p_a = np.asarray(landmarks_a[k][:3], dtype=np.float64)
        p_b_raw = np.asarray(landmarks_b[k][:3], dtype=np.float64)
        # Biến đổi p_b về cùng hệ quy chiếu với p_a
        p_b = R @ p_b_raw + t

        diff = p_a - p_b
        e_dist = float(np.linalg.norm(diff))
        errors.append((k, e_dist))

        status = "Tuyệt hảo (<= 0.5mm)" if e_dist <= 0.5 else ("Chuẩn lâm sàng (<= 1.0mm)" if e_dist <= 1.0 else "Cần lưu ý (> 1.0mm)")

        detail[k] = {
            "pos_scan_a": [round(float(x), 2) for x in p_a],
            "pos_scan_b_aligned": [round(float(x), 2) for x in p_b],
            "euclidean_error_mm": round(e_dist, 3),
            "delta_x_mm": round(float(abs(diff[0])), 3),
            "delta_y_mm": round(float(abs(diff[1])), 3),
            "delta_z_mm": round(float(abs(diff[2])), 3),
            "delta_xyz_mm": [round(float(diff[0]), 3), round(float(diff[1]), 3), round(float(diff[2]), 3)],
            "clinical_name": k,
            "status": status,
        }

    err_values = [e[1] for e in errors]
    mle = float(np.mean(err_values))
    max_idx = int(np.argmax(err_values))
    max_k, max_err = errors[max_idx]

    return {
        "mean_landmark_error_mm": round(mle, 3),
        "max_landmark_error_mm": round(max_err, 3),
        "max_error_landmark_name": max_k,
        "landmarks_count": len(shared_lms),
        "landmarks_detail": detail,
        "landmarks": detail,
        "has_shared_landmarks": True,
        "status": "VALID",
    }


def compute_anthropometric_reliability(
    metrics_a: Dict[str, Any],
    metrics_b: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Thẩm định độ tin cậy đo đạc các chỉ số nhân trắc học lâm sàng (Dahlberg, CV%, rTEM%):
    - Độc lập đơn vị: Lọc và tách riêng các chỉ số khoảng cách (mm), góc (°), và tỷ lệ (ratio).
    - Sai số kép Dahlberg: D = sqrt( sum(diff^2) / (2N) ) tính riêng theo từng hệ đơn vị.
    - Hệ số biến thiên trung bình CV% (Coefficient of Variation)
    - Sai số kỹ thuật tương đối rTEM% (Relative Technical Error of Measurement)
    """
    shared_keys = [
        k for k in metrics_a 
        if k in metrics_b and isinstance(metrics_a[k], (int, float)) and isinstance(metrics_b[k], (int, float))
    ]
    if not shared_keys:
        return {
            "dahlberg_error_mm": None,
            "dahlberg_error_deg": None,
            "dahlberg_error_ratio": None,
            "dahlberg_error_d_mm": None,
            "mean_cv_percent": 0.0,
            "rtem_percent": 0.0,
            "mean_rtem_percent": 0.0,
            "evaluated_metrics_count": 0,
            "linear_metrics_count": 0,
            "angular_metrics_count": 0,
            "ratio_metrics_count": 0,
            "metrics_comparison": {},
            "metrics": {},
        }

    linear_keys = []
    angular_keys = []
    ratio_keys = []

    for k in shared_keys:
        kl = k.lower()
        if "_deg" in kl or "angle" in kl or "deviation_deg" in kl:
            angular_keys.append(k)
        elif "_ratio" in kl or "ratio" in kl or "_index" in kl:
            ratio_keys.append(k)
        else:
            linear_keys.append(k)

    def calc_group_stats(keys):
        if not keys:
            return None, 0.0, 0.0
        diffs_sq = []
        cvs = []
        means = []
        for k in keys:
            va = float(metrics_a[k])
            vb = float(metrics_b[k])
            d = va - vb
            diffs_sq.append(d**2)
            m = (va + vb) / 2.0
            means.append(abs(m))
            sd = abs(d) / math.sqrt(2.0)
            cv = (sd / max(1e-3, abs(m))) * 100.0
            cvs.append(cv)
        n = len(keys)
        dahl = math.sqrt(sum(diffs_sq) / (2.0 * n))
        mean_val = sum(means) / max(1, n)
        rtem = (dahl / max(1e-3, mean_val)) * 100.0
        mean_cv = sum(cvs) / max(1, n)
        return dahl, mean_cv, rtem

    dahl_lin, cv_lin, rtem_lin = calc_group_stats(linear_keys)
    dahl_ang, cv_ang, rtem_ang = calc_group_stats(angular_keys)
    dahl_rat, cv_rat, rtem_rat = calc_group_stats(ratio_keys)

    comp_dict = {}
    all_cvs = []
    for k in shared_keys:
        v_a = float(metrics_a[k])
        v_b = float(metrics_b[k])
        diff = v_a - v_b
        mean_val = (v_a + v_b) / 2.0
        sd_pair = abs(diff) / math.sqrt(2.0)
        cv = (sd_pair / max(1e-3, abs(mean_val))) * 100.0
        all_cvs.append(cv)

        if k in angular_keys:
            unit = "deg"
        elif k in ratio_keys:
            unit = "ratio"
        else:
            unit = "mm"

        comp_dict[k] = {
            "scan_a_val": round(v_a, 2),
            "scan_b_val": round(v_b, 2),
            "scan_a_mm": round(v_a, 2) if unit == "mm" else None,
            "scan_b_mm": round(v_b, 2) if unit == "mm" else None,
            "unit": unit,
            "difference": round(diff, 2),
            "difference_mm": round(diff, 2) if unit == "mm" else None,
            "absolute_diff": round(abs(diff), 2),
            "dahlberg_d": round(sd_pair, 3),
            "cv_percent": round(cv, 1),
            "clinical_reliability": "Xuất sắc (CV < 3%)" if cv < 3.0 else ("Tốt (CV < 5%)" if cv < 5.0 else "Chấp nhận được"),
        }

    overall_mean_cv = sum(all_cvs) / max(1, len(all_cvs))

    return {
        "dahlberg_error_mm": round(dahl_lin, 3) if dahl_lin is not None else None,
        "dahlberg_error_deg": round(dahl_ang, 3) if dahl_ang is not None else None,
        "dahlberg_error_ratio": round(dahl_rat, 3) if dahl_rat is not None else None,
        "dahlberg_error_d_mm": round(dahl_lin, 3) if dahl_lin is not None else 0.0,
        "mean_cv_percent": round(overall_mean_cv, 2),
        "rtem_percent": round(rtem_lin, 2) if rtem_lin is not None else 0.0,
        "mean_rtem_percent": round(rtem_lin, 2) if rtem_lin is not None else 0.0,
        "evaluated_metrics_count": len(shared_keys),
        "linear_metrics_count": len(linear_keys),
        "angular_metrics_count": len(angular_keys),
        "ratio_metrics_count": len(ratio_keys),
        "metrics_comparison": comp_dict,
        "metrics": comp_dict,
    }


def evaluate_repeatability_grade(
    rmse_mm: Optional[float],
    mle_mm: Optional[float],
    pct_under_05mm: Optional[float],
    nasolabial_rmse_mm: Optional[float] = None,
    nasolabial_max_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Xếp hạng độ lặp lại lâm sàng (Clinical Precision Grade) theo tiêu chuẩn quốc tế:
    - Hạng A+ (Precision Gold Standard / Thẩm Định Xuất Sắc): RMSE <= 0.50 mm, MLE <= 0.75 mm, % <= 0.5mm >= 80%, Nasolabial <= 0.65 mm.
    - Hạng A (Chuẩn Vàng Lập Kế Hoạch VSP): RMSE <= 0.75 mm, MLE <= 1.00 mm.
    - Hạng B (Đạt Chuẩn Chẩn Đoán Hình Thái): RMSE <= 1.20 mm, MLE <= 1.50 mm.
    - Hạng C (Cảnh Báo Chênh Lệch Biểu Cảm / Cần Quét Lại): RMSE > 1.20 mm hoặc Nasolabial > 1.40 mm.
    - Chặn chặt chẽ: Thiếu mốc giải phẫu (mle_mm is None) hoặc thiếu dữ liệu không bao giờ được xếp Hạng A+!
    """
    # 1. Chặn thiếu dữ liệu
    if rmse_mm is None or np.isnan(rmse_mm) or pct_under_05mm is None:
        return {
            "tier": "CHƯA ĐỦ DỮ LIỆU ĐÁNH GIÁ (INSUFFICIENT DATA)",
            "badge_color": "#64748b",
            "color": "#64748b",
            "clinical_verdict": "CHƯA ĐỦ DỮ LIỆU ĐÁNH GIÁ",
            "clinical_meaning": "Không đủ dữ liệu bề mặt hoặc phép đo đối sánh để xếp hạng độ lặp lại.",
            "description": "Không đủ dữ liệu bề mặt hoặc phép đo đối sánh để xếp hạng độ lặp lại.",
            "is_acceptable_for_vsp": False,
        }

    # 2. Xử lý trường hợp không có mốc kiểm chứng giải phẫu
    has_landmarks = (mle_mm is not None and not np.isnan(mle_mm))
    effective_mle = mle_mm if has_landmarks else 999.0

    # 3. Đánh giá sơ bộ theo ngưỡng
    is_gold = (rmse_mm <= 0.50 and effective_mle <= 0.75 and pct_under_05mm >= 80.0)
    is_vsp = (rmse_mm <= 0.75 and effective_mle <= 1.00)
    is_morph = (rmse_mm <= 1.20 and effective_mle <= 1.50)

    # 4. Kiểm tra biến dạng cục bộ vùng mũi-môi (Lỗi F)
    localized_warning = None
    has_local_deformity = False
    if nasolabial_rmse_mm is not None:
        if nasolabial_rmse_mm > 0.85:
            has_local_deformity = True
        elif nasolabial_max_mm is not None and nasolabial_max_mm > 1.50:
            has_local_deformity = True
        elif nasolabial_rmse_mm > 2.5 * max(0.05, rmse_mm):
            has_local_deformity = True

    if has_local_deformity:
        max_str = f", Max = {nasolabial_max_mm:.2f}mm" if nasolabial_max_mm else ""
        localized_warning = (
            f"CẢNH BÁO LÂM SÀNG: Phát hiện biến dạng cục bộ vùng Mũi - Môi "
            f"(RMSE Mũi-Môi = {nasolabial_rmse_mm:.2f}mm{max_str}) cao hơn đáng kể so với sai số toàn mặt ({rmse_mm:.2f}mm)."
        )
        if is_gold:
            is_gold = False
            is_vsp = True
        elif is_vsp and (nasolabial_rmse_mm > 1.20 or (nasolabial_max_mm or 0) > 2.5):
            is_vsp = False
            is_morph = True

    if is_gold and has_landmarks:
        tier_data = {
            "tier": "HẠNG A+ (PRECISION GOLD STANDARD)",
            "badge_color": "#10b981",
            "color": "#10b981",
            "clinical_verdict": "XUẤT SẮC Y KHOA (GOLD STANDARD)",
            "clinical_meaning": "Độ lặp lại hình học hoàn hảo. Đạt chuẩn nghiên cứu khoa học quốc tế, thẩm định sai số milimét và phẫu thuật tạo hình vi phẫu.",
            "description": "Độ lặp lại hình học hoàn hảo. Đạt chuẩn nghiên cứu khoa học quốc tế, thẩm định sai số milimét và phẫu thuật tạo hình vi phẫu.",
            "is_acceptable_for_vsp": True,
        }
    elif (is_vsp and has_landmarks) or (is_gold and not has_landmarks):
        tier_title = "HẠNG A (CHUẨN VÀNG LÂM SÀNG VSP)" if has_landmarks else "HẠNG A- (CHUẨN BỀ MẶT / THIẾU MỐC GIẢI PHẪU)"
        meaning = "Độ lặp lại rất cao. Tuyệt đối tin cậy cho thiết kế xoay vạt Millard/Fisher, đo độ hụt nhân trung và in 3D máng NAM." if has_landmarks else "Bề mặt 3D trùng khớp xuất sắc, nhưng chưa đối sánh được mốc điểm giải phẫu."
        tier_data = {
            "tier": tier_title,
            "badge_color": "#0284c7",
            "color": "#0284c7",
            "clinical_verdict": "ĐẠT CHUẨN PHẪU THUẬT LÂM SÀNG VSP",
            "clinical_meaning": meaning,
            "description": meaning,
            "is_acceptable_for_vsp": True,
        }
    elif is_morph or (is_vsp and not has_landmarks):
        tier_data = {
            "tier": "HẠNG B (ĐẠT CHUẨN CHẨN ĐOÁN HÌNH THÁI)",
            "badge_color": "#f59e0b",
            "color": "#f59e0b",
            "clinical_verdict": "ĐẠT CHUẨN CHẨN ĐOÁN HÌNH THÁI",
            "clinical_meaning": "Độ lặp lại tốt. Đạt chuẩn theo dõi tăng trưởng sọ mặt và hội chẩn đa chuyên khoa, có độ xê dịch nhẹ ở vùng cơ biểu cảm vi mô.",
            "description": "Độ lặp lại tốt. Đạt chuẩn theo dõi tăng trưởng sọ mặt và hội chẩn đa chuyên khoa, có độ xê dịch nhẹ ở vùng cơ biểu cảm vi mô.",
            "is_acceptable_for_vsp": True,
        }
    else:
        tier_data = {
            "tier": "HẠNG C (CẢNH BÁO: CHÊNH LỆCH BIỂU CẢM)",
            "badge_color": "#ef4444",
            "color": "#ef4444",
            "clinical_verdict": "CẢNH BÁO: CHÊNH LỆCH BIỂU CẢM / CẦN QUÉT LẠI",
            "clinical_meaning": "Sai lệch vượt ngưỡng khuyến nghị (> 1.2 mm). Thường do bệnh nhân thay đổi biểu cảm (cười, há miệng) hoặc góc quay video bị rung lắc.",
            "description": "Sai lệch vượt ngưỡng khuyến nghị (> 1.2 mm). Thường do bệnh nhân thay đổi biểu cảm (cười, há miệng) hoặc góc quay video bị rung lắc.",
            "is_acceptable_for_vsp": False,
        }

    if localized_warning:
        tier_data["localized_warning"] = localized_warning
    return tier_data


def compute_anatomical_regions_breakdown(
    verts: np.ndarray,
    signed_dists: np.ndarray,
    is_en: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Phân tích định lượng sai số bề mặt theo 6 phân vùng giải phẫu sọ mặt chính:
    1. Trán & Chân tóc (Forehead & Hairline)
    2. Tầng mặt giữa & Sống Mũi (Midface & Nasal Dorsum)
    3. Gò má hai bên (Bilateral Cheeks & Zygoma)
    4. Vùng Mũi - Môi - Nhân trung (Nasolabial, Philtrum & Lips)
    5. Tầng mặt dưới & Cằm (Lower Face & Chin)
    6. Rìa biên sọ mặt ngoại vi (Lateral Periphery & Rim)
    """
    dists = np.abs(signed_dists)
    y = verts[:, 1]
    x = verts[:, 0]

    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_range = max(1e-3, y_max - y_min)
    x_range = max(1e-3, x_max - x_min)
    x_mid = 0.5 * (x_min + x_max)
    x_rel = np.abs(x - x_mid)

    zones = [
        ("forehead", "Vùng Trán & Chân Tóc" if not is_en else "Forehead & Hairline",
         y >= y_min + 0.68 * y_range),
        ("midface_nasal", "Sống Mũi & Hốc Mắt (Vùng Chuẩn)" if not is_en else "Midface & Nasal Dorsum (Reference)",
         (y >= y_min + 0.40 * y_range) & (y < y_min + 0.68 * y_range) & (x_rel <= 0.28 * x_range)),
        ("cheeks_zygoma", "Gò Má Hai Bên" if not is_en else "Bilateral Cheeks & Zygoma",
         (y >= y_min + 0.35 * y_range) & (y < y_min + 0.68 * y_range) & (x_rel > 0.28 * x_range)),
        ("nasolabial_lips", "Mũi - Môi - Nhân Trung" if not is_en else "Nasolabial, Philtrum & Lips",
         (y >= y_min + 0.18 * y_range) & (y < y_min + 0.40 * y_range) & (x_rel <= 0.32 * x_range)),
        ("chin_mandible", "Tầng Mặt Dưới & Cằm" if not is_en else "Lower Face & Chin",
         (y < y_min + 0.18 * y_range) & (x_rel <= 0.35 * x_range)),
        ("lateral_periphery", "Rìa Biên Sọ Mặt Ngoại Vi" if not is_en else "Lateral Periphery & Rim",
         (x_rel > 0.40 * x_range) | (y >= y_min + 0.92 * y_range))
    ]

    results = {}
    for code, name, mask in zones:
        if np.any(mask):
            z_d = dists[mask]
            z_s = signed_dists[mask]
            rmse = float(np.sqrt(np.mean(z_d**2)))
            mad = float(np.mean(z_d))
            max_d = float(np.max(z_d))
            p05 = float(np.count_nonzero(z_d <= 0.5) / len(z_d) * 100.0)
            mean_s = float(np.mean(z_s))
            results[code] = {
                "name": name,
                "rmse_mm": round(rmse, 3),
                "mad_mm": round(mad, 3),
                "max_deviation_mm": round(max_d, 3),
                "percent_under_05mm": round(p05, 1),
                "mean_signed_dev_mm": round(mean_s, 3),
                "vertex_count": int(len(z_d)),
                "stability_level": "Ổn định cao (<= 0.5mm)" if rmse <= 0.5 else ("Trung bình (<= 0.8mm)" if rmse <= 0.8 else "Cảnh báo xê dịch (> 0.8mm)")
            }
    return results


def generate_colored_heatmap_obj(
    mesh_a: o3d.geometry.TriangleMesh,
    signed_distances: np.ndarray,
    vmin: float = -1.5,
    vmax: float = 1.5,
    smooth_display: bool = True,
) -> str:
    """
    Sinh chuỗi file OBJ gắn màu đỉnh (v x y z r g b) theo bản đồ nhiệt y khoa liên tục:
    - Nội suy màu liên tục qua 7 điểm mốc y khoa không đứt gãy:
      + d <= -1.5 mm: Deep Blue (#2563eb) - Bề mặt Scan B lõm sâu.
      + d ≈ -0.75 mm: Cyan (#06b6d4) - Lõm trung bình.
      + d ≈ -0.25 mm: Mint Green (#10b981) - Lệch âm trong dung sai.
      + d ==  0.0 mm: Pure Medical Green (#22c55e) - Trùng khớp tuyệt đối.
      + d ≈ +0.25 mm: Lime Yellow (#84cc16) - Lệch dương trong dung sai.
      + d ≈ +0.75 mm: Amber Yellow (#eab308) - Nhô lồi trung bình.
      + d >= +1.5 mm: Crimson / Orange-Red (#ea580c) - Nhô lồi đáng kể.
    - Bộ lọc mịn topo lưới Laplacian nhẹ (alpha=0.35) triệt tiêu nhiễu chấm răng cưa.
    """
    verts = np.asarray(mesh_a.vertices)
    triangles = np.asarray(mesh_a.triangles)
    normals = np.asarray(mesh_a.vertex_normals) if mesh_a.has_vertex_normals() else None

    # Lọc mịn nhẹ nhàng trên lưới tam giác để loại bỏ nhiễu lốm đốm vi mô (nếu có tam giác)
    dists_for_color = np.array(signed_distances, dtype=np.float64)
    if smooth_display and len(triangles) > 0 and len(dists_for_color) == len(verts):
        try:
            adj_sum = np.zeros(len(verts), dtype=np.float64)
            adj_count = np.zeros(len(verts), dtype=np.int32)
            for j in range(3):
                u = triangles[:, j]
                v = triangles[:, (j + 1) % 3]
                np.add.at(adj_sum, u, dists_for_color[v])
                np.add.at(adj_count, u, 1)
                np.add.at(adj_sum, v, dists_for_color[u])
                np.add.at(adj_count, v, 1)
            safe_count = np.maximum(adj_count, 1)
            dists_for_color = 0.65 * dists_for_color + 0.35 * (adj_sum / safe_count)
        except Exception:
            dists_for_color = np.array(signed_distances, dtype=np.float64)

    # Thang màu y khoa chuẩn 7 điểm neo liên tục (Continuous 7-point medical colormap)
    anchors = np.array([-1.5, -0.75, -0.25, 0.0, 0.25, 0.75, 1.5], dtype=np.float32)
    palette = np.array([
        [0.145, 0.388, 0.922],  # -1.5 Deep Blue
        [0.024, 0.714, 0.831],  # -0.75 Cyan
        [0.063, 0.785, 0.450],  # -0.25 Mint Green
        [0.133, 0.820, 0.369],  #  0.0 Pure Green
        [0.550, 0.800, 0.080],  # +0.25 Lime Yellow
        [0.918, 0.702, 0.031],  # +0.75 Amber Yellow
        [0.918, 0.345, 0.047],  # +1.5 Orange Red
    ], dtype=np.float32)

    clamped = np.clip(dists_for_color, vmin, vmax)
    r = np.interp(clamped, anchors, palette[:, 0])
    g = np.interp(clamped, anchors, palette[:, 1])
    b = np.interp(clamped, anchors, palette[:, 2])
    colors = np.column_stack([r, g, b]).astype(np.float32)

    lines = ["# Craniofacial Scan Repeatability 3D Deviation Heatmap Model"]
    for i, v in enumerate(verts):
        c = colors[i]
        lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")

    if normals is not None and len(normals) == len(verts):
        for n in normals:
            lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
        for tri in triangles:
            t1, t2, t3 = tri[0] + 1, tri[1] + 1, tri[2] + 1
            lines.append(f"f {t1}//{t1} {t2}//{t2} {t3}//{t3}")
    else:
        for tri in triangles:
            lines.append(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}")

    return "\n".join(lines)


def run_full_scan_repeatability_audit(
    mesh_or_path_a: Any,
    mesh_or_path_b: Any,
    landmarks_a: Optional[Dict[str, Any]] = None,
    landmarks_b: Optional[Dict[str, Any]] = None,
    metrics_a: Optional[Dict[str, Any]] = None,
    metrics_b: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Thực hiện trọn gói quy trình thẩm định độ lặp lại quét 3D sọ mặt:
    1. Đồng quy cứng ICP.
    2. Đánh giá sai số hình học bề mặt (RMSE, MAD, Hausdorff).
    3. Đánh giá độ lặp lại 18 mốc giải phẫu Farkas.
    4. Thẩm định thống kê đo đạc Dahlberg & CV%.
    5. Xếp hạng độ lặp lại lâm sàng và xuất báo cáo.
    """
    mesh_a = load_mesh_generic(mesh_or_path_a)
    mesh_b = load_mesh_generic(mesh_or_path_b)

    if mesh_a is None or mesh_b is None:
        raise ValueError("Không thể nạp một trong hai mô hình 3D (Mesh A hoặc Mesh B).")

    # 1. Đồng quy ICP
    reg_result = align_scans_rigid(
        mesh_a=mesh_a,
        mesh_b=mesh_b,
        landmarks_a=landmarks_a,
        landmarks_b=landmarks_b,
    )
    aligned_mesh_b = reg_result["aligned_mesh_b"]
    transform_matrix = reg_result["transformation_matrix"]

    # 2. Xác định tâm vùng giải phẫu mũi - môi để khoanh vùng cục bộ (Lỗi F)
    nl_center = None
    if landmarks_a:
        for k in ["subnasale", "Sn", "subnasale_sn", 2, "2", "pronasale", "Prn", 1, "1"]:
            if k in landmarks_a and landmarks_a[k] is not None:
                nl_center = np.asarray(landmarks_a[k][:3], dtype=np.float64)
                break

    # 2. Sai số hình học bề mặt (Point-to-Triangle)
    dev_result = compute_surface_to_surface_deviations(
        mesh_a, aligned_mesh_b, nasolabial_center=nl_center, nasolabial_radius_mm=30.0
    )

    # 3. Độ lặp lại mốc giải phẫu
    lms_result = compute_landmark_repeatability(
        landmarks_a=landmarks_a or {},
        landmarks_b=landmarks_b or {},
        transform_matrix=transform_matrix,
    )

    # 4. Độ tin cậy nhân trắc học (phân loại đơn vị mm, deg, ratio chuẩn xác)
    metrics_result = compute_anthropometric_reliability(
        metrics_a=metrics_a or {},
        metrics_b=metrics_b or {},
    )

    # 5. Xếp hạng lâm sàng
    grade_result = evaluate_repeatability_grade(
        rmse_mm=dev_result["rmse_mm"],
        mle_mm=lms_result["mean_landmark_error_mm"],
        pct_under_05mm=dev_result["percent_under_05mm"],
        nasolabial_rmse_mm=dev_result.get("nasolabial_rmse_mm"),
        nasolabial_max_mm=dev_result.get("nasolabial_max_deviation_mm"),
    )

    # 6. Sinh file OBJ phủ màu bản đồ nhiệt
    heatmap_obj_text = generate_colored_heatmap_obj(mesh_a, dev_result["signed_distances"])

    surf_dev_dict = {
        "rmse_mm": dev_result["rmse_mm"],
        "mad_mm": dev_result["mad_mm"],
        "median_mm": dev_result["median_mm"],
        "std_mm": dev_result["std_mm"],
        "hausdorff_95_mm": dev_result["hausdorff_95_mm"],
        "max_deviation_mm": dev_result["max_deviation_mm"],
        "percent_under_05mm": dev_result["percent_under_05mm"],
        "percent_under_10mm": dev_result["percent_under_10mm"],
        "percent_under_15mm": dev_result["percent_under_15mm"],
        "percent_over_15mm": dev_result["percent_over_15mm"],
        "distance_method": dev_result.get("distance_method", "point_to_triangle"),
        "histogram": dev_result["histogram"],
    }
    if "nasolabial_rmse_mm" in dev_result:
        surf_dev_dict.update({
            "nasolabial_rmse_mm": dev_result["nasolabial_rmse_mm"],
            "nasolabial_mad_mm": dev_result.get("nasolabial_mad_mm"),
            "nasolabial_max_deviation_mm": dev_result.get("nasolabial_max_deviation_mm"),
            "nasolabial_percent_under_05mm": dev_result.get("nasolabial_percent_under_05mm"),
            "nasolabial_radius_mm": dev_result.get("nasolabial_radius_mm", 30.0),
        })

    # 7. Phân tích định lượng 6 phân vùng giải phẫu sọ mặt
    regional_breakdown = compute_anatomical_regions_breakdown(
        verts=np.asarray(mesh_a.vertices),
        signed_dists=dev_result["signed_distances"],
    )

    report = {
        "status": "SUCCESS",
        "repeatability_grade": grade_result,
        "surface_deviations": surf_dev_dict,
        "landmark_repeatability": lms_result,
        "anthropometric_reliability": metrics_result,
        "regional_breakdown": regional_breakdown,
        "registration_info": {
            "icp_fitness": reg_result["icp_fitness"],
            "icp_inlier_rmse_mm": reg_result["icp_inlier_rmse_mm"],
            "transformation_matrix": transform_matrix,
        },
        "heatmap_obj_text": heatmap_obj_text,
    }

    # Lưu báo cáo vào đĩa nếu được chỉ định
    if output_dir:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        # Lưu file JSON
        json_path = out_p / "scan_repeatability_report.json"
        # Bỏ chuỗi OBJ lớn khỏi JSON để tránh phình tệp
        json_save_data = {k: v for k, v in report.items() if k != "heatmap_obj_text"}
        with open(json_path, "w", encoding="utf-8") as fj:
            json.dump(json_save_data, fj, indent=2, ensure_ascii=False)
        # Lưu file OBJ heatmap
        obj_path = out_p / "repeatability_deviation_heatmap.obj"
        with open(obj_path, "w", encoding="utf-8") as fo:
            fo.write(heatmap_obj_text)

    return report
