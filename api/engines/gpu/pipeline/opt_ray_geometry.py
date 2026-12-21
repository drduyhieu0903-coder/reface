"""
opt_ray_geometry.py: Closed-form Ray Geometry Optimization & 7-DoF Pose Synchronization.
Tích hợp các thuật toán giải tích đóng từ thư viện chuẩn meyerls/aruco-estimator:
1. ray_cast_marker_corners: Bắn tia quang học 3D từ tâm camera qua tọa độ pixel góc thẻ.
2. intersect_parallelized / intersect_single_point: Giao hội đa tia bình phương cực tiểu (Closed-form SVD Pseudo-Inverse).
3. kabsch_umeyama_7dof: Thuật toán đồng dạng 7-DoF (s, R, t) có kiểm soát lật gương det(R) = +1.
4. compute_marker_geometry_3d: Kiểm định hình học 3D (độ dài 4 cạnh, vuông góc, độ phẳng, tỷ lệ co giãn 3D).
5. triangulate_multiview_marker_network: Phục dựng mạng lưới 16 mốc GCP 3D từ chuỗi khung hình đa góc nhìn.
6. sync_camera_extrinsics_metric: Đồng bộ hóa ma trận ngoại thông số camera theo hệ milimet vật lý 1:1.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np


def ray_cast_marker_corners(
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    K: np.ndarray,
    corners_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bắn tia quang học từ tâm máy ảnh qua 4 góc của thẻ ArUco vào không gian 3D.

    Args:
        R_w2c: Ma trận xoay thế giới sang camera (3x3) hoặc (3, 3)
        t_w2c: Vector dịch chuyển thế giới sang camera (3, 1) hoặc (3,)
        K: Ma trận nội thông số camera (3x3)
        corners_2d: Tọa độ pixel 4 góc của thẻ ArUco (4, 2)

    Returns:
        C_world: (3,) Tọa độ tâm quang học của máy ảnh trong không gian thế giới
        rays_norm: (4, 3) Vector chỉ phương đơn vị của 4 tia tương ứng với 4 góc
    """
    R_w2c = np.asarray(R_w2c, dtype=np.float64).reshape(3, 3)
    t_w2c = np.asarray(t_w2c, dtype=np.float64).reshape(3, 1)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    corners_2d = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)

    # 1. Tâm máy ảnh trong hệ quy chiếu thế giới: C = -R^T * t
    R_c2w = R_w2c.T
    C_world = (-R_c2w @ t_w2c).flatten()  # (3,)

    # 2. Tọa độ đồng nhất của 4 góc trên ảnh
    n_pts = len(corners_2d)
    pts_homo = np.column_stack([corners_2d, np.ones(n_pts, dtype=np.float64)])  # (n_pts, 3)

    # 3. Chiếu ngược qua nghịch đảo ma trận nội thông số K và xoay sang hệ thế giới:
    # ray_cam = K^-1 * [u, v, 1]^T
    # ray_world = R_c2w * ray_cam = R_w2c^T * K^-1 * [u, v, 1]^T
    # Theo đại số ma trận theo hàng: rays = pts_homo @ K^-T @ R_w2c
    K_inv = np.linalg.inv(K)
    rays = pts_homo @ K_inv.T @ R_w2c  # (n_pts, 3)

    # 4. Chuẩn hóa vector chỉ phương đơn vị
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1e-12, norms)
    rays_norm = rays / norms

    return C_world, rays_norm


def ray_cast_c2w(
    c2w: np.ndarray,
    K: np.ndarray,
    corners_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bắn tia quang học khi ma trận ngoại thông số đã ở dạng Camera-to-World (c2w 4x4).
    """
    c2w = np.asarray(c2w, dtype=np.float64)
    R_c2w = c2w[:3, :3]
    C_world = c2w[:3, 3].flatten()

    corners_2d = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
    pts_homo = np.column_stack([corners_2d, np.ones(len(corners_2d), dtype=np.float64)])

    K_inv = np.linalg.inv(K)
    # rays = (R_c2w @ K^-1 @ pts^T)^T = pts @ K^-T @ R_c2w^T
    rays = pts_homo @ K_inv.T @ R_c2w.T

    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1e-12, norms)
    rays_norm = rays / norms

    return C_world, rays_norm


def intersect_single_point(
    P0: np.ndarray,
    N: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Giao hội chùm tia không đồng phẳng trong không gian 3D (Least-Squares Intersection of Lines).
    Áp dụng toán tử chiếu trực giao (I - n n^T) và nghiệm giải tích đóng SVD Pseudo-Inverse.

    Hệ phương trình tối ưu:
        min_p ∑ || (I - n_i n_i^T)(p - P_{0,i}) ||^2
        => R_sum * p = q_sum
        trong đó:
        R_sum = ∑ (I - n_i n_i^T)
        q_sum = ∑ (I - n_i n_i^T) P_{0,i}

    Args:
        P0: (K, 3) Tập hợp tâm các camera phát tia
        N:  (K, 3) Tập hợp các vector chỉ phương đơn vị tương ứng (đã chuẩn hóa norm = 1)

    Returns:
        p_star: (3,) Tọa độ giao điểm 3D bình phương cực tiểu
        residual_rms: Sai số bình phương trung bình (RMS) khoảng cách từ p_star đến K tia
    """
    P0 = np.asarray(P0, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)

    K_lines = len(P0)
    if K_lines == 0:
        return np.zeros(3, dtype=np.float64), 0.0
    if K_lines == 1:
        # 1 tia duy nhất: không thể xác định độ sâu, trả về điểm cách tâm 1 đơn vị
        return (P0[0] + N[0]).astype(np.float64), 0.0

    # Ma trận chiếu trực giao I - n n^T cho từng tia: shape (K, 3, 3)
    I = np.eye(3, dtype=np.float64)[np.newaxis, :, :]  # (1, 3, 3)
    N_col = N[:, :, np.newaxis]                         # (K, 3, 1)
    N_row = N[:, np.newaxis, :]                         # (K, 1, 3)
    projs = I - N_col @ N_row                           # (K, 3, 3)

    # Tổng ma trận chiếu R và vector vế phải q
    R_sum = np.sum(projs, axis=0)                       # (3, 3)
    P0_col = P0[:, :, np.newaxis]                       # (K, 3, 1)
    q_sum = np.sum(projs @ P0_col, axis=0)              # (3, 1)

    # Giải bằng nghịch đảo giả SVD (ổn định số tuyệt đối ngay cả khi suy biến)
    p_star = (np.linalg.pinv(R_sum) @ q_sum).flatten()  # (3,)

    # Tính sai số bình phương khoảng cách vuông góc từ p_star đến từng tia
    # d_i = || (p_star - P0_i) - ((p_star - P0_i) . n_i) * n_i ||
    diff = p_star[np.newaxis, :] - P0                   # (K, 3)
    proj_on_ray = np.sum(diff * N, axis=1, keepdims=True) * N  # (K, 3)
    perp_vec = diff - proj_on_ray                       # (K, 3)
    sq_dists = np.sum(perp_vec ** 2, axis=1)            # (K,)
    residual_rms = float(np.sqrt(np.mean(sq_dists)))

    return p_star, residual_rms


def intersect_parallelized(
    P0: np.ndarray,
    N: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Giao hội song song đa điểm (Parallelized Multi-Point Ray Intersection).
    Thích hợp tính đồng thời 4 góc của thẻ ArUco hoặc 478 mốc khuôn mặt.

    Args:
        P0: (K, 3) Tâm của K camera
        N:  (K, M, 3) Vector chỉ phương đơn vị từ K camera đến M điểm mốc

    Returns:
        points_3d: (M, 3) Tọa độ 3D của M điểm giao hội
        residuals_rms: (M,) Sai số RMS của từng điểm
    """
    P0 = np.asarray(P0, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)

    K_lines, M_pts, dim = N.shape
    assert dim == 3, "Chỉ hỗ trợ không gian 3 chiều."

    points_3d = np.zeros((M_pts, 3), dtype=np.float64)
    residuals_rms = np.zeros(M_pts, dtype=np.float64)

    for m in range(M_pts):
        p_m, res_m = intersect_single_point(P0, N[:, m, :])
        points_3d[m] = p_m
        residuals_rms[m] = res_m

    return points_3d, residuals_rms


def kabsch_umeyama_7dof(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Thuật toán Kabsch–Umeyama tìm bộ biến đổi đồng dạng 7-DoF:
        target ≈ c * (source @ R^T) + t
    Bảo đảm det(R) = +1 (loại trừ biến dạng phản xạ gương).

    Args:
        source_pts: (N, 3) Tập hợp điểm nguồn
        target_pts: (N, 3) Tập hợp điểm đích tương ứng (N >= 3)

    Returns:
        c: Hệ số phóng đại (scale factor)
        R: Ma trận xoay chuẩn trực giao (3x3), det(R) = +1
        t: Vector dịch chuyển (3,)
        rmse: Sai số căn phương trung bình (RMSE) sau khi biến đổi
        T: Ma trận biến đổi đồng dạng đồng nhất 4x4:
           [[c*R, t],
            [  0, 1]]
    """
    source_pts = np.asarray(source_pts, dtype=np.float64)
    target_pts = np.asarray(target_pts, dtype=np.float64)
    assert source_pts.shape == target_pts.shape, "Số lượng điểm nguồn và đích phải bằng nhau."

    n, m = source_pts.shape
    if n < 3:
        raise ValueError(f"Cần tối thiểu 3 điểm tương ứng để giải 7-DoF (nhận được {n}).")

    # 1. Trọng tâm của 2 tập điểm
    mu_src = np.mean(source_pts, axis=0)
    mu_tgt = np.mean(target_pts, axis=0)

    # 2. Định tâm dữ liệu
    src_c = source_pts - mu_src
    tgt_c = target_pts - mu_tgt

    # 3. Phương sai của tập nguồn
    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_src < 1e-12:
        var_src = 1e-12

    # 4. Ma trận hiệp phương sai chéo H
    H = (tgt_c.T @ src_c) / n  # (3, 3)

    # 5. Phân rã giá trị suy biến SVD
    U, D, Vt = np.linalg.svd(H)

    # 6. Kiểm soát phản xạ (Reflection detection)
    d = np.sign(np.linalg.det(U @ Vt))
    if d == 0:
        d = 1.0
    S = np.diag([1.0] * (m - 1) + [d])

    # 7. Ma trận xoay trực giao R
    R = U @ S @ Vt

    # 8. Hệ số phóng đại c
    c = float(np.sum(D * np.diag(S)) / var_src)
    if c <= 0:
        c = 1.0

    # 9. Vector dịch chuyển t
    t = (mu_tgt - c * (R @ mu_src)).flatten()

    # 10. Đánh giá sai số RMSE
    transformed = c * (source_pts @ R.T) + t
    diff = target_pts - transformed
    rmse = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))

    # 11. Ma trận biến đổi đồng nhất 4x4
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = c * R
    T[:3, 3] = t

    return c, R, t, rmse, T


def compute_marker_geometry_3d(
    corners_3d: np.ndarray,
    nominal_size_mm: float = 15.0,
) -> Dict[str, Union[float, np.ndarray, bool]]:
    """
    Kiểm định hình học 3D của thẻ ArUco từ 4 góc đã phục dựng:
    - 4 độ dài cạnh: L01, L12, L23, L30
    - 2 đường chéo: D02, D13
    - Tỷ lệ co giãn thực nghiệm: S_3D = nominal_size_mm / L_mean
    - Độ vuông góc góc thẻ (Orthogonality check)
    - Độ phẳng mặt thẻ (Planarity RMS error)

    Args:
        corners_3d: (4, 3) Tọa độ 3D của 4 góc thẻ theo thứ tự ArUco (0: TL, 1: TR, 2: BR, 3: BL)
        nominal_size_mm: Kích thước vật lý thực tế của thẻ (mm)

    Returns:
        Dictionary chứa toàn bộ báo cáo kiểm định hình học
    """
    corners_3d = np.asarray(corners_3d, dtype=np.float64).reshape(4, 3)
    c0, c1, c2, c3 = corners_3d[0], corners_3d[1], corners_3d[2], corners_3d[3]

    # Độ dài 4 cạnh
    l01 = float(np.linalg.norm(c1 - c0))
    l12 = float(np.linalg.norm(c2 - c1))
    l23 = float(np.linalg.norm(c3 - c2))
    l30 = float(np.linalg.norm(c0 - c3))
    edges = [l01, l12, l23, l30]
    mean_edge = float(np.mean(edges))
    edge_std = float(np.std(edges))

    # Độ dài 2 đường chéo
    d02 = float(np.linalg.norm(c2 - c0))
    d13 = float(np.linalg.norm(c3 - c1))
    mean_diag = float(np.mean([d02, d13]))

    # Tỷ lệ lý thuyết đường chéo / cạnh hình vuông = sqrt(2) ≈ 1.4142
    diag_ratio = mean_diag / max(mean_edge, 1e-6)

    # Tính độ phẳng (Planarity via SVD): khoảng cách vuông góc từ 4 góc đến mặt phẳng khớp tối ưu
    center = np.mean(corners_3d, axis=0)
    centered = corners_3d - center
    _, S_vals, Vt = np.linalg.svd(centered)
    normal = Vt[2]  # Vector pháp tuyến mặt phẳng
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    # Khoảng cách từ các góc đến mặt phẳng
    plane_dists = np.abs(np.dot(centered, normal))
    planarity_rms = float(np.sqrt(np.mean(plane_dists ** 2)))

    # Tính góc giữa các cạnh kề (Orthogonality check)
    def _angle(v1: np.ndarray, v2: np.ndarray) -> float:
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            return 90.0
        cos_ang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_ang)))

    ang0 = _angle(c1 - c0, c3 - c0)
    ang1 = _angle(c0 - c1, c2 - c1)
    ang2 = _angle(c1 - c2, c3 - c2)
    ang3 = _angle(c2 - c3, c0 - c3)
    angles = [ang0, ang1, ang2, ang3]
    mean_angle = float(np.mean(angles))
    angle_dev = float(np.mean(np.abs(np.array(angles) - 90.0)))

    # Hệ số co giãn thực tế 3D
    scale_factor_3d = float(nominal_size_mm / max(mean_edge, 1e-6))

    # Đánh giá chất lượng hình học
    is_valid = bool(
        mean_edge > 0.1
        and (edge_std / max(mean_edge, 1e-6) < 0.15)  # Các cạnh lệch nhau dưới 15%
        and (angle_dev < 12.0)                         # Góc vuông lệch dưới 12 độ
        and (abs(diag_ratio - np.sqrt(2)) < 0.25)      # Tỷ lệ đường chéo chuẩn
    )

    return {
        "mean_edge_raw": mean_edge,
        "edges_raw": edges,
        "edge_std_raw": edge_std,
        "diagonals_raw": [d02, d13],
        "diag_ratio": diag_ratio,
        "angles_deg": angles,
        "mean_angle_deg": mean_angle,
        "angle_deviation_deg": angle_dev,
        "planarity_rms_raw": planarity_rms,
        "nominal_size_mm": nominal_size_mm,
        "scale_factor_3d": scale_factor_3d,
        "center_3d_raw": center,
        "normal_3d": normal,
        "is_valid": is_valid,
    }


def triangulate_multiview_marker_network(
    frame_observations: List[Dict],
    camera_matrix: np.ndarray,
    marker_nominal_sizes: Optional[Dict[int, float]] = None,
    min_views: int = 3,
) -> Dict[str, Union[Dict, float, bool]]:
    """
    Giao hội toàn bộ mạng lưới các mốc ArUco (Ground Control Points - GCP)
    từ tất cả các khung hình quan sát được trong video.

    Args:
        frame_observations: Danh sách dict quan sát, mỗi phần tử gồm:
            - 'R': (3, 3) ma trận xoay W2C
            - 't': (3, 1) vector dịch chuyển W2C
            - 'corners': Danh sách góc (N, 4, 2) hoặc (N, 1, 4, 2)
            - 'ids': Mảng ID tương ứng
        camera_matrix: (3, 3) Ma trận nội thông số K
        marker_nominal_sizes: Dict quy định kích thước thực tế {marker_id: size_mm}
        min_views: Số góc nhìn tối thiểu cần thiết để giao hội chùm tia (mặc định: 3)

    Returns:
        Dict chứa kết quả phục dựng 3D của các marker, tọa độ 16 mốc GCP và hệ số tỷ lệ tối ưu.
    """
    if marker_nominal_sizes is None:
        marker_nominal_sizes = {0: 30.0, 1: 15.0, 2: 15.0, 3: 15.0}

    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)

    # Gom các tia quan sát cho từng marker và từng góc 0..3
    # marker_rays[mid][corner_idx] = {'P0': [], 'N': []}
    marker_rays: Dict[int, Dict[int, Dict[str, List]]] = {}

    for obs in frame_observations:
        R = obs.get("R")
        t = obs.get("t")
        corners = obs.get("corners", [])
        ids = obs.get("ids")

        if R is None or t is None or ids is None or len(corners) == 0:
            continue

        ids_flat = np.asarray(ids).ravel().tolist()
        for idx, mid in enumerate(ids_flat):
            c_2d = corners[idx]
            if isinstance(c_2d, np.ndarray) and c_2d.ndim == 3:
                c_2d = c_2d[0]  # (4, 2)
            c_2d = np.asarray(c_2d, dtype=np.float64)
            if c_2d.shape != (4, 2):
                continue

            C_world, rays_norm = ray_cast_marker_corners(R, t, K, c_2d)

            if mid not in marker_rays:
                marker_rays[mid] = {k: {"P0": [], "N": []} for k in range(4)}

            for corner_idx in range(4):
                marker_rays[mid][corner_idx]["P0"].append(C_world)
                marker_rays[mid][corner_idx]["N"].append(rays_norm[corner_idx])

    # Giao hội 3D cho từng marker
    markers_3d_result = {}
    gcp_points_3d = {}
    scale_candidates = []
    weights = []

    for mid, corners_dict in marker_rays.items():
        # Kiểm tra số lượng quan sát
        n_obs = len(corners_dict[0]["P0"])
        if n_obs < min_views:
            continue

        reconstructed_corners = np.zeros((4, 3), dtype=np.float64)
        corner_rms_list = []

        for corner_idx in range(4):
            P0_arr = np.array(corners_dict[corner_idx]["P0"], dtype=np.float64)
            N_arr = np.array(corners_dict[corner_idx]["N"], dtype=np.float64)
            pt_3d, res_rms = intersect_single_point(P0_arr, N_arr)
            reconstructed_corners[corner_idx] = pt_3d
            corner_rms_list.append(res_rms)

        mean_corner_rms = float(np.mean(corner_rms_list))
        nominal_sz = marker_nominal_sizes.get(mid, 15.0)

        # Đánh giá hình học 3D của marker này
        geom = compute_marker_geometry_3d(reconstructed_corners, nominal_size_mm=nominal_sz)
        geom["views_count"] = n_obs
        geom["reprojection_rms_mm"] = mean_corner_rms
        geom["corners_3d"] = reconstructed_corners

        markers_3d_result[mid] = geom
        gcp_points_3d[mid] = reconstructed_corners

        if geom["is_valid"]:
            # Trọng số tin cậy: số khung hình càng nhiều, sai số reprojection càng nhỏ -> trọng số càng cao
            weight = float(n_obs / max(mean_corner_rms + 0.1, 0.05))
            scale_candidates.append(geom["scale_factor_3d"])
            weights.append(weight)

    if len(scale_candidates) == 0:
        return {
            "success": False,
            "error": "Không đủ góc nhìn hợp lệ hoặc hình học marker bị suy biến.",
            "markers_3d": markers_3d_result,
            "scale_factor_3d": 1.0,
            "gcp_points_3d": gcp_points_3d,
        }

    # Tính hệ số tỷ lệ 3D trọng số trung bình (Weighted Robust Scale)
    weights_norm = np.array(weights) / np.sum(weights)
    optimal_scale_3d = float(np.sum(np.array(scale_candidates) * weights_norm))

    return {
        "success": True,
        "scale_factor_3d": optimal_scale_3d,
        "scale_candidates": scale_candidates,
        "markers_3d": markers_3d_result,
        "gcp_points_3d": gcp_points_3d,
        "total_valid_markers": len(scale_candidates),
        "mean_reprojection_rms": float(np.mean([m["reprojection_rms_mm"] for m in markers_3d_result.values()])),
    }


def sync_camera_extrinsics_metric(
    poses: List[Dict],
    T_metric: np.ndarray,
) -> List[Dict]:
    """
    Đồng bộ hóa ma trận ngoại thông số của toàn bộ Camera sang hệ đơn vị vật lý milimet:
    P_c2w_metric = T_metric * P_c2w_raw

    Args:
        poses: Danh sách dict pose camera [{'R': (3, 3), 't': (3, 1), ...}]
        T_metric: (4, 4) Ma trận đồng dạng 7-DoF từ Kabsch-Umeyama hoặc tỷ lệ S_3D

    Returns:
        Danh sách pose mới đã được chuẩn hóa đồng bộ sang đơn vị mm.
    """
    T_metric = np.asarray(T_metric, dtype=np.float64).reshape(4, 4)
    synced_poses = []

    for p in poses:
        p_new = dict(p)
        R_w2c = p.get("R")
        t_w2c = p.get("t")

        if R_w2c is None or t_w2c is None:
            synced_poses.append(p_new)
            continue

        R_w2c = np.asarray(R_w2c, dtype=np.float64).reshape(3, 3)
        t_w2c = np.asarray(t_w2c, dtype=np.float64).reshape(3, 1)

        # Chuyển sang c2w: [R_w2c^T | -R_w2c^T * t_w2c]
        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c
        T_c2w = np.eye(4, dtype=np.float64)
        T_c2w[:3, :3] = R_c2w
        T_c2w[:3, 3:4] = t_c2w

        # Áp dụng biến đổi: T_c2w_new = T_metric @ T_c2w
        T_c2w_new = T_metric @ T_c2w

        # Chuyển ngược về w2c
        R_c2w_new = T_c2w_new[:3, :3]
        # Chuẩn hóa ma trận xoay bằng SVD để bảo đảm tính trực giao
        u, _, vt = np.linalg.svd(R_c2w_new)
        R_c2w_ortho = u @ vt
        t_c2w_new = T_c2w_new[:3, 3:4]

        R_w2c_new = R_c2w_ortho.T
        t_w2c_new = -R_w2c_new @ t_c2w_new

        p_new["R"] = R_w2c_new
        p_new["t"] = t_w2c_new
        p_new["camera_center_mm"] = t_c2w_new.flatten()
        synced_poses.append(p_new)

    return synced_poses
