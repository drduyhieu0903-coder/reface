"""
Core geometry engine for 3D Facial Asymmetry Assessment.

Implements PHẦN 2 of the protocol:
  - Quadric decimation (Proxy Mesh)
  - Orthogonal coordinate system from 5 landmarks (Mid-Sagittal Plane + Frankfort axis)
  - Mirror + Two-Stage ICP (coarse P2P → fine Point-to-Plane, Open3D)
  - Signed-distance quantification
  - IDW recovery to the High-Res mesh
  - FAS / RMSE / Hausdorff-proxy clinical indices
  - Statistical summary: mean, median, std, P95 of |d| (cf. paper Table 3)
  - Regional analysis: upper / middle / lower facial thirds (cf. paper Discussion)

Paper reference: Teixeira Coelho et al., Symmetry 2025, 17, 376.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------- #
# Landmarks
# --------------------------------------------------------------------------- #

LANDMARK_NAMES = [
    "Glabella",
    "Pronasale",
    "Subnasale",
    "Pogonion",
    "Left Exocanthion",
    "Right Exocanthion",
]

LANDMARK_HINTS = {
    "Glabella": "Điểm nhô cao nhất giữa hai chân mày",
    "Pronasale": "Chóp mũi (điểm nhô ra trước nhất của mũi)",
    "Subnasale": "Điểm dưới chân mũi, nơi tiếp giáp môi trên",
    "Pogonion": "Điểm nhô ra trước nhất của cằm",
    "Left Exocanthion": "Bờ ngoài góc mắt trái (theo phía bệnh nhân)",
    "Right Exocanthion": "Bờ ngoài góc mắt phải (theo phía bệnh nhân)",
}

MID_SAGITTAL_POINTS = ["Glabella", "Pronasale", "Subnasale", "Pogonion"]


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class AsymmetryResult:
    # Transformed high-res mesh (vertices already in the new coordinate frame)
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None

    # Signed distance per High-Res vertex (mm)
    d_values: np.ndarray

    # Clinical indices
    fas: float
    rmse: float
    threshold: float

    # ICP diagnostics
    icp_fitness: float
    icp_rmse: float
    icp_ok: bool  # False if fitness < 0.7 → blocks PDF export

    # Coordinate frame (for re-use / debugging)
    rotation: np.ndarray
    origin: np.ndarray

    # Proxy mesh stats (informational)
    proxy_vertex_count: int = 0
    extra: dict = field(default_factory=dict)

    # ── NEW: Statistical summary of |d| (cf. paper Table 3) ─────────────────
    # Paper reports X̄ (mean), Med (median), s_X̄ (std) of Hausdorff distances.
    # Here we use |d| as the Hausdorff-proxy per vertex.
    mean_abs_d: float = 0.0      # Mean |d| — equivalent to paper's X̄
    median_abs_d: float = 0.0    # Median |d| — equivalent to paper's Med
    std_abs_d: float = 0.0       # Std dev of |d| — equivalent to paper's s_X̄
    p95_abs_d: float = 0.0       # 95th-percentile |d| (robust Hausdorff proxy)
    max_abs_d: float = 0.0       # Max |d| (true unilateral Hausdorff distance)

    # ── NEW: Facial thirds analysis (cf. paper Discussion / Figure 11) ───────
    # {region: {fas, mean, median, std}}  regions = upper / middle / lower
    regional_stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Step 0 - Centering helper
# --------------------------------------------------------------------------- #

def load_centered_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Return a copy of the mesh translated so its bounding-box center is at 0."""
    out = mesh.copy()
    out.apply_translation(-out.bounding_box.centroid)
    return out


def compute_planar_uv(vertices: np.ndarray) -> np.ndarray:
    """Tạo UV planar projection từ XY bounding box (fallback khi mesh không có UV)."""
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    ranges = maxs - mins
    ranges[ranges < 1e-6] = 1.0
    uv = (vertices[:, [0, 1]] - mins[[0, 1]]) / ranges[[0, 1]]
    return uv.astype(np.float32)


# --------------------------------------------------------------------------- #
# Step 1 - Quadric Decimation (Proxy Mesh)
# --------------------------------------------------------------------------- #

def decimate_mesh(mesh: trimesh.Trimesh, target_vertices: int = 25_000) -> trimesh.Trimesh:
    """
    Reduce mesh to ~target_vertices using Quadric Decimation (Open3D).

    boundary_weight is set high to emulate `preserve_boundary=True`,
    keeping the form of sensitive regions (eyes, lips).
    """
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

    target_triangles = max(int(target_vertices * 2), 1000)
    target_triangles = min(target_triangles, len(mesh.faces))

    o3d_mesh.remove_duplicated_vertices()
    o3d_mesh.remove_degenerate_triangles()

    simplified = o3d_mesh.simplify_quadric_decimation(
        target_number_of_triangles=target_triangles,
        boundary_weight=10.0,
    )
    simplified.remove_duplicated_vertices()
    simplified.remove_degenerate_triangles()
    simplified.compute_vertex_normals()

    proxy = trimesh.Trimesh(
        vertices=np.asarray(simplified.vertices),
        faces=np.asarray(simplified.triangles),
        process=False,
    )

    del o3d_mesh, simplified
    return proxy


# --------------------------------------------------------------------------- #
# Step 2 - Orthogonal coordinate system
# --------------------------------------------------------------------------- #

def _fit_plane_normal(points: np.ndarray) -> np.ndarray:
    """Least-squares plane through `points`, returns the unit normal vector."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    return normal / np.linalg.norm(normal)


def compute_coordinate_frame(landmarks: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the orthogonal coordinate frame defined in PHẦN 2 - Bước 2.

    Returns
    -------
    R : (3,3) rotation matrix. new_coord = (p - origin) @ R.T
    origin : (3,) the midpoint between the two exocanthion points.
    """
    left_exo = np.asarray(landmarks["Left Exocanthion"], dtype=float)
    right_exo = np.asarray(landmarks["Right Exocanthion"], dtype=float)

    msp_points = np.array(
        [landmarks[name] for name in MID_SAGITTAL_POINTS], dtype=float
    )

    x_axis = right_exo - left_exo
    x_axis /= np.linalg.norm(x_axis)

    y_axis = _fit_plane_normal(msp_points)
    msp_centroid = msp_points.mean(axis=0)
    front_ref = landmarks["Pronasale"] - msp_centroid
    if np.dot(y_axis, front_ref) < 0:
        y_axis = -y_axis

    z_axis = np.cross(x_axis, y_axis)
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-6:
        raise ValueError(
            "Bộ điểm mốc không hợp lệ: Trục X (2 Exocanthion) và Trục Y "
            "(pháp tuyến mặt phẳng dọc giữa) gần như song song. "
            "Vui lòng kiểm tra lại vị trí 5 điểm mốc."
        )
    z_axis /= z_norm

    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    origin = (left_exo + right_exo) / 2.0
    rotation = np.vstack([x_axis, y_axis, z_axis])
    return rotation, origin


def apply_transform(mesh: trimesh.Trimesh, rotation: np.ndarray, origin: np.ndarray) -> trimesh.Trimesh:
    """Apply the (rotation, origin) transform to a copy of `mesh`."""
    out = mesh.copy()
    out.vertices = (out.vertices - origin) @ rotation.T
    return out


def transform_points(points: np.ndarray, rotation: np.ndarray, origin: np.ndarray) -> np.ndarray:
    points = np.atleast_2d(np.asarray(points, dtype=float))
    return (points - origin) @ rotation.T


# --------------------------------------------------------------------------- #
# Step 3 - Mirror + Two-Stage ICP
# --------------------------------------------------------------------------- #

def mirror_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Mirror mesh about the X=0 plane (mid-sagittal plane in the new frame)."""
    mirrored = mesh.copy()
    mirrored.vertices[:, 0] *= -1.0
    mirrored.faces = mirrored.faces[:, ::-1]
    mirrored.invert()
    return mirrored


def run_icp(
    proxy1: trimesh.Trimesh,
    proxy2_mirrored: trimesh.Trimesh,
    max_correspondence_distance: float = 1.5,
    max_iteration: int = 100,
    relative_fitness: float = 1e-7,
    relative_rmse: float = 1e-7,
) -> tuple[trimesh.Trimesh, float, float]:
    """
    Two-Stage Point-to-Plane ICP that aligns the mirrored proxy (Proxy 2) onto Proxy 1.

    Stage 1 (Coarse): Point-to-Point ICP with 3× correspondence distance, 30 iterations.
                      Provides a warm-start transformation for Stage 2.
    Stage 2 (Fine):   Point-to-Plane ICP at nominal distance, using Stage 1 result as init.
                      Significantly improves convergence for asymmetric faces.

    Based on the registration accuracy concerns raised by the paper (Teixeira Coelho et al.,
    Symmetry 2025, Section 4): "developing a solution that ensures precise model registration
    ... is a primary objective for this project."

    Returns
    -------
    proxy2_aligned : trimesh.Trimesh
    fitness : float
    inlier_rmse : float
    """
    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(np.array(proxy1.vertices, dtype=np.float64))
    target_pcd.normals = o3d.utility.Vector3dVector(np.array(proxy1.vertex_normals, dtype=np.float64))

    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(np.array(proxy2_mirrored.vertices, dtype=np.float64))
    source_pcd.normals = o3d.utility.Vector3dVector(np.array(proxy2_mirrored.vertex_normals, dtype=np.float64))

    # ── Stage 1: Coarse Point-to-Point (3× distance, 30 iterations) ──────────
    coarse = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_pcd,
        max_correspondence_distance * 3.0,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
    )

    # ── Stage 2: Fine Point-to-Plane (warm start from Stage 1) ───────────────
    fine_criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=relative_fitness,
        relative_rmse=relative_rmse,
        max_iteration=max_iteration,
    )
    result = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_pcd,
        max_correspondence_distance,
        coarse.transformation,   # warm start
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        fine_criteria,
    )

    proxy2_aligned = proxy2_mirrored.copy()
    proxy2_aligned.apply_transform(result.transformation)

    fitness = float(result.fitness)
    inlier_rmse = float(result.inlier_rmse)

    del target_pcd, source_pcd, coarse, result
    return proxy2_aligned, fitness, inlier_rmse


# --------------------------------------------------------------------------- #
# Step 4 - Signed distance (Proxy 1 vs aligned Proxy 2)
# --------------------------------------------------------------------------- #

def compute_signed_distance(proxy1: trimesh.Trimesh, proxy2_aligned: trimesh.Trimesh) -> np.ndarray:
    """
    For every vertex of Proxy 1, find the closest point on Proxy 2 (aligned)
    and compute the signed distance d = sign(v_disp . n) * |v_disp|.

    d > 0 → Proxy 1 surface is more convex than its mirrored counterpart (Red)
    d < 0 → Proxy 1 surface is more concave than its mirrored counterpart (Blue)
    """
    pq = trimesh.proximity.ProximityQuery(proxy2_aligned)
    closest_points, distances, triangle_ids = pq.on_surface(proxy1.vertices)

    normals = proxy2_aligned.face_normals[triangle_ids]
    v_disp = proxy1.vertices - closest_points

    sign = np.sign(np.einsum("ij,ij->i", v_disp, normals))
    sign[sign == 0] = 1.0

    d = sign * distances
    del pq
    return d


# --------------------------------------------------------------------------- #
# Step 5 - IDW recovery onto the High-Res mesh
# --------------------------------------------------------------------------- #

def idw_interpolate(
    target_vertices: np.ndarray,
    source_vertices: np.ndarray,
    source_values: np.ndarray,
    k: int = 3,
    power: float = 2.0,
) -> np.ndarray:
    """
    Inverse-Distance-Weighting interpolation: for every vertex in
    `target_vertices`, blend the `k` nearest `source_values` using
    1/dist^power weights. Smooth color transitions, no pixelation.
    """
    tree = cKDTree(source_vertices)
    dists, idx = tree.query(target_vertices, k=k)

    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    eps = 1e-9
    weights = 1.0 / np.power(dists + eps, power)
    weights /= weights.sum(axis=1, keepdims=True)

    values = source_values[idx]
    interpolated = np.einsum("ij,ij->i", weights, values)

    del tree
    return interpolated


# --------------------------------------------------------------------------- #
# Step 6 - Clinical indices
# --------------------------------------------------------------------------- #

def compute_fas(faces: np.ndarray, face_areas: np.ndarray, d_values: np.ndarray,
                threshold: float, vertex_mask: np.ndarray = None) -> float:
    """
    FAS (%) = sum(Area_i for i in S) / Area_total * 100
    S = triangles whose mean |d| over its 3 vertices exceeds the threshold.
    """
    if face_areas.sum() <= 0:
        return 0.0

    face_mean_d = np.abs(d_values[faces]).mean(axis=1)

    if vertex_mask is not None:
        face_mask = vertex_mask[faces].any(axis=1)
        face_areas_roi = face_areas * face_mask
        total_area = face_areas_roi.sum()
        if total_area <= 0:
            return 0.0
        mask = (face_mean_d > threshold) & face_mask
        return float(face_areas[mask].sum() / total_area * 100.0)

    mask = face_mean_d > threshold
    return float(face_areas[mask].sum() / face_areas.sum() * 100.0)


def compute_rmse(d_values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(d_values))))


# --------------------------------------------------------------------------- #
# NEW: Statistical summary of |d|  (paper Table 3 equivalent)
# --------------------------------------------------------------------------- #

def compute_statistical_summary(d_values: np.ndarray) -> dict:
    """
    Compute mean, median, std, 95th-percentile, and max of |d|.

    These metrics mirror the paper's Table 3 (Teixeira Coelho et al., 2025):
      X̄    → mean
      Med  → median
      s_X̄ → std
    The 95th-percentile serves as a robust proxy for the Hausdorff distance,
    avoiding sensitivity to outlier vertices at mesh boundaries.
    """
    abs_d = np.abs(d_values)
    return {
        "mean":   float(np.mean(abs_d)),
        "median": float(np.median(abs_d)),
        "std":    float(np.std(abs_d)),
        "p95":    float(np.percentile(abs_d, 95)),
        "max":    float(np.max(abs_d)),
    }


# --------------------------------------------------------------------------- #
# NEW: Regional facial thirds analysis  (paper Discussion recommendation)
# --------------------------------------------------------------------------- #

def compute_regional_stats(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_areas: np.ndarray,
    d_values: np.ndarray,
    threshold: float,
    landmarks_t: dict[str, np.ndarray] | None = None,
) -> dict:
    """
    Divide the face into upper / middle / lower thirds along the Z axis
    (vertical axis in the transformed coordinate frame) and compute per-region
    FAS, mean |d|, median |d|, and std.

    Boundaries are set at:
      - Glabella Z  → upper ↔ middle boundary
      - Subnasale Z → middle ↔ lower boundary

    If landmarks are not available, equal Z-thirds are used.

    Inspired by the paper's suggestion (Section 5, Conclusions):
      "subdividing 3D models into smaller sections based on specific landmark
       sets could provide more granular insights into asymmetry indices."
    """
    z = vertices[:, 2]

    if landmarks_t is not None:
        glab = landmarks_t.get("Glabella")
        subn = landmarks_t.get("Subnasale")
        z_upper_split = float(glab[2]) if glab is not None else float(z.min() + (z.max() - z.min()) * 2 / 3)
        z_lower_split = float(subn[2]) if subn is not None else float(z.min() + (z.max() - z.min()) / 3)
    else:
        z_range = z.max() - z.min()
        z_upper_split = float(z.min() + z_range * 2 / 3)
        z_lower_split = float(z.min() + z_range / 3)

    # Ensure upper > lower to avoid degenerate splits
    if z_upper_split <= z_lower_split:
        mid = (z_upper_split + z_lower_split) / 2.0
        z_upper_split = mid + 0.1
        z_lower_split = mid - 0.1

    region_masks = {
        "upper":  z >= z_upper_split,
        "middle": (z >= z_lower_split) & (z < z_upper_split),
        "lower":  z < z_lower_split,
    }

    abs_d = np.abs(d_values)
    stats: dict = {}
    for region_name, vmask in region_masks.items():
        if vmask.sum() == 0:
            stats[region_name] = {"fas": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0}
            continue
        fmask = vmask[faces].any(axis=1)
        r_areas = face_areas[fmask]
        r_face_d = abs_d[faces[fmask]].mean(axis=1)
        total = r_areas.sum()
        asym = r_areas[r_face_d > threshold].sum()
        r_abs_d = abs_d[vmask]
        stats[region_name] = {
            "fas":    float(asym / total * 100.0) if total > 0 else 0.0,
            "mean":   float(r_abs_d.mean()),
            "median": float(np.median(r_abs_d)),
            "std":    float(r_abs_d.std()),
        }
    return stats


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_pipeline(
    highres_mesh: trimesh.Trimesh,
    landmarks: dict[str, np.ndarray],
    clinical_threshold: float = 1.5,
    proxy_target_vertices: int = 25_000,
    icp_max_correspondence: float = 1.5,
    icp_max_iteration: int = 100,
    progress_callback=None,
) -> AsymmetryResult:
    """Run the full DMFR signed-distance pipeline. Cleans up large objects itself.

    `progress_callback(step, total, label)` is called before each major step
    so the UI can render a progress bar.
    """
    total_steps = 7  # added step 7 for stats

    def _tick(step, label):
        if progress_callback:
            progress_callback(step, total_steps, label)

    _tick(0, "Chuẩn bị dữ liệu...")
    mesh = highres_mesh.copy()

    _tick(1, "Bước 1/7: Quadric Decimation (Proxy Mesh)...")
    proxy1 = decimate_mesh(mesh, target_vertices=proxy_target_vertices)

    _tick(2, "Bước 2/7: Thiết lập hệ tọa độ trực giao (MSP + Frankfort)...")
    rotation, origin = compute_coordinate_frame(landmarks)
    mesh_t = apply_transform(mesh, rotation, origin)
    proxy1_t = apply_transform(proxy1, rotation, origin)

    # Transform landmarks into the new coordinate frame for regional analysis
    landmarks_t = {n: transform_points(np.array(v), rotation, origin)[0]
                   for n, v in landmarks.items()}

    _tick(3, "Bước 3/7: Mirror + Two-Stage ICP (coarse P2P → fine P2Plane)...")
    proxy2_mirrored = mirror_mesh(proxy1_t)
    proxy2_aligned, fitness, icp_rmse = run_icp(
        proxy1_t,
        proxy2_mirrored,
        max_correspondence_distance=icp_max_correspondence,
        max_iteration=icp_max_iteration,
    )

    _tick(4, "Bước 4/7: Lượng hóa Signed Distance...")
    d_proxy = compute_signed_distance(proxy1_t, proxy2_aligned)

    _tick(5, "Bước 5/7: Phục hồi IDW lên High-Res Mesh...")
    d_highres = idw_interpolate(mesh_t.vertices, proxy1_t.vertices, d_proxy, k=3, power=2.0)

    _tick(6, "Bước 6/7: Tính chỉ số FAS / RMSE...")
    face_areas = mesh_t.area_faces
    fas = compute_fas(mesh_t.faces, face_areas, d_highres, clinical_threshold)
    rmse = compute_rmse(d_highres)

    _tick(7, "Bước 7/7: Phân tích thống kê & vùng mặt...")
    summary = compute_statistical_summary(d_highres)
    regional = compute_regional_stats(
        mesh_t.vertices, mesh_t.faces, face_areas,
        d_highres, clinical_threshold, landmarks_t,
    )

    uv = None
    if hasattr(mesh_t.visual, "uv") and mesh_t.visual.uv is not None:
        uv = np.asarray(mesh_t.visual.uv)
    if uv is None or len(uv) != len(mesh_t.vertices):
        uv = compute_planar_uv(mesh_t.vertices)

    result = AsymmetryResult(
        vertices=mesh_t.vertices.copy(),
        faces=mesh_t.faces.copy(),
        uv=uv,
        d_values=d_highres,
        fas=fas,
        rmse=rmse,
        threshold=clinical_threshold,
        icp_fitness=fitness,
        icp_rmse=icp_rmse,
        icp_ok=fitness >= 0.7,
        rotation=rotation,
        origin=origin,
        proxy_vertex_count=len(proxy1_t.vertices),
        extra={
            "d_proxy": d_proxy,
            "proxy_vertex_count": len(proxy1_t.vertices),
            "face_areas": face_areas,
        },
        # Statistical summary
        mean_abs_d=summary["mean"],
        median_abs_d=summary["median"],
        std_abs_d=summary["std"],
        p95_abs_d=summary["p95"],
        max_abs_d=summary["max"],
        # Regional analysis
        regional_stats=regional,
    )

    del mesh, proxy1, proxy1_t, proxy2_mirrored, proxy2_aligned, d_proxy, mesh_t
    gc.collect()

    return result
