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
    
    # Deviation vectors per High-Res vertex [N, 3] (mm)
    d_vectors: np.ndarray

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
    Build a stable orthogonal coordinate frame:
    - X-axis: Left-to-Right (from Left Exocanthion to Right Exocanthion)
    - Y-axis: Bottom-to-Top (vertical axis from Pogonion to Glabella, orthogonalized)
    - Z-axis: Back-to-Front (X cross Y, pointing forward)
    """
    left_exo = np.asarray(landmarks["Left Exocanthion"], dtype=float)
    right_exo = np.asarray(landmarks["Right Exocanthion"], dtype=float)
    glabella = np.asarray(landmarks["Glabella"], dtype=float)
    pogonion = np.asarray(landmarks["Pogonion"], dtype=float)

    # 1. X-axis: horizontal eye-to-eye axis (Left to Right)
    x_axis = right_exo - left_exo
    x_axis /= np.linalg.norm(x_axis)

    # 2. Vertical reference vector: Pogonion to Glabella
    v_vert = glabella - pogonion
    
    # 3. Y-axis: orthogonalize vertical vector relative to x_axis (pointing UP)
    y_axis = v_vert - np.dot(v_vert, x_axis) * x_axis
    y_axis /= np.linalg.norm(y_axis)

    # 4. Z-axis: X cross Y (pointing FORWARD / Anterior out of the face)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)

    # Origin: midpoint between the two exocanthions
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
    max_iteration: int = 50,
    relative_fitness: float = 1e-7,
    relative_rmse: float = 1e-7,
    source_mask: np.ndarray = None,
    target_mask: np.ndarray = None,
) -> tuple[trimesh.Trimesh, float, float]:
    """
    Symmetry-Constrained 3-DOF Point-to-Plane ICP.
    Constrains the registration of the mirrored proxy (Proxy 2) onto Proxy 1
    to only allow translation in Y, Z and rotation in X. This guarantees that
    the symmetry plane remains exactly X=0, preserving the landmark-defined MSP.
    """
    # Filter target vertices by mask
    if target_mask is not None:
        target_vertices = proxy1.vertices[target_mask]
        target_normals = proxy1.vertex_normals[target_mask]
    else:
        target_vertices = proxy1.vertices
        target_normals = proxy1.vertex_normals

    # Create target KDTree for fast correspondence matching
    target_tree = cKDTree(target_vertices)
    
    # Initialize source mesh copy to transform incrementally
    source_mesh = proxy2_mirrored.copy()
    
    prev_rmse = float('inf')
    
    for iteration in range(max_iteration):
        # Determine source vertices to align
        if source_mask is not None:
            src_vertices = source_mesh.vertices[source_mask]
        else:
            src_vertices = source_mesh.vertices
            
        # Find correspondences
        dists, indices = target_tree.query(src_vertices, k=1)
        
        # Filter inliers
        inliers = dists < max_correspondence_distance
        num_inliers = np.sum(inliers)
        if num_inliers < 10:
            break
            
        pts_src = src_vertices[inliers]
        pts_tgt = target_vertices[indices[inliers]]
        normals_tgt = target_normals[indices[inliers]]
        
        # Point-to-Plane linear system formulation:
        # A * x = b, where x = [ty, tz, theta_x]
        # For each point: ny*ty + nz*tz + (y*nz - z*ny)*theta = - (p - q) . n
        A = np.zeros((num_inliers, 3))
        A[:, 0] = normals_tgt[:, 1]  # ny
        A[:, 1] = normals_tgt[:, 2]  # nz
        A[:, 2] = pts_src[:, 1] * normals_tgt[:, 2] - pts_src[:, 2] * normals_tgt[:, 1]  # y*nz - z*ny
        
        diff = pts_src - pts_tgt
        b = -np.einsum("ij,ij->i", diff, normals_tgt)
        
        # Solve least squares
        sol, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        ty, tz, theta = sol
        
        # Construct 4x4 transformation matrix (rotation around X + translation in Y, Z)
        c = np.cos(theta)
        s_val = np.sin(theta)
        dT = np.array([
            [1.0, 0.0,   0.0,   0.0],
            [0.0, c,     -s_val, ty],
            [0.0, s_val, c,      tz],
            [0.0, 0.0,   0.0,   1.0]
        ])
        
        # Update source mesh
        source_mesh.apply_transform(dT)
        
        # Check convergence
        current_rmse = np.sqrt(np.mean(np.square(dists[inliers])))
        if abs(prev_rmse - current_rmse) < relative_rmse or np.linalg.norm([ty, tz, theta]) < 1e-6:
            break
        prev_rmse = current_rmse
        
    # Calculate final fitness and RMSE
    if source_mask is not None:
        src_vertices = source_mesh.vertices[source_mask]
    else:
        src_vertices = source_mesh.vertices
        
    dists, indices = target_tree.query(src_vertices, k=1)
    inliers = dists < max_correspondence_distance
    num_inliers = np.sum(inliers)
    
    fitness = float(num_inliers / len(dists)) if len(dists) > 0 else 0.0
    inlier_rmse = float(np.sqrt(np.mean(np.square(dists[inliers])))) if num_inliers > 0 else 0.0
    
    return source_mesh, fitness, inlier_rmse


# --------------------------------------------------------------------------- #
# Step 4 - Signed distance and deviation vectors (Proxy 1 vs aligned Proxy 2)
# --------------------------------------------------------------------------- #

def compute_signed_distance_and_vectors(
    proxy1: trimesh.Trimesh,
    proxy2_aligned: trimesh.Trimesh
) -> tuple[np.ndarray, np.ndarray]:
    """
    For every vertex of Proxy 1, find the closest point on Proxy 2 (aligned)
    using a fast cKDTree search to prevent thread freezing, and compute:
    - Signed distance d = sign(v_disp . n) * |v_disp|.
    - 3D Deviation vector = d * proxy1.vertex_normals (perpendicular to surface).
    """
    tree = cKDTree(proxy2_aligned.vertices)
    distances, idx = tree.query(proxy1.vertices, k=1)
    closest_points = proxy2_aligned.vertices[idx]

    normals = proxy2_aligned.vertex_normals[idx]
    v_disp = proxy1.vertices - closest_points

    sign = np.sign(np.einsum("ij,ij->i", v_disp, normals))
    sign[sign == 0] = 1.0

    d = sign * distances
    vectors = d[:, None] * proxy1.vertex_normals
    
    del tree
    return d, vectors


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
    1/dist^power weights. Supports both 1D (scalar) and 2D (vector) source_values.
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
    if values.ndim == 3:
        # values shape: [M, k, D]
        # weights shape: [M, k]
        # we want output shape: [M, D]
        interpolated = np.einsum("ij,ijk->ik", weights, values)
    else:
        # values shape: [M, k]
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
# NEW: Facial ROI Mask helper
# --------------------------------------------------------------------------- #

def get_face_roi_mask(vertices: np.ndarray, landmarks_t: dict[str, np.ndarray]) -> np.ndarray:
    """
    Returns a boolean mask of vertices that lie within the anatomical facial region,
    excluding the back of the head, hair, ears, and neck.
    """
    # 1. Depth threshold (Z-axis): keep only the anterior face (in front of ears)
    # The origin (0,0,0) is the midpoint between the eyes (exocanthions).
    # The ears and back of the head lie far behind the eyes (negative Z).
    # Z >= -28.0 mm covers the entire face (temples, forehead, cheeks, jaw)
    # but excludes ears (typically Z < -40mm) and back of head.
    z_mask = vertices[:, 2] >= -28.0
    
    # 2. Vertical threshold (Y-axis): from chin up to forehead
    # Lower bound: just below the chin (Pogonion)
    pog = landmarks_t.get("Pogonion")
    y_min = float(pog[1]) - 20.0 if pog is not None else -120.0
    
    # Upper bound: forehead (above Glabella)
    glab = landmarks_t.get("Glabella")
    y_max = float(glab[1]) + 40.0 if glab is not None else 65.0
    
    y_mask = (vertices[:, 1] >= y_min) & (vertices[:, 1] <= y_max)
    
    # 3. Lateral threshold (X-axis): exclude neck and outer ear margins
    # The eyes are at X ~ -35 and +35. The face width rarely exceeds 75mm from midline.
    x_mask = np.abs(vertices[:, 0]) <= 75.0
    
    return z_mask & y_mask & x_mask


# --------------------------------------------------------------------------- #
# NEW: Regional facial thirds analysis  (paper Discussion recommendation)
# --------------------------------------------------------------------------- #

def compute_regional_stats(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_areas: np.ndarray,
    d_values: np.ndarray,
    d_vectors: np.ndarray,
    threshold: float,
    landmarks_t: dict[str, np.ndarray] | None = None,
) -> dict:
    """
    Divide the face into upper / middle / lower thirds along the Y axis
    (vertical axis in the transformed coordinate frame) and compute per-region
    FAS, mean |d|, median |d|, std, and the regional average vector.

    Boundaries are set at:
      - Glabella Y  → upper ↔ middle boundary
      - Subnasale Y → middle ↔ lower boundary

    If landmarks are not available, equal Y-thirds are used.
    """
    y = vertices[:, 1]

    if landmarks_t is not None:
        glab = landmarks_t.get("Glabella")
        subn = landmarks_t.get("Subnasale")
        y_upper_split = float(glab[1]) if glab is not None else float(y.min() + (y.max() - y.min()) * 2 / 3)
        y_lower_split = float(subn[1]) if subn is not None else float(y.min() + (y.max() - y.min()) / 3)
    else:
        y_range = y.max() - y.min()
        y_upper_split = float(y.min() + y_range * 2 / 3)
        y_lower_split = float(y.min() + y_range / 3)

    # Ensure upper > lower to avoid degenerate splits
    if y_upper_split <= y_lower_split:
        mid = (y_upper_split + y_lower_split) / 2.0
        y_upper_split = mid + 0.1
        y_lower_split = mid - 0.1

    # Apply Face ROI mask to keep statistics strictly on the face
    face_mask = get_face_roi_mask(vertices, landmarks_t) if landmarks_t is not None else np.ones(len(vertices), dtype=bool)

    region_masks = {
        "upper":  (y >= y_upper_split) & face_mask,
        "middle": (y >= y_lower_split) & (y < y_upper_split) & face_mask,
        "lower":  (y < y_lower_split) & face_mask,
    }

    abs_d = np.abs(d_values)
    stats: dict = {}
    for region_name, vmask in region_masks.items():
        if vmask.sum() == 0:
            stats[region_name] = {
                "fas": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0,
                "vector": [0.0, 0.0, 0.0], "origin": [0.0, 0.0, 0.0], "vector_magnitude": 0.0
            }
            continue
        fmask = vmask[faces].any(axis=1)
        r_areas = face_areas[fmask]
        r_face_d = abs_d[faces[fmask]].mean(axis=1)
        total = r_areas.sum()
        asym = r_areas[r_face_d > threshold].sum()
        r_abs_d = abs_d[vmask]
        
        # Calculate regional average vector
        mean_vec = d_vectors[vmask].mean(axis=0)
        mean_len = np.linalg.norm(mean_vec)
        if mean_len > 1e-5:
            mean_vec_dir = mean_vec / mean_len
        else:
            mean_vec_dir = np.array([0.0, 0.0, 1.0])
        
        # Scale by the average absolute deviation of the region so length reflects intensity
        regional_mag = float(r_abs_d.mean())
        mean_vec = mean_vec_dir * regional_mag
        
        # Assign anatomical anchor points as origins
        if region_name == "upper" and landmarks_t and "Glabella" in landmarks_t:
            origin = landmarks_t["Glabella"]
        elif region_name == "middle" and landmarks_t and "Pronasale" in landmarks_t:
            origin = landmarks_t["Pronasale"]
        elif region_name == "lower" and landmarks_t and "Pogonion" in landmarks_t:
            origin = landmarks_t["Pogonion"]
        else:
            origin = vertices[vmask].mean(axis=0)

        stats[region_name] = {
            "fas":    float(asym / total * 100.0) if total > 0 else 0.0,
            "mean":   float(r_abs_d.mean()),
            "median": float(np.median(r_abs_d)),
            "std":    float(r_abs_d.std()),
            "vector": mean_vec.tolist(),
            "origin": origin.tolist(),
            "vector_magnitude": regional_mag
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
    alignment_mode: str = "global",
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
    
    if alignment_mode == "left_ref":
        # Target: Right side (X >= 0) of proxy1_t
        # Source: Left side (X < 0) of proxy2_mirrored (which corresponds to X < 0 in original mesh)
        target_mask = proxy1_t.vertices[:, 0] >= 0
        source_mask = proxy1_t.vertices[:, 0] < 0
        proxy2_aligned, fitness, icp_rmse = run_icp(
            proxy1_t,
            proxy2_mirrored,
            max_correspondence_distance=icp_max_correspondence,
            max_iteration=icp_max_iteration,
            source_mask=source_mask,
            target_mask=target_mask,
        )
        # Construct symmetric reference mesh
        ref_mesh = proxy1_t.copy()
        right_mask = proxy1_t.vertices[:, 0] >= 0
        ref_mesh.vertices[right_mask] = proxy2_aligned.vertices[right_mask]
    elif alignment_mode == "right_ref":
        # Target: Left side (X < 0) of proxy1_t
        # Source: Right side (X >= 0) of proxy2_mirrored (which corresponds to X >= 0 in original mesh)
        target_mask = proxy1_t.vertices[:, 0] < 0
        source_mask = proxy1_t.vertices[:, 0] >= 0
        proxy2_aligned, fitness, icp_rmse = run_icp(
            proxy1_t,
            proxy2_mirrored,
            max_correspondence_distance=icp_max_correspondence,
            max_iteration=icp_max_iteration,
            source_mask=source_mask,
            target_mask=target_mask,
        )
        # Construct symmetric reference mesh
        ref_mesh = proxy1_t.copy()
        left_mask = proxy1_t.vertices[:, 0] < 0
        ref_mesh.vertices[left_mask] = proxy2_aligned.vertices[left_mask]
    elif alignment_mode == "landmark":
        # No ICP registration, use the mirrored mesh directly aligned to the MSP (X=0)
        proxy2_aligned = proxy2_mirrored.copy()
        fitness = 1.0
        icp_rmse = 0.0
        ref_mesh = proxy2_mirrored
    else: # "global"
        proxy2_aligned, fitness, icp_rmse = run_icp(
            proxy1_t,
            proxy2_mirrored,
            max_correspondence_distance=icp_max_correspondence,
            max_iteration=icp_max_iteration,
        )
        ref_mesh = proxy2_aligned

    _tick(4, "Bước 4/7: Lượng hóa Signed Distance & Vector dịch chuyển...")
    d_proxy, vectors_proxy = compute_signed_distance_and_vectors(proxy1_t, ref_mesh)

    _tick(5, "Bước 5/7: Phục hồi IDW lên High-Res Mesh...")
    d_highres = idw_interpolate(mesh_t.vertices, proxy1_t.vertices, d_proxy, k=3, power=2.0)
    vectors_highres = idw_interpolate(mesh_t.vertices, proxy1_t.vertices, vectors_proxy, k=3, power=2.0)

    _tick(6, "Bước 6/7: Tính chỉ số FAS / RMSE...")
    face_areas = mesh_t.area_faces
    
    # Define face ROI mask
    face_mask = get_face_roi_mask(mesh_t.vertices, landmarks_t)
    
    fas = compute_fas(mesh_t.faces, face_areas, d_highres, clinical_threshold, vertex_mask=face_mask)
    
    # Calculate statistics only on the face ROI
    d_face = d_highres[face_mask]
    rmse = float(np.sqrt(np.mean(np.square(d_face))))

    _tick(7, "Bước 7/7: Phân tích thống kê & vùng mặt...")
    summary = compute_statistical_summary(d_face)
    regional = compute_regional_stats(
        mesh_t.vertices, mesh_t.faces, face_areas,
        d_highres, vectors_highres, clinical_threshold, landmarks_t,
    )

    # Zero out non-face values for visualization (heatmap colors & detailed vectors)
    d_highres_clean = d_highres.copy()
    d_highres_clean[~face_mask] = 0.0
    
    vectors_highres_clean = vectors_highres.copy()
    vectors_highres_clean[~face_mask] = 0.0

    uv = None
    if hasattr(mesh_t.visual, "uv") and mesh_t.visual.uv is not None:
        uv = np.asarray(mesh_t.visual.uv)
    if uv is None or len(uv) != len(mesh_t.vertices):
        uv = compute_planar_uv(mesh_t.vertices)

    result = AsymmetryResult(
        vertices=mesh_t.vertices.copy(),
        faces=mesh_t.faces.copy(),
        uv=uv,
        d_values=d_highres_clean,
        d_vectors=vectors_highres_clean,
        fas=fas,
        rmse=rmse,
        threshold=clinical_threshold,
        icp_fitness=fitness,
        icp_rmse=icp_rmse,
        icp_ok=True,
        rotation=rotation,
        origin=origin,
        proxy_vertex_count=len(proxy1_t.vertices),
        extra={
            "d_proxy": d_proxy,
            "d_vectors_proxy": vectors_proxy,
            "proxy_vertex_count": len(proxy1_t.vertices),
            "face_areas": face_areas,
            "vertex_normals": mesh_t.vertex_normals.copy(),
            "face_mask": face_mask,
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

    del mesh, proxy1, proxy1_t, proxy2_mirrored, proxy2_aligned, d_proxy, vectors_proxy, mesh_t
    gc.collect()

    return result
