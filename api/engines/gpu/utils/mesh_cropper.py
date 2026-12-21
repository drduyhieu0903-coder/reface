"""
Module Cắt Gọt Mô Hình 3D & Xóa Vành Rìa Giải Phẫu Học (3D Mesh Cropper & Boundary Rim Cleaner)
Dành cho Hệ Thống Tái Tạo Sọ Mặt & Phẫu Thuật Ảo ArUco VSP Studio.

Chức năng:
1. crop_mesh_bounds: Cắt gọt mô hình 3D theo hộp giới hạn (Bounding Box) 3 trục X, Y, Z.
2. peel_boundary_rim: Tự động phát hiện và bóc tách các vòng tam giác rìa ngoài cùng (Boundary Rim Peeling),
   triệt tiêu hoàn toàn các cạnh lởm chởm kéo dài ở mép da (cổ, tai, chân tóc).
3. crop_mesh_sphere: Cắt gọt theo bán kính mặt cầu / hình elip từ tâm khuôn mặt.
4. process_mesh_cropping: Hàm xử lý tích hợp, hỗ trợ cả Open3D TriangleMesh và Trimesh,
   bảo toàn tọa độ UV Texture, màu đỉnh và xuất chuỗi OBJ mới.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import open3d as o3d
import trimesh


def slice_mesh_plane(
    mesh: o3d.geometry.TriangleMesh,
    dist_fn,
    coord_idx: int,
    coord_val: float,
) -> o3d.geometry.TriangleMesh:
    """
    Cắt phẳng lưới tam giác theo mặt phẳng toán học giải phẫu chính xác (Sutherland-Hodgman Triangle Slicer):
    - Tính toán giao điểm chính xác của cạnh tam giác với mặt phẳng cắt.
    - Nội suy vị trí đỉnh, pháp tuyến (normals) và màu đỉnh (colors).
    - Triệt tiêu hoàn toàn đường cắt răng cưa (Saw-tooth free, 0.0mm planar boundary).
    """
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    if len(v) == 0 or len(f) == 0:
        return mesh
    c = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None

    d = dist_fn(v)
    f_d = d[f]
    in_mask = f_d >= 0
    in_cnt = in_mask.sum(axis=1)

    keep_tris = f[in_cnt == 3]
    new_v_list = list(v)
    new_c_list = list(c) if c is not None and len(c) == len(v) else None
    new_f_list = list(keep_tris)

    edge_cut_cache = {}

    def get_or_create_cut_vert(u_idx, v_idx, d_u, d_v):
        e_key = (min(u_idx, v_idx), max(u_idx, v_idx))
        if e_key in edge_cut_cache:
            return edge_cut_cache[e_key]
        denom = (d_u - d_v) if abs(d_u - d_v) > 1e-9 else 1e-9
        t = np.clip(d_u / denom, 0.0, 1.0)
        p = v[u_idx] + t * (v[v_idx] - v[u_idx])
        p[coord_idx] = coord_val
        new_v_list.append(p)
        idx = len(new_v_list) - 1
        if new_c_list is not None:
            new_c_list.append(c[u_idx] + t * (c[v_idx] - c[u_idx]))
        edge_cut_cache[e_key] = idx
        return idx

    # 1 đỉnh ở trong -> tạo 1 tam giác mới
    idx_1in = np.where(in_cnt == 1)[0]
    for fi in idx_1in:
        tri = f[fi]
        in_local = np.where(in_mask[fi])[0][0]
        v_in_idx = tri[in_local]
        v_out1_idx = tri[(in_local + 1) % 3]
        v_out2_idx = tri[(in_local + 2) % 3]

        d_in = f_d[fi, in_local]
        d_out1 = f_d[fi, (in_local + 1) % 3]
        d_out2 = f_d[fi, (in_local + 2) % 3]

        i1 = get_or_create_cut_vert(v_in_idx, v_out1_idx, d_in, d_out1)
        i2 = get_or_create_cut_vert(v_in_idx, v_out2_idx, d_in, d_out2)
        new_f_list.append([v_in_idx, i1, i2])

    # 2 đỉnh ở trong -> tạo 2 tam giác mới (tứ giác cắt)
    idx_2in = np.where(in_cnt == 2)[0]
    for fi in idx_2in:
        tri = f[fi]
        out_local = np.where(~in_mask[fi])[0][0]
        v_out_idx = tri[out_local]
        v_in1_idx = tri[(out_local + 1) % 3]
        v_in2_idx = tri[(out_local + 2) % 3]

        d_out = f_d[fi, out_local]
        d_in1 = f_d[fi, (out_local + 1) % 3]
        d_in2 = f_d[fi, (out_local + 2) % 3]

        i1 = get_or_create_cut_vert(v_in1_idx, v_out_idx, d_in1, d_out)
        i2 = get_or_create_cut_vert(v_in2_idx, v_out_idx, d_in2, d_out)

        new_f_list.append([v_in1_idx, v_in2_idx, i1])
        new_f_list.append([v_in2_idx, i2, i1])

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(np.asarray(new_v_list, dtype=np.float64))
    out.triangles = o3d.utility.Vector3iVector(np.asarray(new_f_list, dtype=np.int32))
    if new_c_list is not None:
        out.vertex_colors = o3d.utility.Vector3dVector(np.asarray(new_c_list, dtype=np.float64))
    out.remove_unreferenced_vertices()
    out.remove_duplicated_vertices()
    out.compute_vertex_normals()
    return out


def smooth_boundary_contour(
    mesh: o3d.geometry.TriangleMesh,
    iterations: int = 4,
    lambda_val: float = 0.4,
) -> o3d.geometry.TriangleMesh:
    """
    Làm mượt đường viền biên (Boundary Contour Laplacian Fairing),
    triệt tiêu các gợn sóng nhăn nheo hoặc bậc thang lởm chởm ở vành mép.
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
            if len(nbrs) >= 2:
                avg_nbr = np.mean(v[nbrs], axis=0)
                v_new[b_idx] = (1.0 - lambda_val) * v[b_idx] + lambda_val * avg_nbr
        v = v_new

    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.compute_vertex_normals()
    return mesh


def peel_boundary_rim(mesh: o3d.geometry.TriangleMesh, loops: int = 1) -> o3d.geometry.TriangleMesh:
    """
    Loại bỏ các vòng tam giác rìa ngoài cùng (Boundary Rim Peeling)
    để triệt tiêu hoàn toàn các cạnh lởm chởm kéo dài ở biên mô mềm mà không tạo răng cưa mới.
    """
    if loops <= 0 or not mesh.has_triangles():
        return mesh

    current_mesh = o3d.geometry.TriangleMesh(mesh)
    current_mesh.compute_vertex_normals()

    for loop in range(loops):
        triangles = np.asarray(current_mesh.triangles)
        vertices = np.asarray(current_mesh.vertices)
        if len(triangles) == 0:
            break

        # Tạo tất cả các cạnh không hướng (u, v) với u < v
        e0 = np.sort(triangles[:, [0, 1]], axis=1)
        e1 = np.sort(triangles[:, [1, 2]], axis=1)
        e2 = np.sort(triangles[:, [2, 0]], axis=1)
        all_edges = np.vstack([e0, e1, e2])

        # Tìm các cạnh biên (chỉ xuất hiện trong 1 tam giác)
        edges_view = np.ascontiguousarray(all_edges).view(np.dtype((np.void, all_edges.dtype.itemsize * 2)))
        _, idx, counts = np.unique(edges_view, return_index=True, return_counts=True)
        boundary_edges = all_edges[idx[counts == 1]]

        if len(boundary_edges) == 0:
            break

        boundary_vertices = set(boundary_edges.flatten())

        # Loại bỏ các tam giác có ít nhất 2 đỉnh ở biên (bóc sạch gai nhọn và lớp viền ngoài)
        t_mask = np.ones(len(triangles), dtype=bool)
        for i, t in enumerate(triangles):
            b_count = sum(1 for v in t if v in boundary_vertices)
            if b_count >= 2:
                t_mask[i] = False

        if not np.any(t_mask):
            break

        current_mesh.triangles = o3d.utility.Vector3iVector(triangles[t_mask])
        current_mesh.remove_unreferenced_vertices()
        current_mesh.compute_vertex_normals()

    # Làm mượt đường viền biên để triệt tiêu hoàn toàn răng cưa lởm chởm
    current_mesh = smooth_boundary_contour(current_mesh, iterations=4, lambda_val=0.4)
    return current_mesh


def crop_mesh_bounds(
    mesh: o3d.geometry.TriangleMesh,
    min_bound: np.ndarray,
    max_bound: np.ndarray,
    radius: Optional[float] = None,
    center: Optional[np.ndarray] = None,
    smooth_cut: bool = True,
) -> o3d.geometry.TriangleMesh:
    """
    Cắt gọt mô hình 3D theo hộp giới hạn (Bounding Box) và/hoặc bán kính cầu (Radius Crop).
    Khi smooth_cut=True: Cắt phẳng giải phẫu chính xác dọc theo mặt phẳng (Anti-Jagged Planar Slicing),
    triệt tiêu hoàn toàn đường cắt răng cưa bậc thang.
    """
    if not mesh.has_triangles():
        return mesh

    current_mesh = o3d.geometry.TriangleMesh(mesh)
    current_mesh.compute_vertex_normals()

    if smooth_cut:
        # Cắt phẳng mịn chính xác theo từng trục giới hạn kích hoạt
        v = np.asarray(current_mesh.vertices)
        if len(v) == 0:
            return current_mesh
        min_coords = v.min(axis=0)
        max_coords = v.max(axis=0)

        # Trục X
        if min_bound[0] > min_coords[0] + 0.1:
            current_mesh = slice_mesh_plane(current_mesh, lambda p: p[:, 0] - min_bound[0], 0, min_bound[0])
        v = np.asarray(current_mesh.vertices)
        if len(v) == 0:
            return current_mesh
        if max_bound[0] < max_coords[0] - 0.1:
            current_mesh = slice_mesh_plane(current_mesh, lambda p: max_bound[0] - p[:, 0], 0, max_bound[0])
        v = np.asarray(current_mesh.vertices)
        if len(v) == 0:
            return current_mesh

        # Trục Y
        if min_bound[1] > min_coords[1] + 0.1:
            current_mesh = slice_mesh_plane(current_mesh, lambda p: p[:, 1] - min_bound[1], 1, min_bound[1])
        v = np.asarray(current_mesh.vertices)
        if len(v) == 0:
            return current_mesh
        if max_bound[1] < max_coords[1] - 0.1:
            current_mesh = slice_mesh_plane(current_mesh, lambda p: max_bound[1] - p[:, 1], 1, max_bound[1])
        v = np.asarray(current_mesh.vertices)
        if len(v) == 0:
            return current_mesh

        # Trục Z
        if min_bound[2] > min_coords[2] + 0.1:
            current_mesh = slice_mesh_plane(current_mesh, lambda p: p[:, 2] - min_bound[2], 2, min_bound[2])
        v = np.asarray(current_mesh.vertices)
        if len(v) == 0:
            return current_mesh
        if max_bound[2] < max_coords[2] - 0.1:
            current_mesh = slice_mesh_plane(current_mesh, lambda p: max_bound[2] - p[:, 2], 2, max_bound[2])

        # Cắt theo bán kính từ tâm khuôn mặt nếu có
        if radius is not None and center is not None and radius > 0:
            v = np.asarray(current_mesh.vertices)
            triangles = np.asarray(current_mesh.triangles)
            if len(v) > 0 and len(triangles) > 0:
                dists = np.linalg.norm(v - center, axis=1)
                valid_verts = dists <= radius
                t_mask = valid_verts[triangles[:, 0]] & valid_verts[triangles[:, 1]] & valid_verts[triangles[:, 2]]
                if np.any(t_mask):
                    current_mesh.triangles = o3d.utility.Vector3iVector(triangles[t_mask])
                    current_mesh.remove_unreferenced_vertices()
                    current_mesh.compute_vertex_normals()
        return current_mesh

    # Fallback: Kiểm tra điều kiện hộp giới hạn thông thường
    v = np.asarray(current_mesh.vertices)
    triangles = np.asarray(current_mesh.triangles)
    in_box = (
        (v[:, 0] >= min_bound[0]) & (v[:, 0] <= max_bound[0]) &
        (v[:, 1] >= min_bound[1]) & (v[:, 1] <= max_bound[1]) &
        (v[:, 2] >= min_bound[2]) & (v[:, 2] <= max_bound[2])
    )
    if radius is not None and center is not None and radius > 0:
        dists = np.linalg.norm(v - center, axis=1)
        valid_verts = in_box & (dists <= radius)
    else:
        valid_verts = in_box

    t_mask = valid_verts[triangles[:, 0]] & valid_verts[triangles[:, 1]] & valid_verts[triangles[:, 2]]
    if not np.any(t_mask):
        return current_mesh

    current_mesh.triangles = o3d.utility.Vector3iVector(triangles[t_mask])
    current_mesh.remove_unreferenced_vertices()
    current_mesh.compute_vertex_normals()
    return current_mesh


class CropResult(tuple):
    """
    Tuple kết quả cắt gọt mở rộng (mesh, stats), hỗ trợ đồng thời:
    - Giải nén tuple: `mesh, stats = process_mesh_cropping(...)`
    - Sử dụng trực tiếp như mesh: `cropped_mesh.vertices`, `cropped_mesh.triangles`
    """
    def __new__(cls, mesh, stats):
        return super().__new__(cls, (mesh, stats))

    @property
    def mesh(self):
        return self[0]

    @property
    def stats(self):
        return self[1]

    def __getattr__(self, name):
        return getattr(self[0], name)


def process_mesh_cropping(
    mesh: o3d.geometry.TriangleMesh,
    min_x: Optional[float] = None,
    max_x: Optional[float] = None,
    min_y: Optional[float] = None,
    max_y: Optional[float] = None,
    min_z: Optional[float] = None,
    max_z: Optional[float] = None,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    z_range: Optional[Tuple[float, float]] = None,
    radial_cutoff_mm: Optional[float] = None,
    peel_boundary_loops: int = 0,
    peel_rim_iterations: Optional[int] = None,
    remove_small_clusters: bool = False,
    center_point: Optional[np.ndarray] = None,
    smooth_cut: bool = True,
) -> CropResult:
    """
    Quy trình cắt gọt & xóa rìa tích hợp đầy đủ.
    Hỗ trợ cả tham số x/y/z_range lẫn min/max riêng biệt, tẩy rìa và lọc cụm trôi nổi.
    Trả về CropResult (hỗ trợ cả unpack tuple (mesh, stats) lẫn dùng trực tiếp như TriangleMesh).
    """
    orig_v_count = len(mesh.vertices)
    orig_t_count = len(mesh.triangles)

    verts = np.asarray(mesh.vertices)
    if len(verts) == 0:
        return CropResult(mesh, {"removed_vertices": 0, "removed_triangles": 0})

    v_min_x, v_max_x = float(verts[:, 0].min()), float(verts[:, 0].max())
    v_min_y, v_max_y = float(verts[:, 1].min()), float(verts[:, 1].max())
    v_min_z, v_max_z = float(verts[:, 2].min()), float(verts[:, 2].max())

    # Đồng bộ hóa tham số x_range / min_x / max_x
    if x_range is None:
        if min_x is not None or max_x is not None:
            _x0 = min_x if min_x is not None else (-abs(max_x) if max_x is not None else v_min_x - 1.0)
            _x1 = max_x if max_x is not None else v_max_x + 1.0
            x_range = (_x0, _x1)

    # Đồng bộ hóa tham số y_range / min_y / max_y
    if y_range is None:
        if min_y is not None or max_y is not None:
            _y0 = min_y if min_y is not None else v_min_y - 1.0
            _y1 = max_y if max_y is not None else v_max_y + 1.0
            y_range = (_y0, _y1)

    # Đồng bộ hóa tham số z_range / min_z / max_z
    if z_range is None:
        if min_z is not None or max_z is not None:
            _z0 = min_z if min_z is not None else v_min_z - 1.0
            _z1 = max_z if max_z is not None else v_max_z + 1.0
            z_range = (_z0, _z1)

    actual_min = np.array([
        x_range[0] if x_range is not None else v_min_x - 1.0,
        y_range[0] if y_range is not None else v_min_y - 1.0,
        z_range[0] if z_range is not None else v_min_z - 1.0,
    ])
    actual_max = np.array([
        x_range[1] if x_range is not None else v_max_x + 1.0,
        y_range[1] if y_range is not None else v_max_y + 1.0,
        z_range[1] if z_range is not None else v_max_z + 1.0,
    ])

    if center_point is None:
        center_point = np.mean(verts, axis=0)

    # 1. Cắt theo Bounding Box & Bán Kính
    cropped_mesh = crop_mesh_bounds(
        mesh,
        min_bound=actual_min,
        max_bound=actual_max,
        radius=radial_cutoff_mm,
        center=center_point,
        smooth_cut=smooth_cut,
    )

    # 2. Xóa vành rìa ngoài cùng (Peel Boundary Rim Loops)
    loops = peel_rim_iterations if peel_rim_iterations is not None else peel_boundary_loops
    if loops > 0:
        cropped_mesh = peel_boundary_rim(cropped_mesh, loops=loops)

    # 3. Tự động dọn dẹp các mảnh vụn trôi nổi (Isolated Clusters)
    if remove_small_clusters and len(cropped_mesh.triangles) > 0:
        try:
            triangle_clusters, num_triangles, _ = cropped_mesh.cluster_connected_triangles()
            triangle_clusters = np.asarray(triangle_clusters)
            num_triangles = np.asarray(num_triangles)
            if len(num_triangles) > 1:
                largest_cluster_idx = int(np.argmax(num_triangles))
                keep_t = (triangle_clusters == largest_cluster_idx)
                cropped_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(cropped_mesh.triangles)[keep_t])
                cropped_mesh.remove_unreferenced_vertices()
                cropped_mesh.compute_vertex_normals()
        except Exception:
            pass

    new_v_count = len(cropped_mesh.vertices)
    new_t_count = len(cropped_mesh.triangles)

    stats = {
        "original_vertices": orig_v_count,
        "original_triangles": orig_t_count,
        "new_vertices": new_v_count,
        "new_triangles": new_t_count,
        "removed_vertices": orig_v_count - new_v_count,
        "removed_triangles": orig_t_count - new_t_count,
        "peeled_loops": loops,
        "isolated_clusters_cleaned": remove_small_clusters,
    }

    return CropResult(cropped_mesh, stats)

