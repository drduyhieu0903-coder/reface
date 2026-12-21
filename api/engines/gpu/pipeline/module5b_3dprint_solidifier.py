"""
Module 5B: Tối Ưu Hóa & Đóng Khối Đặc In 3D Y Tế (Medical 3D Printing Solidifier)
Chuyển đổi bề mặt quét sọ mặt 2.5D hở viền thành mô hình khối đặc kín 100% (Watertight 2-Manifold Solid):
1. Tự động phát hiện và vá kín các vi lỗ giải phẫu (nostril/tear duct micro-holes).
2. Trích xuất vòng chu vi viền sọ mặt chính xác và đùn thành vách đáy phẳng (Posterior Flat Wall).
3. Đóng kín mặt đáy bằng giải thuật phân tam giác đa giác phẳng (Planar Ear-Clipping Triangulation).
4. Loại bỏ các tam giác suy biến, chuẩn hóa vector pháp tuyến hướng ra ngoài.
5. Xuất khẩu tệp STL / OBJ chuẩn hóa 1:1 sẵn sàng nạp thẳng vào máy in 3D y tế (SLA, DLP, FDM).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import open3d as o3d
import trimesh


def find_directed_cycles(b_links: Dict[int, int]) -> List[List[int]]:
    """Tìm tất cả các vòng lặp định hướng không giao cắt (Zero-Dependency Pure Python)."""
    visited = set()
    cycles = []
    for start in list(b_links.keys()):
        if start in visited:
            continue
        path = []
        path_set = set()
        curr = start
        while curr in b_links and curr not in visited and curr not in path_set:
            path.append(curr)
            path_set.add(curr)
            curr = b_links[curr]
        if curr in path_set:
            loop_start = path.index(curr)
            loop = path[loop_start:]
            cycles.append(loop)
            visited.update(loop)
        visited.update(path)
    cycles.sort(key=len, reverse=True)
    return cycles


def ear_clipping_triangulate_2d(poly_pts: np.ndarray) -> List[Tuple[int, int, int]]:
    """
    Phân tam giác đa giác phẳng 2D bất kỳ bằng giải thuật Ear Clipping.
    poly_pts: Mảng (N, 2) tọa độ các đỉnh theo chu vi.
    """
    N = len(poly_pts)
    if N < 3:
        return []

    # Tính diện tích có hướng để kiểm tra chiều quay (CCW)
    area = 0.5 * sum(poly_pts[i, 0] * poly_pts[(i + 1) % N, 1] - poly_pts[(i + 1) % N, 0] * poly_pts[i, 1] for i in range(N))
    indices = list(range(N))
    if area < 0:
        indices.reverse()

    def is_convex(p0, p1, p2):
        return (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) > 1e-7

    def point_in_triangle(pt, a, b, c):
        def sign(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        d1 = sign(pt, a, b)
        d2 = sign(pt, b, c)
        d3 = sign(pt, c, a)
        has_neg = (d1 < -1e-7) or (d2 < -1e-7) or (d3 < -1e-7)
        has_pos = (d1 > 1e-7) or (d2 > 1e-7) or (d3 > 1e-7)
        return not (has_neg and has_pos)

    def is_ear(prev_i, curr_i, next_i, rem_indices):
        p0 = poly_pts[prev_i]
        p1 = poly_pts[curr_i]
        p2 = poly_pts[next_i]
        if not is_convex(p0, p1, p2):
            return False
        for i in rem_indices:
            if i in (prev_i, curr_i, next_i):
                continue
            if point_in_triangle(poly_pts[i], p0, p1, p2):
                return False
        return True

    triangles = []
    rem = list(indices)
    max_iter = len(rem) * 4
    iteration = 0

    while len(rem) > 3 and iteration < max_iter:
        iteration += 1
        n = len(rem)
        ear_found = False
        for idx in range(n):
            prev_i = rem[(idx - 1) % n]
            curr_i = rem[idx]
            next_i = rem[(idx + 1) % n]
            if is_ear(prev_i, curr_i, next_i, rem):
                triangles.append((prev_i, curr_i, next_i))
                rem.pop(idx)
                ear_found = True
                break
        if not ear_found:
            for idx in range(n):
                prev_i = rem[(idx - 1) % n]
                curr_i = rem[idx]
                next_i = rem[(idx + 1) % n]
                if is_convex(poly_pts[prev_i], poly_pts[curr_i], poly_pts[next_i]):
                    triangles.append((prev_i, curr_i, next_i))
                    rem.pop(idx)
                    ear_found = True
                    break
            if not ear_found and len(rem) >= 3:
                triangles.append((rem[0], rem[1], rem[2]))
                rem.pop(1)

    if len(rem) == 3:
        triangles.append((rem[0], rem[1], rem[2]))

    return triangles


def create_watertight_3dprint_solid(
    input_mesh_or_path: Union[str, Path, o3d.geometry.TriangleMesh, trimesh.Trimesh],
    output_stl_path: Optional[Union[str, Path]] = None,
    output_obj_path: Optional[Union[str, Path]] = None,
    back_clearance_mm: float = 20.0,
) -> Tuple[trimesh.Trimesh, Dict]:
    """
    Tự động hóa hoàn toàn quy trình đóng khối đặc in 3D:
    - input_mesh_or_path: Mesh đầu vào dạng đường dẫn tệp hoặc đối tượng TriangleMesh.
    - back_clearance_mm: Khoảng cách từ điểm sâu nhất của mặt đến mặt phẳng đáy sọ (mặc định 20mm).
    - Trả về: (solid_trimesh, report_dict)
    """
    if isinstance(input_mesh_or_path, (str, Path)):
        t_mesh = trimesh.load(str(input_mesh_or_path), force="mesh", process=False)
    elif isinstance(input_mesh_or_path, o3d.geometry.TriangleMesh):
        verts = np.asarray(input_mesh_or_path.vertices)
        tris = np.asarray(input_mesh_or_path.triangles)
        t_mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    elif isinstance(input_mesh_or_path, trimesh.Trimesh):
        t_mesh = input_mesh_or_path.copy()
    else:
        raise ValueError("Định dạng lưới đầu vào không hợp lệ.")

    verts = list(t_mesh.vertices.copy())
    faces = list(t_mesh.faces.copy())

    def get_directed_boundaries(f_list):
        edge_dir = {}
        for f in f_list:
            for i in range(3):
                e = (f[i], f[(i + 1) % 3])
                edge_dir[e] = edge_dir.get(e, 0) + 1
        b_links = {}
        for e, count in edge_dir.items():
            rev_e = (e[1], e[0])
            if rev_e not in edge_dir:
                b_links[e[0]] = e[1]
        return b_links

    # 1. Vá kín tuần tự các vi lỗ nội bộ (lỗ cánh mũi, tuyến lệ)
    for iteration in range(10):
        b_links = get_directed_boundaries(faces)
        cycles = find_directed_cycles(b_links)
        if len(cycles) <= 1:
            break

        for minor in cycles[1:]:
            m_rev = list(reversed(minor))
            if len(m_rev) == 3:
                faces.append([m_rev[0], m_rev[1], m_rev[2]])
            elif len(m_rev) == 4:
                faces.append([m_rev[0], m_rev[1], m_rev[2]])
                faces.append([m_rev[0], m_rev[2], m_rev[3]])
            elif len(m_rev) < 50:
                pts = np.array([verts[i] for i in m_rev])
                normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
                if np.linalg.norm(normal) > 1e-6:
                    normal /= np.linalg.norm(normal)
                else:
                    normal = np.array([0, 0, 1.0])
                u_axis = pts[1] - pts[0]
                u_axis /= max(1e-6, np.linalg.norm(u_axis))
                v_axis = np.cross(normal, u_axis)
                pts_2d = np.column_stack([np.dot(pts, u_axis), np.dot(pts, v_axis)])
                m_tris = ear_clipping_triangulate_2d(pts_2d)
                for i0, i1, i2 in m_tris:
                    faces.append([m_rev[i0], m_rev[i1], m_rev[i2]])

    # 2. Lấy vòng chu vi chính (Primary Perimeter Loop)
    b_links_final = get_directed_boundaries(faces)
    cycles_final = find_directed_cycles(b_links_final)

    if not cycles_final:
        # Đã là khối kín sẵn
        solid_mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    else:
        primary_loop = cycles_final[0]
        verts_arr = np.array(verts, dtype=np.float64)
        z_min = float(verts_arr[:, 2].min())
        back_z = z_min - back_clearance_mm

        # Tạo đỉnh đáy sau sọ (Back Wall Vertices)
        back_idx_map = {}
        for v_idx in primary_loop:
            v = verts_arr[v_idx]
            back_v = np.array([v[0], v[1], back_z])
            new_i = len(verts)
            verts.append(back_v)
            back_idx_map[v_idx] = new_i

        # 3. Tạo vách bên (Side Skirt Faces)
        N_loop = len(primary_loop)
        for i in range(N_loop):
            v1 = primary_loop[i]
            v2 = primary_loop[(i + 1) % N_loop]
            bv1 = back_idx_map[v1]
            bv2 = back_idx_map[v2]
            faces.append([v1, bv2, v2])
            faces.append([v1, bv1, bv2])

        # 4. Đóng đáy phẳng (Flat Posterior Cap)
        back_loop_rev = [back_idx_map[v] for v in reversed(primary_loop)]
        back_pts_2d = np.array([[verts[v][0], verts[v][1]] for v in back_loop_rev])
        back_tris = ear_clipping_triangulate_2d(back_pts_2d)

        for i0, i1, i2 in back_tris:
            v0 = back_loop_rev[i0]
            v1 = back_loop_rev[i1]
            v2 = back_loop_rev[i2]
            faces.append([v0, v1, v2])

        solid_mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)

    # 5. Dọn dẹp hình học: Lọc tam giác suy biến & sửa pháp tuyến
    non_degen = np.array([len(set(f)) == 3 for f in solid_mesh.faces])
    solid_mesh.update_faces(non_degen)
    solid_mesh.update_faces(solid_mesh.unique_faces())
    trimesh.repair.fix_normals(solid_mesh)
    trimesh.repair.fix_winding(solid_mesh)

    vol_cm3 = round(solid_mesh.volume / 1000.0, 2) if solid_mesh.is_watertight else 0.0
    extents = [round(float(x), 1) for x in solid_mesh.extents]

    report = {
        "is_watertight": bool(solid_mesh.is_watertight),
        "vertices_count": len(solid_mesh.vertices),
        "faces_count": len(solid_mesh.faces),
        "volume_cm3": vol_cm3,
        "bounding_box_mm": {
            "width_x": extents[0],
            "height_y": extents[1],
            "depth_z": extents[2],
        },
        "printability_verdict": "SẴN SÀNG IN 3D Y TẾ (100% Watertight Solid)" if solid_mesh.is_watertight else "Cần kiểm tra lại viền",
    }

    # Xuất tệp nếu có chỉ định đường dẫn
    if output_stl_path:
        out_stl = Path(output_stl_path)
        out_stl.parent.mkdir(parents=True, exist_ok=True)
        solid_mesh.export(str(out_stl))
        report["stl_path"] = str(out_stl)

    if output_obj_path:
        out_obj = Path(output_obj_path)
        out_obj.parent.mkdir(parents=True, exist_ok=True)
        solid_mesh.export(str(out_obj))
        report["obj_path"] = str(out_obj)

    return solid_mesh, report
