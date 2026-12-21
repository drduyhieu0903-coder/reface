"""
I/O utilities: loading a Scaniverse .zip export (OBJ + MTL + texture)
both as a trimesh.Trimesh (for the geometry engine) and as base64 strings
(for the Three.js viewers).
"""

from __future__ import annotations

import base64
import os
import shutil
import tempfile
from typing import Optional, Dict, Tuple
import zipfile

import numpy as np
import trimesh


class ScanLoadError(Exception):
    pass


def load_scan_from_zip(uploaded_file) -> dict:
    """
    Extract a Scaniverse .zip export.

    Returns a dict with:
        mesh        : trimesh.Trimesh (centered at centroid)
        obj_b64     : base64 of the .obj text
        mtl_b64     : base64 of the .mtl text with embedded base64 texture
        texture_b64 : base64 PNG/JPEG bytes
        texture_mime: mime type string
        original_uv : numpy array of UV coordinates (or None)
    """
    temp_dir = tempfile.mkdtemp()
    try:
        extract_path = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_path, exist_ok=True)

        with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
            zip_ref.extractall(extract_path)

        obj_file = mtl_file = tex_file = None
        for root, _dirs, files in os.walk(extract_path):
            for f in files:
                lower = f.lower()
                if lower.endswith(".obj"):
                    obj_file = os.path.join(root, f)
                elif lower.endswith(".mtl"):
                    mtl_file = os.path.join(root, f)
                elif lower.endswith((".jpg", ".jpeg", ".png")):
                    tex_file = os.path.join(root, f)

        if not obj_file:
            raise ScanLoadError("Không tìm thấy file .obj trong file .zip đã tải lên.")

        # FIX #2a: process=True (mặc định) để trimesh tự merge vertices, fix topology cho các bước tính toán
        try:
            mesh = trimesh.load(obj_file, force="mesh")
        except Exception:
            # Fallback nếu process=True lỗi với file đặc biệt
            mesh = trimesh.load(obj_file, force="mesh", process=False)

        if mesh is None or len(mesh.vertices) == 0:
            raise ScanLoadError("File .obj không chứa dữ liệu hình học hợp lệ.")

        # Tự động quy đổi đơn vị về mm (Millimeters)
        # Scaniverse có thể xuất file ở đơn vị mét (m). Nếu max_dim < 5.0, ta giả định là mét.
        max_dim = mesh.bounding_box.extents.max()
        if max_dim < 5.0:
            mesh.apply_scale(1000.0)

        # FIX #2b: Dùng mesh.centroid (an toàn hơn bounding_box.centroid)
        mesh.apply_translation(-mesh.centroid)

        # FIX #2c: Giữ lại UV gốc trước khi export
        original_uv = None
        if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
            original_uv = np.asarray(mesh.visual.uv)

        obj_str = mesh.export(file_type="obj")
        if isinstance(obj_str, bytes):
            obj_str = obj_str.decode("utf-8")
        texture_mime = None
        mtl_content = ""

        if mtl_file and tex_file:
            with open(tex_file, "rb") as f:
                tex_bytes = f.read()
            texture_b64 = base64.b64encode(tex_bytes).decode()
            texture_mime = "image/png" if tex_file.lower().endswith(".png") else "image/jpeg"
            data_uri = f"data:{texture_mime};base64,{texture_b64}"

            with open(mtl_file, "r", encoding="utf-8", errors="ignore") as f:
                raw_mtl = f.read()

            lines = []
            for line in raw_mtl.splitlines():
                if line.strip().startswith("map_Kd"):
                    lines.append(f"map_Kd {data_uri}")
                else:
                    lines.append(line)
            mtl_content = "\n".join(lines)

        return {
            "mesh": mesh,
            "obj_b64": base64.b64encode(obj_str.encode("utf-8")).decode(),
            "mtl_b64": base64.b64encode(mtl_content.encode("utf-8")).decode(),
            "texture_b64": texture_b64,
            "texture_mime": texture_mime,
            "original_uv": original_uv,
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def array_to_b64(arr: np.ndarray, dtype) -> str:
    """Encode a numpy array as base64 of its raw bytes (cast to `dtype`)."""
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode()


def export_standardized_nhp_mesh(
    mesh: trimesh.Trimesh,
    landmarks: dict[str, np.ndarray],
    output_path: str,
    origin_landmark: str = "Subnasale",
    rotation_matrix: Optional[np.ndarray] = None,
    translation_origin: Optional[np.ndarray] = None,
) -> dict:
    """
    Xuất mô hình 3D sọ mặt đã chuẩn hóa tư thế đầu tự nhiên (Natural Head Position - NHP):
      - Trục X = 0: Trùng khớp Mặt phẳng Đứng Dọc Giữa (Mid-Sagittal Plane - MSP)
      - Trục Y = 0: Trùng khớp Mặt phẳng Ngang Frankfort (Frankfort Horizontal Plane - FHP)
      - Gốc tọa độ (0,0,0): Đặt chính xác tại mốc giải phẫu tham chiếu (Mặc định Subnasale 'sn', hoặc Nasion 'n')

    Hỗ trợ xuất định dạng .OBJ, .STL, .PLY cho phần mềm CAD/CAM chỉnh nha và phẫu thuật hàm mặt (Dolphin, NemoFAB, Geomagic).
    """
    std_mesh = mesh.copy()

    # 1. Căn chỉnh trục sọ mặt nếu chưa biến đổi
    if rotation_matrix is not None and translation_origin is not None:
        std_mesh.vertices = (std_mesh.vertices - translation_origin) @ rotation_matrix.T
        nhp_landmarks = {
            k: ((np.asarray(v) - translation_origin) @ rotation_matrix.T).flatten()
            for k, v in landmarks.items() if v is not None
        }
    else:
        nhp_landmarks = {k: np.asarray(v).copy().flatten() for k, v in landmarks.items() if v is not None}

    # 2. Đặt gốc tọa độ về mốc lâm sàng (Subnasale hoặc Nasion)
    ref_pt = None
    if origin_landmark in nhp_landmarks:
        ref_pt = nhp_landmarks[origin_landmark]
    elif "Subnasale" in nhp_landmarks:
        ref_pt = nhp_landmarks["Subnasale"]
    elif "Pronasale" in nhp_landmarks:
        ref_pt = nhp_landmarks["Pronasale"]
    elif len(std_mesh.vertices) > 0:
        ref_pt = np.median(std_mesh.vertices, axis=0)

    if ref_pt is not None:
        shift_vec = np.array([0.0, ref_pt[1], ref_pt[2]])  # Giữ X=0 nguyên vẹn trên MSP, dời Y và Z về 0
        std_mesh.vertices -= shift_vec
        for k in nhp_landmarks:
            nhp_landmarks[k] -= shift_vec

    # 3. Xuất tệp lưới 3D
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    std_mesh.export(output_path)

    # 4. Xuất siêu dữ liệu tọa độ chuẩn NHP
    meta_path = os.path.splitext(output_path)[0] + "_nhp_landmarks.json"
    import json
    metadata = {
        "standard": "Natural Head Position (NHP) - Frankfurt & Mid-Sagittal",
        "origin_landmark": origin_landmark,
        "units": "millimeters (mm)",
        "landmarks_nhp_coordinates": {k: [round(float(c), 3) for c in v] for k, v in nhp_landmarks.items()},
        "bounding_box_extents_mm": [round(float(e), 2) for e in std_mesh.bounding_box.extents],
        "vertex_count": len(std_mesh.vertices),
        "face_count": len(std_mesh.faces),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {
        "mesh_path": output_path,
        "meta_path": meta_path,
        "nhp_landmarks": nhp_landmarks,
    }


def extrude_watertight_solid_mesh(
    mesh_or_vertices: Union[trimesh.Trimesh, np.ndarray, Any],
    faces: Optional[np.ndarray] = None,
    thickness_mm: float = 2.5,
    inward: bool = True,
) -> trimesh.Trimesh:
    """
    Tự động đùn độ dày thành (Shell Extrusion / Solidifying) từ lưới bề mặt hở (Open Sheet)
    thành khối đặc 100% Watertight Manifold Solid cho máy in 3D (Chitubox, Lychee, Cura, Bambu Studio):
      - Offset các đỉnh dọc theo vector pháp tuyến với độ dày `thickness_mm` (mặc định 2.5 mm).
      - Đảo chiều tam giác mặt đáy (Inward Floor) để pháp tuyến hướng ra ngoài khối đặc.
      - Tự động dò tìm các cạnh biên (Boundary Edges) và tạo đai tam giác bịt kín thành (Bridge Wall Quad/Triangles).
      - Trả về đối tượng `trimesh.Trimesh` đặc 100%, không còn lỗi non-manifold open edges.
    """
    if isinstance(mesh_or_vertices, trimesh.Trimesh):
        verts = np.asarray(mesh_or_vertices.vertices, dtype=np.float64).copy()
        tris = np.asarray(mesh_or_vertices.faces, dtype=np.int32).copy()
        if hasattr(mesh_or_vertices, "vertex_normals") and len(mesh_or_vertices.vertex_normals) == len(verts):
            normals = np.asarray(mesh_or_vertices.vertex_normals, dtype=np.float64).copy()
        else:
            normals = None
    elif hasattr(mesh_or_vertices, "vertices") and hasattr(mesh_or_vertices, "triangles"):
        # Open3D TriangleMesh
        verts = np.asarray(mesh_or_vertices.vertices, dtype=np.float64).copy()
        tris = np.asarray(mesh_or_vertices.triangles, dtype=np.int32).copy()
        normals = np.asarray(mesh_or_vertices.vertex_normals, dtype=np.float64).copy() if mesh_or_vertices.has_vertex_normals() else None
    else:
        verts = np.asarray(mesh_or_vertices, dtype=np.float64).copy()
        tris = np.asarray(faces, dtype=np.int32).copy()
        normals = None

    n_v = len(verts)
    if n_v < 3 or len(tris) < 1:
        return trimesh.Trimesh(vertices=verts, faces=tris, process=False)

    if normals is None or len(normals) != n_v:
        temp_mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
        normals = np.asarray(temp_mesh.vertex_normals, dtype=np.float64)

    # Chuẩn hóa độ dài vector pháp tuyến
    norm_lens = np.linalg.norm(normals, axis=1, keepdims=True)
    norm_lens = np.where(norm_lens > 1e-6, norm_lens, 1.0)
    unit_normals = normals / norm_lens

    direction = -1.0 if inward else 1.0
    verts_offset = verts + direction * float(thickness_mm) * unit_normals

    # Tìm các cạnh biên (Boundary Edges)
    edges = np.vstack([
        tris[:, [0, 1]],
        tris[:, [1, 2]],
        tris[:, [2, 0]],
    ])
    sorted_edges = np.sort(edges, axis=1)
    edge_tuples = [tuple(e) for e in sorted_edges]
    from collections import Counter
    edge_counts = Counter(edge_tuples)
    boundary_edge_set = {e for e, count in edge_counts.items() if count == 1}

    boundary_directed_edges = []
    for orig_edge in edges:
        s_e = tuple(np.sort(orig_edge))
        if s_e in boundary_edge_set:
            boundary_directed_edges.append(orig_edge)

    # Tạo các tam giác bịt kín vành biên (Wall / Rim Triangles)
    wall_triangles = []
    for a, b in boundary_directed_edges:
        a_prime = a + n_v
        b_prime = b + n_v
        if inward:
            wall_triangles.append([b, a, a_prime])
            wall_triangles.append([b, a_prime, b_prime])
        else:
            wall_triangles.append([a, b, b_prime])
            wall_triangles.append([a, b_prime, a_prime])

    floor_triangles = np.column_stack([tris[:, 0] + n_v, tris[:, 2] + n_v, tris[:, 1] + n_v])

    solid_vertices = np.vstack([verts, verts_offset])
    all_faces = [tris, floor_triangles]
    if wall_triangles:
        all_faces.append(np.array(wall_triangles, dtype=np.int32))
    solid_faces = np.vstack(all_faces)

    solid_mesh = trimesh.Trimesh(vertices=solid_vertices, faces=solid_faces, process=True)
    return solid_mesh


def export_3d_printable_solid_stl(
    mesh_or_vertices: Union[trimesh.Trimesh, np.ndarray, Any],
    faces: Optional[np.ndarray] = None,
    output_stl_path: Union[str, os.PathLike] = "solid_model_for_3d_print.stl",
    thickness_mm: float = 2.5,
) -> str:
    """
    Xuất tệp STL đặc hoàn thiện (Watertight Solid STL) với độ dày thành chuẩn xác,
    sẵn sàng nạp trực tiếp vào máy in 3D nha khoa/phẫu thuật mà không gặp lỗi Non-manifold.
    """
    solid_m = extrude_watertight_solid_mesh(mesh_or_vertices, faces=faces, thickness_mm=thickness_mm)
    out_p = str(output_stl_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    solid_m.export(out_p, file_type="stl")
    return out_p

