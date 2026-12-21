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
