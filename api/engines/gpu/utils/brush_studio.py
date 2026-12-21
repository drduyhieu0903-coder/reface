"""Headless texture healing algorithms extracted from the former UI.

No Streamlit dependency. These are presentation-only texture operations and do
not change measurement landmarks or certify anatomical accuracy.
"""
from __future__ import annotations
import base64
from pathlib import Path
from typing import Any, Dict, Optional
import cv2
import numpy as np

def apply_brush_smart_inpaint(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    inpaint_radius: int = 11,
    feather_px: int = 21,
) -> np.ndarray:
    """
    Tẩy xóa thông minh vùng vẽ cọ bằng thuật toán Telea kết hợp hòa trộn vi mô vân da:
    - Loại bỏ hoàn toàn tem ArUco, viền giấy và băng dính y tế còn sót.
    - Tạo vân da sinh học ngẫu nhiên nhẹ nhàng để tránh cảm giác dẹt bệt.
    """
    if img_bgr is None or mask is None or not np.any(mask > 0):
        return img_bgr

    h, w = img_bgr.shape[:2]
    # Đảm bảo mask có cùng kích thước
    if mask.shape[:2] != (h, w):
        mask_scaled = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        mask_scaled = mask.copy()

    # Mở rộng nhẹ mask để bao trọn viền nét vẽ
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_dil = cv2.dilate(mask_scaled, k_dil)

    # Inpaint bằng Telea
    inpainted = cv2.inpaint(img_bgr, mask_dil, inpaintRadius=max(5, inpaint_radius), flags=cv2.INPAINT_TELEA)

    # Trích xuất độ nhám da tự nhiên xung quanh
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        mask_ring = cv2.bitwise_and(cv2.dilate(mask_dil, k_ring), cv2.bitwise_not(mask_dil))
        if np.any(mask_ring > 0):
            high_freq = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.2)
            skin_std = float(np.std(high_freq[mask_ring > 0]))
            skin_std = np.clip(skin_std, 2.0, 4.5)
            rng = np.random.default_rng(123)
            grain = rng.normal(0, skin_std * 0.65, img_bgr.shape).astype(np.float32)
            grain = cv2.GaussianBlur(grain, (3, 3), 0.5)
            inpainted = np.clip(inpainted.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    except Exception:
        pass

    # Feathering biên chuyển mượt mà
    f_k = max(7, feather_px | 1)
    feather = cv2.GaussianBlur((mask_dil > 0).astype(np.float32), (f_k, f_k), 0)[:, :, None]
    result = np.clip(img_bgr.astype(np.float32) * (1.0 - feather) + inpainted.astype(np.float32) * feather, 0, 255).astype(np.uint8)
    return result


def apply_brush_soften_blur(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    blur_ksize: int = 21,
    feather_px: int = 17,
) -> np.ndarray:
    """
    Làm mờ và hòa tan các cạnh viền sắc nhọn hoặc vết loang dưới vệt cọ vẽ.
    Sử dụng kết hợp bộ lọc song phương (Bilateral) và Gaussian mượt mà.
    """
    if img_bgr is None or mask is None or not np.any(mask > 0):
        return img_bgr

    h, w = img_bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask_scaled = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        mask_scaled = mask.copy()

    k = max(7, blur_ksize | 1)
    blurred_bilateral = cv2.bilateralFilter(img_bgr, d=15, sigmaColor=60, sigmaSpace=60)
    blurred = cv2.GaussianBlur(blurred_bilateral, (k, k), 0)

    f_k = max(7, feather_px | 1)
    feather = cv2.GaussianBlur((mask_scaled > 0).astype(np.float32), (f_k, f_k), 0)[:, :, None]
    result = np.clip(img_bgr.astype(np.float32) * (1.0 - feather) + blurred.astype(np.float32) * feather, 0, 255).astype(np.uint8)
    return result


def apply_brush_skin_clone(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    feather_px: int = 21,
) -> np.ndarray:
    """
    Lấy sắc thái da trung vị xung quanh vết vẽ và phủ đều, kết hợp hòa trộn biên gradient.
    """
    if img_bgr is None or mask is None or not np.any(mask > 0):
        return img_bgr

    h, w = img_bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask_scaled = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        mask_scaled = mask.copy()

    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    mask_dil = cv2.dilate(mask_scaled, k_ring)
    ring = (mask_dil > 0) & (mask_scaled == 0)

    if np.any(ring):
        med_b = float(np.median(img_bgr[:, :, 0][ring]))
        med_g = float(np.median(img_bgr[:, :, 1][ring]))
        med_r = float(np.median(img_bgr[:, :, 2][ring]))
        skin_tone = np.array([med_b, med_g, med_r], dtype=np.float32)
    else:
        skin_tone = np.array([170.0, 155.0, 145.0], dtype=np.float32)

    fill_img = np.zeros_like(img_bgr, dtype=np.float32)
    fill_img[:] = skin_tone

    rng = np.random.default_rng(42)
    grain = rng.normal(0, 3.0, img_bgr.shape).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (3, 3), 0.5)
    fill_img = np.clip(fill_img + grain, 0, 255)

    f_k = max(7, feather_px | 1)
    feather = cv2.GaussianBlur((mask_scaled > 0).astype(np.float32), (f_k, f_k), 0)[:, :, None]
    result = np.clip(img_bgr.astype(np.float32) * (1.0 - feather) + fill_img * feather, 0, 255).astype(np.uint8)
    return result


def update_3d_model_texture(
    res: Dict[str, Any],
    edited_bgr: np.ndarray,
    texture_path: Optional[str] = None,
) -> bool:
    """
    Cập nhật trực tiếp ảnh texture mới vào toàn bộ hệ thống:
    1. Ghi đè file PNG texture trên đĩa.
    2. Tạo lại Base64 WebGL cho Three.js Studio.
    3. Cập nhật màu đỉnh của Open3D TriangleMesh.
    4. Tái tạo lại chuỗi OBJ và file OBJ trên đĩa.
    5. Cập nhật lại file nén ZIP nếu có.
    """
    try:
        import open3d as o3d
        from ..pipeline.module4c_texturing import rebuild_obj_with_uvs

        tex_info = res.get("texture_bundle_info", {})
        if not texture_path:
            texture_path = tex_info.get("texture_path")

        if texture_path:
            cv2.imwrite(str(texture_path), edited_bgr)
            tex_info["texture_path"] = str(texture_path)

        # 1. Base64 cho Three.js WebGL
        WEBGL_MAX_DIM = 1536
        if edited_bgr.shape[0] > WEBGL_MAX_DIM or edited_bgr.shape[1] > WEBGL_MAX_DIM:
            tex_web = cv2.resize(edited_bgr, (WEBGL_MAX_DIM, WEBGL_MAX_DIM), interpolation=cv2.INTER_AREA)
        else:
            tex_web = edited_bgr
        _, tex_buf = cv2.imencode(".jpg", tex_web, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tex_b64 = base64.b64encode(tex_buf.tobytes()).decode("utf-8")
        tex_info["texture_base64"] = tex_b64

        # 2. Cập nhật màu đỉnh trên TriangleMesh
        mesh = res.get("mesh")
        if mesh is not None and mesh.has_vertices():
            obj_text = res.get("recon_obj_text", "")
            # Trích xuất vt từ OBJ text nếu có
            uv_coords = []
            for line in obj_text.splitlines():
                if line.startswith("vt "):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            uv_coords.append((float(parts[1]), float(parts[2])))
                        except ValueError:
                            pass

            if len(uv_coords) == len(mesh.vertices):
                h_t, w_t = edited_bgr.shape[:2]
                uvs = np.asarray(uv_coords)
                u_px = np.clip((uvs[:, 0] * (w_t - 1)).astype(int), 0, w_t - 1)
                v_px = np.clip(((1.0 - uvs[:, 1]) * (h_t - 1)).astype(int), 0, h_t - 1)
                new_colors = np.clip(edited_bgr[v_px, u_px][:, ::-1] / 255.0, 0.0, 1.0)
                mesh.vertex_colors = o3d.utility.Vector3dVector(new_colors)

            # 3. Tái tạo lại chuỗi OBJ
            obj_p = tex_info.get("obj_path") or res.get("out_mesh_path")
            new_obj_text = rebuild_obj_with_uvs(mesh, texture_bundle_info=tex_info, output_obj_path=obj_p)
            res["recon_obj_text"] = new_obj_text

        res["texture_bundle_info"] = tex_info

        # 4. Cập nhật file ZIP nếu có
        zip_p = res.get("zip_bundle_path")
        if zip_p and Path(zip_p).exists():
            import zipfile
            try:
                with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED) as zf:
                    out_mesh = res.get("out_mesh_path")
                    if out_mesh and Path(out_mesh).exists():
                        zf.write(out_mesh, arcname=Path(out_mesh).name)
                    mtl_p = tex_info.get("mtl_path")
                    if mtl_p and Path(mtl_p).exists():
                        zf.write(mtl_p, arcname=Path(mtl_p).name)
                    if texture_path and Path(texture_path).exists():
                        zf.write(texture_path, arcname=Path(texture_path).name)
            except Exception:
                pass

        return True
    except Exception as e:
        print(f"[BrushStudio] update_3d_model_texture warning: {e}")
        return False
