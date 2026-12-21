"""
Studio Cọ Tẩy Xóa & Làm Mờ Thủ Công Tem ArUco / Chữa Lành Da Mặt
(Manual ArUco Brush & Interactive Skin Healing Studio)

Chức năng:
1. Cho phép bác sĩ / người dùng dùng cọ vẽ (Interactive Canvas) trực tiếp lên ảnh hoặc Texture Atlas 2D.
2. Hỗ trợ 3 chế độ xử lý chuyên sâu:
   - 🧹 Tẩy Xóa & Chữa Lành Da Thông Minh (Smart Biometric Inpaint): Tẩy tem, băng dính và tái tạo vân da C^inf.
   - 💧 Làm Mờ & Mịn Viền (Soften / Blur Edge): Làm mịn các góc cạnh vuông, viền dán hoặc bóng lóa.
   - 🎨 Thoa Màu Da Xung Quanh (Skin Tone Healing): Lấy mẫu màu da lân cận và phủ chuyển tiếp tự nhiên.
3. Đồng bộ tức thời (Live 1-Click Update) lên Mô Hình 3D WebGL (Three.js), màu đỉnh (Vertex Colors), file OBJ và file ZIP.
"""

import base64
import os
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image
import streamlit as st

def _patch_streamlit_image_compat():
    try:
        import streamlit.elements.image as st_image
        if not hasattr(st_image, "image_to_url"):
            def _compat_image_to_url(image, width=None, clamp=True, channels="RGB", output_format="PNG", image_id=""):
                try:
                    from streamlit.elements.lib.image_utils import image_to_url as _iu
                    from streamlit.elements.lib.layout_utils import LayoutConfig
                    lc = LayoutConfig(width=width)
                    url = _iu(image, lc, clamp, channels, output_format, image_id)
                    if url:
                        return url
                except Exception:
                    pass
                try:
                    import io, base64
                    buf = io.BytesIO()
                    if hasattr(image, "save"):
                        image.save(buf, format="PNG")
                    else:
                        from PIL import Image
                        Image.fromarray(image).save(buf, format="PNG")
                    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
                except Exception:
                    return ""
            st_image.image_to_url = _compat_image_to_url
    except Exception:
        pass

_patch_streamlit_image_compat()

try:
    from streamlit_drawable_canvas import st_canvas
    _CANVAS_AVAILABLE = True
except ImportError:
    _CANVAS_AVAILABLE = False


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
            np.random.seed(123)
            grain = np.random.normal(0, skin_std * 0.65, img_bgr.shape).astype(np.float32)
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

    np.random.seed(42)
    grain = np.random.normal(0, 3.0, img_bgr.shape).astype(np.float32)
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
        from pipeline.module4c_texturing import rebuild_obj_with_uvs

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


def render_manual_brush_studio(
    res: Dict[str, Any],
    lang: str = "vi",
    key_prefix: str = "manual_brush",
):
    """
    Giao diện Cọ Tẩy Xóa & Làm Mờ Thủ Công tích hợp trong Streamlit.
    """
    is_en = (lang == "en")

    if not _CANVAS_AVAILABLE:
        st.warning(
            "⚠️ Thư viện `streamlit-drawable-canvas` chưa sẵn sàng để vẽ cọ tương tác."
            if not is_en else
            "⚠️ `streamlit-drawable-canvas` library is required for interactive brush editing."
        )
        return

    st.markdown(
        f"""
        <div style="background: #f8fafc; border-left: 4px solid #6366f1; padding: 12px 16px; border-radius: 8px; margin: 12px 0; font-size: 0.88rem; color: #1e293b;">
            <strong>{"🖌️ Hướng Dẫn Sử Dụng Cọ Xóa & Làm Mờ Thủ Công:" if not is_en else "🖌️ Manual Eraser & Skin Healing Brush Instructions:"}</strong><br>
            • {"<strong>Tẩy tem còn sót:</strong> Dùng chuột tô vệt đỏ đè lên tem ArUco hoặc viền băng dính trắng, chọn <em>'Tẩy Xóa Thông Minh'</em>." if not is_en else "<strong>Erase Remaining Markers:</strong> Paint over markers or white tape borders with the brush, then select <em>'Smart Biometric Inpaint'</em>."}<br>
            • {"<strong>Làm mịn viền & xóa nếp gấp:</strong> Chọn <em>'Làm Mờ / Mịn Viền'</em> để xóa nhòa các cạnh gồ ghề hoặc vết bóng lóa." if not is_en else "<strong>Soften Edges:</strong> Select <em>'Soften / Blur Edge'</em> to eliminate harsh seams or specular flare."}<br>
            • {"Bấm nút <strong>'🚀 Cập Nhật Lên Mô Hình 3D'</strong> để xem ngay kết quả trên mô hình 3D bên trên." if not is_en else "Click <strong>'🚀 Apply to 3D Model'</strong> to immediately see changes on the 3D viewer above."}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tex_info = res.get("texture_bundle_info", {})
    tex_path = tex_info.get("texture_path")

    # Xác định ảnh mục tiêu đang chỉnh sửa
    opt_cam = res.get("optimal_camera_info", {})
    front_path = opt_cam.get("best_frame_path") or (res.get("frame_paths", [None])[0] if res.get("frame_paths") else None)

    col_t1, col_t2 = st.columns([1, 1])
    with col_t1:
        target_mode = st.radio(
            "Mục tiêu chỉnh sửa:" if not is_en else "Target Image to Edit:",
            ["texture", "frontal"],
            format_func=lambda x: {
                "texture": "🗺️ Bản Đồ Texture 3D (Khuyến Nghị — Áp thẳng lên 3D)" if not is_en else "🗺️ 3D Texture Atlas Map (Recommended - Directly on 3D)",
                "frontal": "👤 Ảnh Khung Hình Trực Diện (Frontal Photo Frame)" if not is_en else "👤 Frontal View Video Frame",
            }[x],
            key=f"{key_prefix}_target_mode",
            horizontal=True,
        )

    # Chọn đường dẫn ảnh nguồn
    active_img_path = tex_path if target_mode == "texture" else front_path

    if not active_img_path or not os.path.exists(active_img_path):
        st.info("ℹ️ Chưa tìm thấy ảnh texture hoặc khung hình để chỉnh sửa cọ." if not is_en else "ℹ️ No texture image or frontal frame available for brush editing.")
        return

    # Lưu bản gốc ban đầu vào session_state để hoàn tác
    backup_key = f"{key_prefix}_original_img_backup_{target_mode}"
    working_key = f"{key_prefix}_working_img_{target_mode}"

    if backup_key not in st.session_state:
        loaded = cv2.imread(active_img_path)
        if loaded is not None:
            st.session_state[backup_key] = loaded.copy()
            st.session_state[working_key] = loaded.copy()

    current_bgr = st.session_state.get(working_key)
    if current_bgr is None:
        current_bgr = cv2.imread(active_img_path)
        st.session_state[working_key] = current_bgr.copy()

    # Điều khiển cọ vẽ
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        brush_mode = st.selectbox(
            "Chế độ cọ:" if not is_en else "Brush Action:",
            ["inpaint", "soften", "clone"],
            format_func=lambda x: {
                "inpaint": "🧹 Tẩy Xóa & Chữa Lành Da (Smart Inpaint)" if not is_en else "🧹 Smart Biometric Inpaint (Erase)",
                "soften": "💧 Làm Mờ / Mịn Viền (Soften / Blur Edge)" if not is_en else "💧 Soften / Blur Edge (Smooth)",
                "clone": "🎨 Thoa Màu Da Xung Quanh (Skin Tone Healing)" if not is_en else "🎨 Skin Tone Healing (Clone)",
            }[x],
            key=f"{key_prefix}_brush_mode",
        )
    with col_c2:
        brush_size = st.slider(
            "Kích thước cọ (px):" if not is_en else "Brush Size (px):",
            min_value=6,
            max_value=70,
            value=24,
            step=2,
            key=f"{key_prefix}_brush_size",
        )
    with col_c3:
        feather_val = st.slider(
            "Độ mềm biên (Feathering px):" if not is_en else "Edge Feathering (px):",
            min_value=7,
            max_value=35,
            value=21,
            step=2,
            key=f"{key_prefix}_feather",
        )

    # Hiển thị Canvas tương tác
    h_orig, w_orig = current_bgr.shape[:2]
    # Resize ảnh nền cho vừa vặn màn hình (Max width 680px)
    display_w = min(680, w_orig)
    display_h = int(h_orig * (display_w / float(w_orig)))

    img_rgb = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2RGB)
    pil_bg = Image.fromarray(img_rgb).resize((display_w, display_h), Image.Resampling.BILINEAR)

    st.caption(
        f"🎨 **Khung Vẽ Cọ ({display_w}x{display_h}px - Tương ứng ảnh gốc {w_orig}x{h_orig}px):** "
        + ("Giữ chuột trái để tô vệt đỏ lên vùng cần xóa hoặc làm mờ." if not is_en else "Click and drag to paint over areas to heal or blur.")
    )

    canvas_result = st_canvas(
        fill_color="rgba(255, 0, 0, 0.0)",
        stroke_width=brush_size,
        stroke_color="rgba(239, 68, 68, 0.55)",
        background_image=pil_bg,
        update_streamlit=True,
        height=display_h,
        width=display_w,
        drawing_mode="freedraw",
        key=f"{key_prefix}_canvas",
        display_toolbar=True,
    )

    # Các nút thao tác
    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        if st.button(
            "⚡ Áp Dụng Vệt Cọ (Apply Effect)" if not is_en else "⚡ Apply Brush Effect",
            type="primary",
            use_container_width=True,
            key=f"{key_prefix}_apply_btn",
        ):
            if canvas_result is not None and canvas_result.image_data is not None:
                # Trích xuất mask từ alpha hoặc red channel của nét vẽ
                drawn_arr = canvas_result.image_data
                mask_display = (drawn_arr[:, :, 3] > 20) | (drawn_arr[:, :, 0] > 100)

                if np.any(mask_display):
                    with st.spinner("Đang áp dụng hiệu ứng cọ..." if not is_en else "Applying brush effect..."):
                        # Phóng to mask về kích thước gốc của ảnh
                        full_mask = cv2.resize(
                            mask_display.astype(np.uint8) * 255,
                            (w_orig, h_orig),
                            interpolation=cv2.INTER_NEAREST,
                        )

                        if brush_mode == "inpaint":
                            healed = apply_brush_smart_inpaint(
                                current_bgr, full_mask, inpaint_radius=11, feather_px=feather_val
                            )
                        elif brush_mode == "soften":
                            healed = apply_brush_soften_blur(
                                current_bgr, full_mask, blur_ksize=25, feather_px=feather_val
                            )
                        else:
                            healed = apply_brush_skin_clone(
                                current_bgr, full_mask, feather_px=feather_val
                            )

                        st.session_state[working_key] = healed
                        st.success(
                            "✅ Đã xử lý vệt cọ thành công! Bấm '🚀 Cập Nhật Lên Mô Hình 3D' để đồng bộ."
                            if not is_en else
                            "✅ Brush applied successfully! Click '🚀 Apply to 3D Model' to update 3D."
                        )
                        st.rerun()
                else:
                    st.warning("⚠️ Hãy vẽ vệt cọ lên vùng cần xóa trước khi bấm Áp dụng." if not is_en else "⚠️ Please paint over an area before clicking Apply.")

    with btn_col2:
        if st.button(
            "🚀 Cập Nhật Lên Mô Hình 3D" if not is_en else "🚀 Apply to 3D Model",
            type="secondary",
            use_container_width=True,
            key=f"{key_prefix}_update_3d_btn",
        ):
            with st.spinner("Đang đồng bộ kết cấu mới lên mô hình 3D..." if not is_en else "Synchronizing texture to 3D model..."):
                ok = update_3d_model_texture(res, current_bgr, texture_path=tex_path)
                if ok:
                    st.session_state.pipeline_result = res
                    st.success("🎉 Đã cập nhật thành công lên mô hình 3D và file OBJ!" if not is_en else "🎉 3D model texture and OBJ updated successfully!")
                    st.rerun()
                else:
                    st.error("❌ Không thể cập nhật mô hình 3D." if not is_en else "❌ Failed to update 3D model.")

    with btn_col3:
        if st.button(
            "🔄 Khôi Phục Bản Gốc" if not is_en else "🔄 Reset to Original",
            use_container_width=True,
            key=f"{key_prefix}_reset_btn",
        ):
            if backup_key in st.session_state:
                orig = st.session_state[backup_key]
                st.session_state[working_key] = orig.copy()
                update_3d_model_texture(res, orig, texture_path=tex_path)
                st.session_state.pipeline_result = res
                st.info("ℹ️ Đã hoàn tác trở về ảnh gốc ban đầu." if not is_en else "ℹ️ Reverted back to original image.")
                st.rerun()
