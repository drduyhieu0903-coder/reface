"""
Script to integrate motion UX/UI enhancements from motion.py into app.py
across all 3 editions (EN, CPU, GPU), keeping 100% of existing functionality and layouts intact.
"""

from pathlib import Path


MOTION_HEADER_CODE = """
# Import and Inject Academic UX/UI Motion & Animations
try:
    from utils.motion import (
        inject_academic_motion_css,
        render_academic_stage_loader,
        render_frame_library_waiting,
        aruco_waiting_context,
        extract_real_frame_library_metrics,
    )
except ImportError:
    try:
        from motion import (
            inject_academic_motion_css,
            render_academic_stage_loader,
            render_frame_library_waiting,
            aruco_waiting_context,
            extract_real_frame_library_metrics,
        )
    except ImportError:
        def inject_academic_motion_css(): pass
        def render_academic_stage_loader(*a, **k): pass
        def render_frame_library_waiting(*a, **k): pass
        from contextlib import contextmanager
        @contextmanager
        def aruco_waiting_context(*a, **k): yield None

inject_academic_motion_css()
"""


def upgrade_en_app(file_path: Path):
    text = file_path.read_text(encoding="utf-8")

    # 1. Inject motion CSS after st.set_page_config
    if "inject_academic_motion_css()" not in text:
        cfg_tag = '    initial_sidebar_state="expanded",\n)'
        idx = text.find(cfg_tag)
        if idx != -1:
            ins_pos = idx + len(cfg_tag)
            text = text[:ins_pos] + "\n" + MOTION_HEADER_CODE + text[ins_pos:]
            print(f"Injected motion CSS in {file_path}")

    # 2. Add motion_loader to Tab 1 reconstruction
    pbar_target = '        progress_bar = st.progress(0)\n        status_text = st.empty()\n        log_container = st.expander('
    pbar_replacement = '        progress_bar = st.progress(0)\n        status_text = st.empty()\n        motion_loader = st.empty()\n        log_container = st.expander('
    if pbar_target in text:
        text = text.replace(pbar_target, pbar_replacement)

    # Step 1 motion loader
    s1_target = '            status_text.info("Step 1/7: Extracting & filtering sharp frames from video (Module 1)...")'
    s1_repl = '''            status_text.info("Step 1/7: Extracting & filtering sharp frames from video (Module 1)...")
            render_academic_stage_loader(
                motion_loader,
                mode="aruco_lock",
                title="Step 1-3: Sub-pixel ArUco Extraction & Frame Sharpness Analysis...",
                subtitle="OpenCV solvePnP • Parallax Keyframe Gating • Metric Ground Truth",
            )'''
    if s1_target in text and 'title="Step 1-3:' not in text:
        text = text.replace(s1_target, s1_repl)

    # Step 4 motion loader
    s4_target = '            status_text.info(f"Step 4/7: Reconstructing 3D craniofacial anatomy from 478 landmarks{colmap_badge} & multi-view fusion (Module 4)...")'
    s4_repl = '''            status_text.info(f"Step 4/7: Reconstructing 3D craniofacial anatomy from 478 landmarks{colmap_badge} & multi-view fusion (Module 4)...")
            render_academic_stage_loader(
                motion_loader,
                mode="mesh_scan",
                title="Step 4-5: Reconstructing 3D Craniofacial Anatomy (478 Landmarks)...",
                subtitle="MediaPipe FaceLandmarker • Poisson Surface Curvature Reconstruction",
            )'''
    if s4_target in text and 'title="Step 4-5:' not in text:
        text = text.replace(s4_target, s4_repl)

    # Step 7 motion loader
    s7_target = '            status_text.info("Step 7/7: 1:1 Metric scaling (Dual PDF 30mm/15mm), morphometric cleft quantification & Bilateral ICP registration (Module 6)...")'
    s7_repl = '''            status_text.info("Step 7/7: 1:1 Metric scaling (Dual PDF 30mm/15mm), morphometric cleft quantification & Bilateral ICP registration (Module 6)...")
            render_academic_stage_loader(
                motion_loader,
                mode="icp_converge",
                title="Step 6-7: 1:1 Metric Scaling & Procrustes-ICP Symmetry Alignment...",
                subtitle="Dual Marker Calibration • Bilateral Mirror Registration • FAS Quantification",
            )'''
    if s7_target in text and 'title="Step 6-7:' not in text:
        text = text.replace(s7_target, s7_repl)

    # Clear motion loader on complete
    success_target = '            status_text.success("🎉 1:1 Metric 3D Reconstruction Pipeline Completed Successfully!")'
    success_repl = '''            status_text.success("🎉 1:1 Metric 3D Reconstruction Pipeline Completed Successfully!")
            motion_loader.empty()'''
    if success_target in text and 'motion_loader.empty()' not in text:
        text = text.replace(success_target, success_repl)

    # Clear motion loader on error
    err_target = '        except Exception as e:\n            status_text.error(f"❌ Pipeline Execution Failed: {str(e)}")'
    err_repl = '        except Exception as e:\n            motion_loader.empty()\n            status_text.error(f"❌ Pipeline Execution Failed: {str(e)}")'
    if err_target in text:
        text = text.replace(err_target, err_repl)

    # 3. Add motion loader in Tab 2 Asymmetry
    asym_run_target = '    if run_btn and can_run:\n        p_bar = st.progress(0)\n        status_box = st.empty()'
    asym_run_repl = '''    if run_btn and can_run:
        p_bar = st.progress(0)
        status_box = st.empty()
        asym_motion = st.empty()
        render_academic_stage_loader(
            asym_motion,
            mode="icp_converge",
            title="Registering Original & Reflected Meshes (Procrustes-ICP)...",
            subtitle="Symmetry-constrained ICP • Bilateral Mid-Sagittal Plane • Signed Distance",
        )'''
    if asym_run_target in text and 'asym_motion = st.empty()' not in text:
        text = text.replace(asym_run_target, asym_run_repl)

    asym_succ_target = '            status_box.success(f"✅ Craniofacial asymmetry quantified in **{time.time() - t_asym_start:.2f}s**! FAS = **{asym_res.fas:.2f}%**, RMSE = **{asym_res.rmse:.3f} mm**.")'
    asym_succ_repl = '''            asym_motion.empty()
            status_box.success(f"✅ Craniofacial asymmetry quantified in **{time.time() - t_asym_start:.2f}s**! FAS = **{asym_res.fas:.2f}%**, RMSE = **{asym_res.rmse:.3f} mm**.")'''
    if asym_succ_target in text and 'asym_motion.empty()' not in text:
        text = text.replace(asym_succ_target, asym_succ_repl)

    asym_err_target = '        except Exception as e_asym:\n            status_box.error(f"Analysis error: {e_asym}")'
    asym_err_repl = '        except Exception as e_asym:\n            asym_motion.empty()\n            status_box.error(f"Analysis error: {e_asym}")'
    if asym_err_target in text:
        text = text.replace(asym_err_target, asym_err_repl)

    # 4. In Tab 6 Frame Library: when res is None, render live frame library waiting widget
    frames_none_target = '    else:\n        st.info("Please click \'START 3D RECONSTRUCTION\' in the \'Reconstruction\' tab to inspect extracted video frames.")'
    frames_none_repl = '''    else:
        st.info("Please click 'START 3D RECONSTRUCTION' in the 'Reconstruction' tab to inspect extracted video frames.")
        render_frame_library_waiting(
            video_name=st.session_state.get("video_path", "data/aruco.mp4"),
            dictionary_name="DICT_4X4_50 (30mm & 15mm)",
            subtitle="Sub-pixel ArUco Extraction • Neutral Expression Filter • PnP Verification",
        )'''
    if frames_none_target in text and 'render_frame_library_waiting(' not in text:
        text = text.replace(frames_none_target, frames_none_repl)

    # 5. In Tab 8 repeatability audit: wrap ICP alignment with aruco_waiting_context
    rep_target = '                with st.spinner("⏳ Performing multi-stage rigid ICP alignment and computing surface deviation heatmap..."): '
    rep_target_alt = '                with st.spinner("⏳ Performing multi-stage rigid ICP alignment and computing surface deviation heatmap..."):'
    rep_repl = '''                with aruco_waiting_context(
                    mode="icp_converge",
                    title="Performing multi-stage rigid ICP alignment and computing surface deviation heatmap...",
                    subtitle="Procrustes-ICP Convergence • Point-to-Plane Distance • Dahlberg Error",
                ):'''
    if rep_target in text:
        text = text.replace(rep_target, rep_repl)
    elif rep_target_alt in text:
        text = text.replace(rep_target_alt, rep_repl)

    file_path.write_text(text, encoding="utf-8")
    print(f"Successfully integrated motion UX into {file_path}")
    return True


def upgrade_vi_app(file_path: Path):
    text = file_path.read_text(encoding="utf-8")

    # 1. Inject motion CSS after st.set_page_config
    if "inject_academic_motion_css()" not in text:
        cfg_tag = '    initial_sidebar_state="expanded",\n)'
        idx = text.find(cfg_tag)
        if idx != -1:
            ins_pos = idx + len(cfg_tag)
            text = text[:ins_pos] + "\n" + MOTION_HEADER_CODE + text[ins_pos:]
            print(f"Injected motion CSS in {file_path}")

    # 2. Add motion_loader to Tab 1 reconstruction
    pbar_target = '        progress_bar = st.progress(0)\n        status_text = st.empty()\n        log_container = st.expander('
    pbar_replacement = '        progress_bar = st.progress(0)\n        status_text = st.empty()\n        motion_loader = st.empty()\n        log_container = st.expander('
    if pbar_target in text:
        text = text.replace(pbar_target, pbar_replacement)

    # Step 1 motion loader
    s1_target = '            status_text.info("Bước 1/7: Đang trích xuất và lọc khung hình sắc nét, khử cử động nhi (Module 1 & 1b)...")'
    s1_repl = '''            status_text.info("Bước 1/7: Đang trích xuất và lọc khung hình sắc nét, khử cử động nhi (Module 1 & 1b)...")
            render_academic_stage_loader(
                motion_loader,
                mode="aruco_lock",
                title="Bước 1-3: Định Vị Điểm Chuẩn ArUco & Trích Xuất Keyframe Quang Học...",
                subtitle="OpenCV solvePnP Sub-pixel • Lọc biểu cảm trung tính • Tỷ lệ mm/px",
            )'''
    if s1_target in text and 'mode="aruco_lock"' not in text:
        text = text.replace(s1_target, s1_repl)

    # Step 4 motion loader
    s4_target = '            status_text.info(f"Bước 4/7: Tái tạo 3D giải phẫu sọ mặt từ 478 mốc giải phẫu{colmap_badge} & hợp nhất đa góc nhìn (Module 4)...")'
    s4_repl = '''            status_text.info(f"Bước 4/7: Tái tạo 3D giải phẫu sọ mặt từ 478 mốc giải phẫu{colmap_badge} & hợp nhất đa góc nhìn (Module 4)...")
            render_academic_stage_loader(
                motion_loader,
                mode="mesh_scan",
                title="Bước 4-5: Tái Tạo Giải Phẫu Sọ Mặt 3D (478 Điểm Mốc Nhân Trắc)...",
                subtitle="MediaPipe Face Landmarker • Phục dựng mặt cong Poisson 3D",
            )'''
    if s4_target in text and 'mode="mesh_scan"' not in text:
        text = text.replace(s4_target, s4_repl)

    # Step 7 motion loader
    s7_target = '            status_text.info("Bước 7/7: Định chuẩn tỷ lệ milimet 1:1 (Bộ chuẩn PDF 30mm/15mm), đo đạc nhân trắc học dị tật & Đăng ký ICP gương (Module 6)...")'
    s7_repl = '''            status_text.info("Bước 7/7: Định chuẩn tỷ lệ milimet 1:1 (Bộ chuẩn PDF 30mm/15mm), đo đạc nhân trắc học dị tật & Đăng ký ICP gương (Module 6)...")
            render_academic_stage_loader(
                motion_loader,
                mode="icp_converge",
                title="Bước 6-7: Chuẩn Hóa Thước Đo 1:1 mm & Hội Tụ Đối Xứng Procrustes-ICP...",
                subtitle="GCP Đa Marker • Đối xứng mặt phẳng đứng giữa MSP • Lượng hóa FAS (%)",
            )'''
    if s7_target in text and 'mode="icp_converge"' not in text:
        text = text.replace(s7_target, s7_repl)

    # Clear motion loader on complete
    success_target = '            status_text.success("🎉 Quy trình phục dựng 3D chuẩn tỷ lệ 1:1 hoàn tất thành công!")'
    success_repl = '''            status_text.success("🎉 Quy trình phục dựng 3D chuẩn tỷ lệ 1:1 hoàn tất thành công!")
            motion_loader.empty()'''
    if success_target in text and 'motion_loader.empty()' not in text:
        text = text.replace(success_target, success_repl)

    # Clear motion loader on error
    err_target = '        except Exception as e:\n            status_text.error(f"❌ Lỗi quy trình phục dựng: {str(e)}")'
    err_repl = '        except Exception as e:\n            motion_loader.empty()\n            status_text.error(f"❌ Lỗi quy trình phục dựng: {str(e)}")'
    if err_target in text:
        text = text.replace(err_target, err_repl)

    # 3. Add motion loader in Tab 2 Asymmetry
    asym_run_target = '    if run_btn and can_run:\n        p_bar = st.progress(0)\n        status_box = st.empty()'
    asym_run_repl = '''    if run_btn and can_run:
        p_bar = st.progress(0)
        status_box = st.empty()
        asym_motion = st.empty()
        render_academic_stage_loader(
            asym_motion,
            mode="icp_converge",
            title="Đang hội tụ đám mây điểm đối xứng sọ mặt (Procrustes-ICP)...",
            subtitle="Mặt phẳng đối xứng MSP • Khoảng cách Signed Distance (mm) • Lượng hóa FAS",
        )'''
    if asym_run_target in text and 'asym_motion = st.empty()' not in text:
        text = text.replace(asym_run_target, asym_run_repl)

    asym_succ_target = '            status_box.success(f"✅ Đã lượng hóa bất đối xứng sọ mặt trong **{time.time() - t_asym_start:.2f}s**! FAS = **{asym_res.fas:.2f}%**, RMSE = **{asym_res.rmse:.3f} mm**.")'
    asym_succ_repl = '''            asym_motion.empty()
            status_box.success(f"✅ Đã lượng hóa bất đối xứng sọ mặt trong **{time.time() - t_asym_start:.2f}s**! FAS = **{asym_res.fas:.2f}%**, RMSE = **{asym_res.rmse:.3f} mm**.")'''
    if asym_succ_target in text and 'asym_motion.empty()' not in text:
        text = text.replace(asym_succ_target, asym_succ_repl)

    asym_err_target = '        except Exception as e_asym:\n            status_box.error(f"Lỗi phân tích: {e_asym}")'
    asym_err_repl = '        except Exception as e_asym:\n            asym_motion.empty()\n            status_box.error(f"Lỗi phân tích: {e_asym}")'
    if asym_err_target in text:
        text = text.replace(asym_err_target, asym_err_repl)

    # 4. In Tab 6 Frame Library: when res is None, render live frame library waiting widget
    frames_none_target = '    else:\n        st.info("Vui lòng bấm \'BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT\' ở tab \'Phục dựng\' để xem các khung hình trích xuất.")'
    frames_none_repl = '''    else:
        st.info("Vui lòng bấm 'BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT' ở tab 'Phục dựng' để xem các khung hình trích xuất.")
        render_frame_library_waiting(
            video_name=st.session_state.get("video_path", "data/aruco.mp4"),
            dictionary_name="DICT_4X4_50 (30mm & 15mm)",
            subtitle="Trích xuất ArUco Sub-pixel • Lọc biểu cảm trung tính • Kiểm định PnP",
        )'''
    if frames_none_target in text and 'render_frame_library_waiting(' not in text:
        text = text.replace(frames_none_target, frames_none_repl)

    # 5. In Tab 8 repeatability audit: wrap ICP alignment with aruco_waiting_context
    rep_target = '                with st.spinner("⏳ Đang thực hiện đăng ký ICP cứng đa giai đoạn và tính bản đồ sai lệch bề mặt..."): '
    rep_target_alt = '                with st.spinner("⏳ Đang thực hiện đăng ký ICP cứng đa giai đoạn và tính bản đồ sai lệch bề mặt..."):'
    rep_repl = '''                with aruco_waiting_context(
                    mode="icp_converge",
                    title="Đang hội tụ đám mây điểm đối xứng sọ mặt (Procrustes-ICP)...",
                    subtitle="Mặt phẳng đối xứng MSP • Khoảng cách Signed Distance (mm) • Sai số lặp Dahlberg",
                ):'''
    if rep_target in text:
        text = text.replace(rep_target, rep_repl)
    elif rep_target_alt in text:
        text = text.replace(rep_target_alt, rep_repl)

    file_path.write_text(text, encoding="utf-8")
    print(f"Successfully integrated motion UX into {file_path}")
    return True


if __name__ == "__main__":
    upgrade_en_app(Path("aruco_face_3d_en/app.py"))
    upgrade_vi_app(Path("aruco_face_3d_cpu/app.py"))
    upgrade_vi_app(Path("aruco_face_3d_gpu/app.py"))
    if Path("aruco_face_3d_gpu/app_vi.py").exists():
        upgrade_vi_app(Path("aruco_face_3d_gpu/app_vi.py"))
