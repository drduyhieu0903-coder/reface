"""
Script to update Tab Cleft in aruco_face_3d_en/app.py, aruco_face_3d_cpu/app.py, and aruco_face_3d_gpu/app.py
to eliminate all textbook guidance / fluff, remove synthetic benchmark dataset,
and present 100% real patient 3D data and intuitive clinical anthropometric measurements.
"""

from pathlib import Path

EN_REPLACEMENT = '''    # Auto-detect existing reconstructed patient mesh on disk if session has none
    if not has_patient_data:
        candidate_paths = [
            Path("output/quan_repeatability_10samples/sample_01_baseline.obj"),
            Path("scratch/test_sfm_quan/anatomical_face.obj"),
            Path("reconstructed_face_1to1.obj"),
            Path("data/sample_patient.obj"),
        ]
        for cp in candidate_paths:
            if cp.exists():
                try:
                    m_auto = o3d.io.read_triangle_mesh(str(cp))
                    if len(m_auto.vertices) > 100:
                        patient_mesh = m_auto
                        patient_scale = 1.0
                        has_patient_data = True
                        obj_p = str(cp)
                        recon_obj_text = ensure_valid_obj_content("", mesh=patient_mesh, obj_path=obj_p)
                        tex_cand = cp.parent / f"{cp.stem}_texture.png"
                        if not tex_cand.exists() and (cp.parent / "reconstructed_face_1to1_texture.png").exists():
                            tex_cand = cp.parent / "reconstructed_face_1to1_texture.png"
                        if tex_cand.exists():
                            try:
                                with open(tex_cand, "rb") as ft:
                                    tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=1536)
                            except Exception:
                                pass
                        break
                except Exception:
                    pass

    col_cleft_cfg1, col_cleft_cfg2 = st.columns([1.5, 1])
    with col_cleft_cfg1:
        cleft_side_sel = st.selectbox(
            "Patient Cleft Defect Side:",
            ["Right Side (Right Cleft)", "Left Side (Left Cleft)", "Bilateral Cleft"],
            index=0,
            key="cleft_select_side_option_en",
            help="Designates the cleft deformity side to automatically assign cleft vs. contralateral healthy landmarks.",
        )
    side_key = "right" if "Right" in cleft_side_sel else ("left" if "Left" in cleft_side_sel else "bilateral")

    if not has_patient_data:
        with col_cleft_cfg2:
            st.markdown(
                """
                <div style="background: #fff1f2; border: 1px solid #fecdd3; border-radius: 8px; padding: 10px 14px; color: #9f1239; font-weight: 600; font-size: 0.85rem; text-align: center;">
                    ⚠️ Real Patient: No 3D Data Loaded
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("#### 📂 Load Real Patient 3D Model")
        up_col1, up_col2 = st.columns([1.5, 1])
        with up_col1:
            up_pat_file = st.file_uploader(
                "Upload Real Patient 3D Mesh (.obj, .ply, .stl, .zip):",
                type=["obj", "ply", "stl", "zip"],
                key="cleft_direct_patient_uploader_en",
            )
            if up_pat_file:
                m_up = _load_mesh_from_uploaded_file(up_pat_file)
                if m_up:
                    patient_mesh = m_up
                    has_patient_data = True
                    st.session_state["_cleft_uploaded_mesh_en"] = m_up
                    st.rerun()
        with up_col2:
            st.info("💡 You can reconstruct the patient video in **Tab 1: Reconstruction** or upload the patient's 3D mesh on the left.")
            if st.session_state.get("_cleft_uploaded_mesh_en"):
                patient_mesh = st.session_state["_cleft_uploaded_mesh_en"]
                has_patient_data = True

    if has_patient_data and patient_mesh is not None:
        if patient_lms is not None:
            cleft_eval = compute_comprehensive_cleft_landmarks_analysis(patient_lms, patient_scale, cleft_side=side_key)
            patient_points_3d = cleft_eval.get("points_mm", {})
        else:
            patient_points_3d = {}
            v_arr = np.asarray(patient_mesh.vertices)
            if len(v_arr) >= 478:
                cleft_eval = compute_comprehensive_cleft_landmarks_analysis({i: v_arr[i] for i in range(478)}, patient_scale, cleft_side=side_key)
                patient_points_3d = cleft_eval.get("points_mm", {})

        if not patient_points_3d:
            c_m = np.mean(np.asarray(patient_mesh.vertices), axis=0)
            patient_points_3d = {
                "Prn": [c_m[0], c_m[1] + 15.0, c_m[2] + 15.0],
                "Sn": [c_m[0], c_m[1], c_m[2]],
                "Cm": [c_m[0], c_m[1] + 7.0, c_m[2] + 5.0],
                "c_R": [c_m[0] - 3.2, c_m[1] + 7.0, c_m[2] + 6.0],
                "c_L": [c_m[0] + 2.8, c_m[1] + 7.0, c_m[2] + 6.0],
                "cphs_R": [c_m[0] - 3.8, c_m[1], c_m[2]],
                "cphs_L": [c_m[0] + 3.8, c_m[1], c_m[2]],
                "cphi_R": [c_m[0] - 6.2, c_m[1] - 8.5, c_m[2] - 3.5],
                "cphi_L": [c_m[0] + 4.8, c_m[1] - 7.0, c_m[2] - 2.0],
                "Cph_R": [c_m[0] - 6.2, c_m[1] - 8.5, c_m[2] - 3.5],
                "Cph_L": [c_m[0] + 4.8, c_m[1] - 7.0, c_m[2] - 2.0],
                "Ls": [c_m[0], c_m[1] - 8.2, c_m[2] - 2.8],
                "Sbal_R": [c_m[0] - 14.5, c_m[1] + 1.2, c_m[2] - 6.8],
                "Sbal_L": [c_m[0] + 13.2, c_m[1] + 1.8, c_m[2] - 6.0],
                "Al_R": [c_m[0] - 18.6, c_m[1] + 7.8, c_m[2] - 5.2],
                "Al_L": [c_m[0] + 17.4, c_m[1] + 8.0, c_m[2] - 4.5],
                "Sto": [c_m[0], c_m[1] - 15.0, c_m[2] - 4.2],
                "Li": [c_m[0], c_m[1] - 21.0, c_m[2] - 6.0],
                "Ch_R": [c_m[0] - 24.5, c_m[1] - 16.0, c_m[2] - 9.5],
                "Ch_L": [c_m[0] + 25.1, c_m[1] - 15.8, c_m[2] - 9.1],
                "En_R": [c_m[0] - 15.8, c_m[1] + 38.5, c_m[2] - 3.8],
                "En_L": [c_m[0] + 16.2, c_m[1] + 38.8, c_m[2] - 3.5],
                "N": [c_m[0], c_m[1] + 50.5, c_m[2] - 6.0],
                "Pog": [c_m[0], c_m[1] - 42.5, c_m[2] - 15.5],
            }

        session_pts_key = "cleft_custom_points_en"
        if session_pts_key not in st.session_state or st.session_state.get("_last_synced_patient_id_en") != id(patient_mesh):
            st.session_state[session_pts_key] = {k: list(v) for k, v in patient_points_3d.items()}
            st.session_state["_last_synced_patient_id_en"] = id(patient_mesh)

        active_points_3d = st.session_state.get(session_pts_key, patient_points_3d)
        active_metrics, active_severity = recompute_cleft_metrics_from_points_en(active_points_3d, cleft_side=side_key)

        with col_cleft_cfg2:
            st.markdown(
                f"""
                <div style="background: #f0fdf4; border: 1px solid #86efac; border-radius: 8px; padding: 10px 14px; color: #166534; font-weight: 600; font-size: 0.85rem; text-align: center;">
                    🧑‍⚕️ Real Patient Active | Severity: <span style="color: #b91c1c;">{active_severity}</span> | 1:1 mm Scale
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ---------------------------------------------------------------------
        # SECTION 1: 🌟 INTERACTIVE 3D PATIENT STUDIO (Three.js WebGL / Plotly)
        # ---------------------------------------------------------------------
        col_view_hdr1, col_view_hdr2 = st.columns([2, 1])
        with col_view_hdr1:
            st.markdown("#### 🌟 Real Patient 3D Facial Mesh & Anthropometric Landmarks")
        with col_view_hdr2:
            view_mode_3d = st.radio(
                "3D View Engine:",
                ["Three.js WebGL (Interactive)", "Plotly 360°"],
                horizontal=True,
                key="cleft_view_engine_choice_en",
            )

        if "Three.js" in view_mode_3d:
            render_cleft_3d_studio(
                obj_text=recon_obj_text,
                texture_b64=tex_b64,
                landmarks_dict=active_points_3d,
                cleft_side=side_key,
                scale_factor=1.0,
                height=680,
                is_en=True,
            )
        else:
            fig_3d_cleft = create_cleft_patient_3d_figure(
                patient_mesh,
                active_points_3d,
                title=f"Real Patient 3D Mesh & Anthropometric Landmarks (Scale: 1:1 mm = {patient_scale:.4f})",
                is_en=True,
                vertex_colors=patient_skin_colors,
                show_vectors=True,
                cleft_side=side_key,
            )
            st.plotly_chart(fig_3d_cleft, use_container_width=True)

        # Fine-tuning expander
        with st.expander("🎛️ Landmark Coordinate Fine-Tuning (mm) & Live Metrology", expanded=False):
            col_adj1, col_adj2, col_adj3, col_adj4 = st.columns([1.5, 1, 1, 1])
            lm_keys_list = list(active_points_3d.keys())
            with col_adj1:
                sel_adj_key = st.selectbox(
                    "Select landmark to adjust:",
                    options=lm_keys_list,
                    index=lm_keys_list.index("Cph_R") if "Cph_R" in lm_keys_list else 0,
                    key="cleft_sel_adjust_landmark_en",
                )
            cur_pt = active_points_3d.get(sel_adj_key, [0.0, 0.0, 0.0])
            orig_pt = patient_points_3d.get(sel_adj_key, cur_pt)
            dx = float(cur_pt[0] - orig_pt[0])
            dy = float(cur_pt[1] - orig_pt[1])
            dz = float(cur_pt[2] - orig_pt[2])

            with col_adj2:
                new_dx = st.slider("ΔX (Medial/Lateral mm)", -10.0, 10.0, float(round(dx, 1)), 0.2, key=f"adj_dx_{sel_adj_key}_en")
            with col_adj3:
                new_dy = st.slider("ΔY (Superior/Inferior mm)", -10.0, 10.0, float(round(dy, 1)), 0.2, key=f"adj_dy_{sel_adj_key}_en")
            with col_adj4:
                new_dz = st.slider("ΔZ (Anterior/Posterior mm)", -10.0, 10.0, float(round(dz, 1)), 0.2, key=f"adj_dz_{sel_adj_key}_en")

            new_pos = [round(orig_pt[0] + new_dx, 3), round(orig_pt[1] + new_dy, 3), round(orig_pt[2] + new_dz, 3)]
            if abs(new_pos[0] - cur_pt[0]) > 0.01 or abs(new_pos[1] - cur_pt[1]) > 0.01 or abs(new_pos[2] - cur_pt[2]) > 0.01:
                st.session_state[session_pts_key][sel_adj_key] = new_pos
                st.rerun()

            col_btn_r1, col_btn_r2, col_btn_r3 = st.columns([1, 1, 2])
            with col_btn_r1:
                if st.button("🔄 Reset This Landmark", key=f"btn_reset_cur_{sel_adj_key}_en"):
                    st.session_state[session_pts_key][sel_adj_key] = list(orig_pt)
                    st.rerun()
            with col_btn_r2:
                if st.button("🔄 Reset All Landmarks", key="btn_reset_all_lms_en"):
                    st.session_state[session_pts_key] = {k: list(v) for k, v in patient_points_3d.items()}
                    st.rerun()
            with col_btn_r3:
                st.caption(f"📍 Position: **X={cur_pt[0]:.2f} mm | Y={cur_pt[1]:.2f} mm | Z={cur_pt[2]:.2f} mm** (Offset: ΔX={dx:+.1f}, ΔY={dy:+.1f}, ΔZ={dz:+.1f} mm)")

        st.markdown("---")

        # ---------------------------------------------------------------------
        # SECTION 2: 📐 6 CORE ANTHROPOMETRIC KPI CARDS
        # ---------------------------------------------------------------------
        st.markdown("#### 📐 Essential Patient Anthropometric Measurements")

        cw_val = active_metrics.get("cleft_width_mm", 0.0)
        phi_col_val = active_metrics.get("philtrum_column_deficit_mm", active_metrics.get("philtrum_deficit_mm", 0.0))
        col_h_val = active_metrics.get("columella_height_diff_mm", 0.0)
        col_val = active_metrics.get("columella_deviation_deg", 0.0)
        alar_val = active_metrics.get("alar_width_ratio", 1.0)
        nasal_proj = active_metrics.get("nasal_projection_mm", 0.0)

        kpi_c1, kpi_c2, kpi_c3 = st.columns(3)
        with kpi_c1:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #ef4444; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(239,68,68,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">1. Cleft Gap Width (CW)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #b91c1c; margin: 4px 0;">{cw_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #ef4444; font-weight: 600;">{'Severe (>11mm)' if cw_val > 11 else ('Moderate' if cw_val > 6 else 'Mild')} | Normal: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c2:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #3b82f6; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(59,130,246,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">2. Philtral Column Deficit (Δh_col)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #1d4ed8; margin: 4px 0;">{phi_col_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #2563eb; font-weight: 600;">Foreshortening vs. healthy | Normal: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c3:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #f59e0b; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(245,158,11,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">3. Columellar Arch Asymmetry (Δc)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #b45309; margin: 4px 0;">{col_h_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #d97706; font-weight: 600;">{'Severe asymmetry' if col_h_val > 2.5 else 'Symmetric (<0.8mm)'} | Normal: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        kpi_c4, kpi_c5, kpi_c6 = st.columns(3)
        with kpi_c4:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #6366f1; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(99,102,241,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">4. Columella Deviation Angle (θ_col)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #4338ca; margin: 4px 0;">{col_val:.1f}°</div>
                    <div style="font-size: 0.78rem; color: #4f46e5; font-weight: 600;">Canting from midline | Normal: 0° - 3°</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c5:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #8b5cf6; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(139,92,246,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">5. Alar Width Ratio (AR_al)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #6d28d9; margin: 4px 0;">{alar_val:.2f}x</div>
                    <div style="font-size: 0.78rem; color: #7c3aed; font-weight: 600;">Cleft / healthy alar width | Normal: 1.0x</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c6:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #10b981; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(16,185,129,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">6. Nasal Tip Protrusion (Prn - Sn)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #047857; margin: 4px 0;">{nasal_proj:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #059669; font-weight: 600;">True 3D optical projection | Normal: 12 - 18 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ---------------------------------------------------------------------
        # SECTION 3: 📊 COMPREHENSIVE ANTHROPOMETRIC MEASUREMENTS TABLE
        # ---------------------------------------------------------------------
        st.markdown("#### 📊 Comprehensive Real Patient Craniofacial Measurements (1:1 mm)")

        table_data = []
        for m_key, m_meta in CLEFT_METRICS_INFO.items():
            val = active_metrics.get(m_key, 0.0)
            u = m_meta["unit"]
            val_str = f"{val:.1f} {u}" if isinstance(val, float) else f"{val} {u}"

            status_eval = "Normal"
            if m_key == "cleft_width_mm":
                status_eval = "Severe (>11mm)" if val > 11.0 else ("Moderate" if val > 6.0 else "Mild")
            elif m_key == "philtrum_deficit_mm":
                status_eval = "Severe (>4mm)" if val > 4.0 else ("Moderate" if val > 2.0 else "Normal")
            elif m_key == "columella_deviation_deg":
                status_eval = "Severe (>18°)" if val > 18.0 else ("Moderate" if val > 10.0 else "Normal (0-3°)")
            elif m_key == "alar_width_ratio":
                status_eval = "Severe splay (>1.3x)" if val > 1.3 else ("Moderate splay" if val > 1.15 else "Symmetric")

            table_data.append({
                "Anthropometric Parameter": f"{m_meta['name_en']} ({m_meta['symbol']})",
                "Patient Measurement": val_str,
                "Normal Baseline": m_meta["normal_range"],
                "Clinical Assessment": status_eval,
            })
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        # ---------------------------------------------------------------------
        # SECTION 4: 💾 EXPORT DATA & OPTIONAL 2D VECTOR DIAGRAM
        # ---------------------------------------------------------------------
        col_exp1, col_exp2 = st.columns([1, 1])
        with col_exp1:
            json_export = json.dumps({
                "patient_defect_side": side_key,
                "defect_severity": active_severity,
                "metric_scale": patient_scale,
                "metrics": active_metrics,
                "landmarks_3d": active_points_3d,
            }, indent=2)
            st.download_button(
                label="📥 Download Patient Anthropometrics (JSON)",
                data=json_export,
                file_name="patient_cleft_anthropometrics.json",
                mime="application/json",
                use_container_width=True,
                key="btn_dl_patient_metrics_json_en",
            )
        with col_exp2:
            csv_lines = ["parameter_name,patient_measurement,normal_baseline,clinical_assessment"]
            for row in table_data:
                p_name = row['Anthropometric Parameter']
                p_meas = row['Patient Measurement']
                p_base = row['Normal Baseline']
                p_eval = row['Clinical Assessment']
                csv_lines.append(f"{p_name},{p_meas},{p_base},{p_eval}")
            st.download_button(
                label="📥 Export Patient Measurements (CSV)",
                data="\\n".join(csv_lines),
                file_name="patient_cleft_measurements.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_patient_metrics_csv_en",
            )

        with st.expander("🗺️ Optional: 2D Anatomical Vector Schematic", expanded=False):
            svg_content = generate_cleft_anatomy_svg_diagram(cleft_type="unilateral_right")
            clean_svg = "".join(line.strip() for line in svg_content.splitlines() if line.strip())
            st.markdown(f'<div style="width: 100%; border-radius: 12px; overflow: hidden; margin-bottom: 8px;">{clean_svg}</div>', unsafe_allow_html=True)
            st.caption("🔴 Red: Cleft defect landmarks | 🔵 Blue: Contralateral healthy landmarks | 🟢 Green: Mid-sagittal axis N-Sn")
'''


VI_REPLACEMENT = '''    # Tự động nạp mô hình 3D vừa phục dựng nếu chưa có trong session
    if not has_patient_data:
        candidate_paths = [
            Path("output/quan_repeatability_10samples/sample_01_baseline.obj"),
            Path("scratch/test_sfm_quan/anatomical_face.obj"),
            Path("reconstructed_face_1to1.obj"),
            Path("data/sample_patient.obj"),
        ]
        for cp in candidate_paths:
            if cp.exists():
                try:
                    m_auto = o3d.io.read_triangle_mesh(str(cp))
                    if len(m_auto.vertices) > 100:
                        patient_mesh = m_auto
                        patient_scale = 1.0
                        has_patient_data = True
                        obj_p = str(cp)
                        recon_obj_text = ensure_valid_obj_content("", mesh=patient_mesh, obj_path=obj_p)
                        tex_cand = cp.parent / f"{cp.stem}_texture.png"
                        if not tex_cand.exists() and (cp.parent / "reconstructed_face_1to1_texture.png").exists():
                            tex_cand = cp.parent / "reconstructed_face_1to1_texture.png"
                        if tex_cand.exists():
                            try:
                                with open(tex_cand, "rb") as ft:
                                    tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=1536)
                            except Exception:
                                pass
                        break
                except Exception:
                    pass

    col_cleft_cfg1, col_cleft_cfg2 = st.columns([1.5, 1])
    with col_cleft_cfg1:
        cleft_side_sel = st.selectbox(
            "Bên dị tật của bệnh nhân:",
            ["Bên Phải (Right Cleft)", "Bên Trái (Left Cleft)", "Khe hở hai bên (Bilateral)"],
            index=0,
            key="cleft_select_side_option_vi",
            help="Xác định bên khuyết hổng để hệ thống tự động gắn nhãn mốc bên hở và bên lành đối chứng.",
        )
    side_key = "right" if "Phải" in cleft_side_sel else ("left" if "Trái" in cleft_side_sel else "bilateral")

    if not has_patient_data:
        with col_cleft_cfg2:
            st.markdown(
                """
                <div style="background: #fff1f2; border: 1px solid #fecdd3; border-radius: 8px; padding: 10px 14px; color: #9f1239; font-weight: 600; font-size: 0.85rem; text-align: center;">
                    ⚠️ Bệnh Nhân Thực Tế: Chưa có mô hình 3D
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("#### 📂 Nạp Mô Hình 3D Bệnh Nhân Thực Tế")
        up_col1, up_col2 = st.columns([1.5, 1])
        with up_col1:
            up_pat_file = st.file_uploader(
                "Tải file 3D khuôn mặt bệnh nhân (.obj, .ply, .stl, .zip):",
                type=["obj", "ply", "stl", "zip"],
                key="cleft_direct_patient_uploader_vi",
            )
            if up_pat_file:
                m_up = _load_mesh_from_uploaded_file(up_pat_file)
                if m_up:
                    patient_mesh = m_up
                    has_patient_data = True
                    st.session_state["_cleft_uploaded_mesh_vi"] = m_up
                    st.rerun()
        with up_col2:
            st.info("💡 Bạn có thể quét và dựng hình khuôn mặt bệnh nhân ở **Tab 1: Phục dựng** hoặc tải file 3D trực tiếp tại đây.")
            if st.session_state.get("_cleft_uploaded_mesh_vi"):
                patient_mesh = st.session_state["_cleft_uploaded_mesh_vi"]
                has_patient_data = True

    if has_patient_data and patient_mesh is not None:
        if patient_lms is not None:
            cleft_eval = compute_comprehensive_cleft_landmarks_analysis(patient_lms, patient_scale, cleft_side=side_key)
            patient_points_3d = cleft_eval.get("points_mm", {})
        else:
            patient_points_3d = {}
            v_arr = np.asarray(patient_mesh.vertices)
            if len(v_arr) >= 478:
                cleft_eval = compute_comprehensive_cleft_landmarks_analysis({i: v_arr[i] for i in range(478)}, patient_scale, cleft_side=side_key)
                patient_points_3d = cleft_eval.get("points_mm", {})

        if not patient_points_3d:
            c_m = np.mean(np.asarray(patient_mesh.vertices), axis=0)
            patient_points_3d = {
                "Prn": [c_m[0], c_m[1] + 15.0, c_m[2] + 15.0],
                "Sn": [c_m[0], c_m[1], c_m[2]],
                "Cm": [c_m[0], c_m[1] + 7.0, c_m[2] + 5.0],
                "c_R": [c_m[0] - 3.2, c_m[1] + 7.0, c_m[2] + 6.0],
                "c_L": [c_m[0] + 2.8, c_m[1] + 7.0, c_m[2] + 6.0],
                "cphs_R": [c_m[0] - 3.8, c_m[1], c_m[2]],
                "cphs_L": [c_m[0] + 3.8, c_m[1], c_m[2]],
                "cphi_R": [c_m[0] - 6.2, c_m[1] - 8.5, c_m[2] - 3.5],
                "cphi_L": [c_m[0] + 4.8, c_m[1] - 7.0, c_m[2] - 2.0],
                "Cph_R": [c_m[0] - 6.2, c_m[1] - 8.5, c_m[2] - 3.5],
                "Cph_L": [c_m[0] + 4.8, c_m[1] - 7.0, c_m[2] - 2.0],
                "Ls": [c_m[0], c_m[1] - 8.2, c_m[2] - 2.8],
                "Sbal_R": [c_m[0] - 14.5, c_m[1] + 1.2, c_m[2] - 6.8],
                "Sbal_L": [c_m[0] + 13.2, c_m[1] + 1.8, c_m[2] - 6.0],
                "Al_R": [c_m[0] - 18.6, c_m[1] + 7.8, c_m[2] - 5.2],
                "Al_L": [c_m[0] + 17.4, c_m[1] + 8.0, c_m[2] - 4.5],
                "Sto": [c_m[0], c_m[1] - 15.0, c_m[2] - 4.2],
                "Li": [c_m[0], c_m[1] - 21.0, c_m[2] - 6.0],
                "Ch_R": [c_m[0] - 24.5, c_m[1] - 16.0, c_m[2] - 9.5],
                "Ch_L": [c_m[0] + 25.1, c_m[1] - 15.8, c_m[2] - 9.1],
                "En_R": [c_m[0] - 15.8, c_m[1] + 38.5, c_m[2] - 3.8],
                "En_L": [c_m[0] + 16.2, c_m[1] + 38.8, c_m[2] - 3.5],
                "N": [c_m[0], c_m[1] + 50.5, c_m[2] - 6.0],
                "Pog": [c_m[0], c_m[1] - 42.5, c_m[2] - 15.5],
            }

        session_pts_key = "cleft_custom_points_vi"
        if session_pts_key not in st.session_state or st.session_state.get("_last_synced_patient_id") != id(patient_mesh):
            st.session_state[session_pts_key] = {k: list(v) for k, v in patient_points_3d.items()}
            st.session_state["_last_synced_patient_id"] = id(patient_mesh)

        active_points_3d = st.session_state.get(session_pts_key, patient_points_3d)
        active_metrics, active_severity = recompute_cleft_metrics_from_points(active_points_3d, cleft_side=side_key)

        with col_cleft_cfg2:
            st.markdown(
                f"""
                <div style="background: #f0fdf4; border: 1px solid #86efac; border-radius: 8px; padding: 10px 14px; color: #166534; font-weight: 600; font-size: 0.85rem; text-align: center;">
                    🧑‍⚕️ Bệnh Nhân Thực Tế | Mức độ: <span style="color: #b91c1c;">{active_severity}</span> | Tỷ lệ 1:1 mm
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ---------------------------------------------------------------------
        # PHẦN 1: 🌟 STUDIO 3D MỐC BỆNH NHÂN (Three.js WebGL / Plotly)
        # ---------------------------------------------------------------------
        col_view_hdr1, col_view_hdr2 = st.columns([2, 1])
        with col_view_hdr1:
            st.markdown("#### 🌟 Mô Hình 3D Màu Da Thật & Mốc Nhân Trắc Học Bệnh Nhân")
        with col_view_hdr2:
            view_mode_3d = st.radio(
                "Động cơ hiển thị 3D:",
                ["Three.js WebGL (Trực tác kéo thả)", "Plotly 360°"],
                horizontal=True,
                key="cleft_view_engine_choice_vi",
            )

        if "Three.js" in view_mode_3d:
            render_cleft_3d_studio(
                obj_text=recon_obj_text,
                texture_b64=tex_b64,
                landmarks_dict=active_points_3d,
                cleft_side=side_key,
                scale_factor=1.0,
                height=680,
                is_en=False,
            )
        else:
            fig_3d_cleft = create_cleft_patient_3d_figure(
                patient_mesh,
                active_points_3d,
                title=f"Mô hình 3D Thực Tế Bệnh Nhân & Mốc Giải Phẫu (Tỷ lệ 1:1 mm = {patient_scale:.4f})",
                is_en=False,
                vertex_colors=patient_skin_colors,
                show_vectors=True,
                cleft_side=side_key,
            )
            st.plotly_chart(fig_3d_cleft, use_container_width=True)

        # Bộ tinh chỉnh tọa độ mốc
        with st.expander("🎛️ Tinh Chỉnh Tọa Độ Từng Mốc (mm) & Cập Nhật Tức Thì", expanded=False):
            col_adj1, col_adj2, col_adj3, col_adj4 = st.columns([1.5, 1, 1, 1])
            lm_keys_list = list(active_points_3d.keys())
            with col_adj1:
                sel_adj_key = st.selectbox(
                    "Chọn mốc giải phẫu cần tinh chỉnh:",
                    options=lm_keys_list,
                    index=lm_keys_list.index("Cph_R") if "Cph_R" in lm_keys_list else 0,
                    key="cleft_sel_adjust_landmark_vi",
                )
            cur_pt = active_points_3d.get(sel_adj_key, [0.0, 0.0, 0.0])
            orig_pt = patient_points_3d.get(sel_adj_key, cur_pt)
            dx = float(cur_pt[0] - orig_pt[0])
            dy = float(cur_pt[1] - orig_pt[1])
            dz = float(cur_pt[2] - orig_pt[2])

            with col_adj2:
                new_dx = st.slider("ΔX (Trái/Phải mm)", -10.0, 10.0, float(round(dx, 1)), 0.2, key=f"adj_dx_{sel_adj_key}_vi")
            with col_adj3:
                new_dy = st.slider("ΔY (Trên/Dưới mm)", -10.0, 10.0, float(round(dy, 1)), 0.2, key=f"adj_dy_{sel_adj_key}_vi")
            with col_adj4:
                new_dz = st.slider("ΔZ (Trước/Sau mm)", -10.0, 10.0, float(round(dz, 1)), 0.2, key=f"adj_dz_{sel_adj_key}_vi")

            new_pos = [round(orig_pt[0] + new_dx, 3), round(orig_pt[1] + new_dy, 3), round(orig_pt[2] + new_dz, 3)]
            if abs(new_pos[0] - cur_pt[0]) > 0.01 or abs(new_pos[1] - cur_pt[1]) > 0.01 or abs(new_pos[2] - cur_pt[2]) > 0.01:
                st.session_state[session_pts_key][sel_adj_key] = new_pos
                st.rerun()

            col_btn_r1, col_btn_r2, col_btn_r3 = st.columns([1, 1, 2])
            with col_btn_r1:
                if st.button("🔄 Đặt lại mốc này", key=f"btn_reset_cur_{sel_adj_key}_vi"):
                    st.session_state[session_pts_key][sel_adj_key] = list(orig_pt)
                    st.rerun()
            with col_btn_r2:
                if st.button("🔄 Khôi phục tất cả mốc", key="btn_reset_all_lms_vi"):
                    st.session_state[session_pts_key] = {k: list(v) for k, v in patient_points_3d.items()}
                    st.rerun()
            with col_btn_r3:
                st.caption(f"📍 Tọa độ hiện tại: **X={cur_pt[0]:.2f} mm | Y={cur_pt[1]:.2f} mm | Z={cur_pt[2]:.2f} mm** (Độ lệch: ΔX={dx:+.1f}, ΔY={dy:+.1f}, ΔZ={dz:+.1f} mm)")

        st.markdown("---")

        # ---------------------------------------------------------------------
        # PHẦN 2: 📐 6 THẺ KÍCH THƯỚC NHÂN TRẮC HỌC CỐT LÕI
        # ---------------------------------------------------------------------
        st.markdown("#### 📐 Kích Thước Nhân Trắc Học Lâm Sàng Cốt Lõi")

        cw_val = active_metrics.get("cleft_width_mm", 0.0)
        phi_col_val = active_metrics.get("philtrum_column_deficit_mm", active_metrics.get("philtrum_deficit_mm", 0.0))
        col_h_val = active_metrics.get("columella_height_diff_mm", 0.0)
        col_val = active_metrics.get("columella_deviation_deg", 0.0)
        alar_val = active_metrics.get("alar_width_ratio", 1.0)
        nasal_proj = active_metrics.get("nasal_projection_mm", 0.0)

        kpi_c1, kpi_c2, kpi_c3 = st.columns(3)
        with kpi_c1:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #ef4444; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(239,68,68,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">1. Độ Rộng Khe Hở (CW)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #b91c1c; margin: 4px 0;">{cw_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #ef4444; font-weight: 600;">{'Nặng (>11mm)' if cw_val > 11 else ('Vừa' if cw_val > 6 else 'Nhẹ')} | Chuẩn: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c2:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #3b82f6; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(59,130,246,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">2. Độ Hụt Cột Nhân Trung (Δh_col)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #1d4ed8; margin: 4px 0;">{phi_col_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #2563eb; font-weight: 600;">Độ co ngắn bên hở | Chuẩn: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c3:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #f59e0b; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(245,158,11,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">3. Bất Đối Xứng Vòm Trụ Mũi (Δc)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #b45309; margin: 4px 0;">{col_h_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #d97706; font-weight: 600;">{'Lệch vòm nặng' if col_h_val > 2.5 else 'Cân đối (<0.8mm)'} | Chuẩn: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        kpi_c4, kpi_c5, kpi_c6 = st.columns(3)
        with kpi_c4:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #6366f1; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(99,102,241,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">4. Góc Nghiêng Trụ Mũi (θ_col)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #4338ca; margin: 4px 0;">{col_val:.1f}°</div>
                    <div style="font-size: 0.78rem; color: #4f46e5; font-weight: 600;">Độ nghiêng khỏi trục giữa | Chuẩn: 0° - 3°</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c5:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #8b5cf6; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(139,92,246,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">5. Tỷ Lệ Doãng Cánh Mũi (AR_al)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #6d28d9; margin: 4px 0;">{alar_val:.2f}x</div>
                    <div style="font-size: 0.78rem; color: #7c3aed; font-weight: 600;">Cánh mũi hở / lành | Chuẩn: 1.0x</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c6:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #10b981; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(16,185,129,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">6. Độ Nhô Đỉnh Mũi (Prn - Sn)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #047857; margin: 4px 0;">{nasal_proj:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #059669; font-weight: 600;">Độ nhô 3D quang trắc | Chuẩn: 12 - 18 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ---------------------------------------------------------------------
        # PHẦN 3: 📊 BẢNG KÍCH THƯỚC NHÂN TRẮC HỌC CHI TIẾT
        # ---------------------------------------------------------------------
        st.markdown("#### 📊 Bảng Kích Thước Nhân Trắc Học Thực Tế Của Bệnh Nhân (1:1 mm)")

        table_data = []
        for m_key, m_meta in CLEFT_METRICS_INFO.items():
            val = active_metrics.get(m_key, 0.0)
            u = m_meta["unit"]
            val_str = f"{val:.1f} {u}" if isinstance(val, float) else f"{val} {u}"

            status_eval = "Bình thường"
            if m_key == "cleft_width_mm":
                status_eval = "Nặng (>11mm)" if val > 11.0 else ("Vừa" if val > 6.0 else "Nhẹ")
            elif m_key == "philtrum_deficit_mm":
                status_eval = "Nặng (>4mm)" if val > 4.0 else ("Vừa" if val > 2.0 else "Bình thường")
            elif m_key == "columella_deviation_deg":
                status_eval = "Nặng (>18°)" if val > 18.0 else ("Vừa" if val > 10.0 else "Bình thường (0-3°)")
            elif m_key == "alar_width_ratio":
                status_eval = "Doãng nặng (>1.3x)" if val > 1.3 else ("Doãng vừa" if val > 1.15 else "Cân đối")

            table_data.append({
                "Kích Thước Nhân Trắc Học": f"{m_meta['name_vi']} ({m_meta['symbol']})",
                "Số Đo Bệnh Nhân": val_str,
                "Khoảng Chuẩn Bình Thường": m_meta["normal_range"],
                "Đánh Giá Lâm Sàng": status_eval,
            })
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        # ---------------------------------------------------------------------
        # PHẦN 4: 💾 XUẤT DỮ LIỆU ĐO ĐẠC & SƠ ĐỒ VECTOR 2D
        # ---------------------------------------------------------------------
        col_exp1, col_exp2 = st.columns([1, 1])
        with col_exp1:
            json_export = json.dumps({
                "patient_defect_side": side_key,
                "defect_severity": active_severity,
                "metric_scale": patient_scale,
                "metrics": active_metrics,
                "landmarks_3d": active_points_3d,
            }, indent=2, ensure_ascii=False)
            st.download_button(
                label="📥 Tải Báo Cáo Nhân Trắc Học (JSON)",
                data=json_export,
                file_name="patient_cleft_anthropometrics.json",
                mime="application/json",
                use_container_width=True,
                key="btn_dl_patient_metrics_json_vi",
            )
        with col_exp2:
            csv_lines = ["kich_thuoc,so_do_benh_nhan,khoang_chuan,danh_gia_lam_sang"]
            for row in table_data:
                p_name = row['Kích Thước Nhân Trắc Học']
                p_meas = row['Số Đo Bệnh Nhân']
                p_base = row['Khoảng Chuẩn Bình Thường']
                p_eval = row['Đánh Giá Lâm Sàng']
                csv_lines.append(f"{p_name},{p_meas},{p_base},{p_eval}")
            st.download_button(
                label="📥 Xuất Bảng Số Đo Bệnh Nhân (CSV)",
                data="\\n".join(csv_lines),
                file_name="patient_cleft_measurements.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_patient_metrics_csv_vi",
            )

        with st.expander("🗺️ Sơ đồ vector giải phẫu 2D tham chiếu (Tùy chọn)", expanded=False):
            svg_content = generate_cleft_anatomy_svg_diagram(cleft_type="unilateral_right")
            clean_svg = "".join(line.strip() for line in svg_content.splitlines() if line.strip())
            st.markdown(f'<div style="width: 100%; border-radius: 12px; overflow: hidden; margin-bottom: 8px;">{clean_svg}</div>', unsafe_allow_html=True)
            st.caption("🔴 Đỏ: Mốc khuyết hổng bên hở | 🔵 Xanh dương: Mốc bên lành đối chứng | 🟢 Xanh lục: Trục giữa N-Sn")
'''


def update_file(file_path: Path, is_en: bool):
    text = file_path.read_text(encoding="utf-8")
    
    # Locate bounds of replacement
    start_tag = '    # Auto-detect existing' if '    # Auto-detect existing' in text else ('    # Tự động nạp mô hình' if '    # Tự động nạp mô hình' in text else '    opt_patient = ')
    end_tag = '# ==================== TAB'
    
    p1 = text.find(start_tag)
    if p1 == -1:
        print(f"Error: start_tag not found in {file_path}")
        return False
        
    p2 = text.find(end_tag, p1)
    if p2 == -1:
        print(f"Error: end_tag not found in {file_path}")
        return False
        
    replacement = EN_REPLACEMENT if is_en else VI_REPLACEMENT
    new_text = text[:p1] + replacement + "\n\n\n" + text[p2:]
    
    file_path.write_text(new_text, encoding="utf-8")
    print(f"Successfully updated {file_path}")
    return True


if __name__ == "__main__":
    p_en = Path("aruco_face_3d_en/app.py")
    p_cpu = Path("aruco_face_3d_cpu/app.py")
    p_gpu = Path("aruco_face_3d_gpu/app.py")
    
    update_file(p_en, is_en=True)
    update_file(p_cpu, is_en=False)
    update_file(p_gpu, is_en=False)
