"""
Update compute_dual_scale_factor_from_pdf_standards signature to include **kwargs and fallback logic.
"""

from pathlib import Path

def update_signatures(repo_root: Path):
    editions = ["aruco_face_3d_cpu", "aruco_face_3d_gpu", "aruco_face_3d_en"]
    for ed in editions:
        calib_file = repo_root / ed / "pipeline" / "module6_calibration.py"
        if not calib_file.exists():
            continue

        with open(calib_file, "r", encoding="utf-8") as f:
            content = f.read()

        is_crlf = "\r\n" in content
        c_work = content.replace("\r\n", "\n")

        old_sig = """    landmarks_3d: Optional[Dict] = None,
    landmarks_2d: Optional[np.ndarray] = None,
    camera_poses: Optional[list] = None,
    camera_matrix: Optional[np.ndarray] = None,
) -> Dict:"""

        new_sig = """    landmarks_3d: Optional[Dict] = None,
    landmarks_2d: Optional[np.ndarray] = None,
    camera_poses: Optional[list] = None,
    camera_matrix: Optional[np.ndarray] = None,
    **kwargs,
) -> Dict:"""

        if old_sig in c_work:
            c_work = c_work.replace(old_sig, new_sig, 1)

            # Ensure kwargs are checked
            kwargs_check = """    # 0. TẦNG 1 (Golden Standard): Giao hội Đa tia Đóng (Closed-form Multi-Ray GCP Triangulation)
    if camera_poses is None and "camera_poses" in kwargs:
        camera_poses = kwargs["camera_poses"]
    if camera_matrix is None and "camera_matrix" in kwargs:
        camera_matrix = kwargs["camera_matrix"]
    multiray_gcp_info = None"""

            c_work = c_work.replace(
                """    # 0. TẦNG 1 (Golden Standard): Giao hội Đa tia Đóng (Closed-form Multi-Ray GCP Triangulation)\n    multiray_gcp_info = None""",
                kwargs_check,
                1
            )

            if is_crlf:
                c_work = c_work.replace("\n", "\r\n")

            with open(calib_file, "w", encoding="utf-8") as f:
                f.write(c_work)
            print(f"[{ed}] Added **kwargs to compute_dual_scale_factor_from_pdf_standards")
        else:
            print(f"[{ed}] Signature already updated or pattern not found.")


if __name__ == "__main__":
    update_signatures(Path(r"d:\Desktop\ar uco"))
