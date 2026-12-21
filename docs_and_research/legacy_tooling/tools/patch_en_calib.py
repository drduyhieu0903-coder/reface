"""
Patch aruco_face_3d_en/pipeline/module6_calibration.py with multiray_gcp_info initialization.
"""

from pathlib import Path

def patch_en():
    file_path = Path(r"d:\Desktop\ar uco\aruco_face_3d_en\pipeline\module6_calibration.py")
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    is_crlf = "\r\n" in content
    c_work = content.replace("\r\n", "\n")

    target = "    # 1. Global video-wide aggregation of marker ID sightings"

    insertion = """    # 0. TIER 1 (Golden Standard): Closed-form Multi-Ray GCP Triangulation (meyerls/aruco-estimator)
    if camera_poses is None and "camera_poses" in kwargs:
        camera_poses = kwargs["camera_poses"]
    if camera_matrix is None and "camera_matrix" in kwargs:
        camera_matrix = kwargs["camera_matrix"]
    multiray_gcp_info = None
    if camera_poses is not None and len(camera_poses) >= 2:
        try:
            multiray_gcp_info = compute_multiray_gcp_metric_scale(
                marker_summary_list=marker_summary_list,
                camera_poses=camera_poses,
                camera_matrix=camera_matrix,
                forehead_marker_size_mm=forehead_marker_size_mm,
                cheek_marker_size_mm=cheek_marker_size_mm,
                chin_marker_size_mm=chin_marker_size_mm,
                min_views=3,
            )
        except Exception as e_mr:
            print(f"[Module 6 EN] Multi-Ray GCP notice: {e_mr}")

    # 1. Global video-wide aggregation of marker ID sightings"""

    if target in c_work:
        c_work = c_work.replace(target, insertion, 1)
        if is_crlf:
            c_work = c_work.replace("\n", "\r\n")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(c_work)
        print("SUCCESSFULLY PATCHED aruco_face_3d_en/pipeline/module6_calibration.py")
    else:
        print("Target not found!")

if __name__ == "__main__":
    patch_en()
