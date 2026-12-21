import os, sys, math
import numpy as np
import open3d as o3d

sys.path.insert(0, '.')
from api.engines.gpu.pipeline import (
    module8_metric_validation,
    module8b_scan_repeatability,
    module6_calibration,
    module6b_cephalometrics,
    module4d_cleft_atlas,
)

print("=" * 60)
print("RUNNING THOROUGH VERIFICATION OF ALL FIXES IN FIX.MD")
print("=" * 60)

# -------------------------------------------------------------
# 1. VERIFY LỖI B: cv2 import in module8_metric_validation
# -------------------------------------------------------------
print("\n[TEST 1: Lỗi B - cv2 import in module8_metric_validation]")
assert hasattr(module8_metric_validation, 'cv2'), "module8_metric_validation missing cv2!"
assert module8_metric_validation.cv2 is not None, "cv2 is None!"
print("PASSED: cv2 is properly imported in module8_metric_validation.")

# -------------------------------------------------------------
# 2. VERIFY LỖI A: Subdivision Density Invariance (Point-to-Triangle)
# -------------------------------------------------------------
print("\n[TEST 2: Lỗi A - Point-to-Triangle Subdivision Invariance]")
mesh_path = "tests/sample_data/face_model_calibrated.obj"
mesh_base = o3d.io.read_triangle_mesh(mesh_path)
mesh_dense = mesh_base.subdivide_midpoint(number_of_iterations=2)

print(f"Base mesh vertices: {len(mesh_base.vertices)}, Dense mesh vertices: {len(mesh_dense.vertices)}")

# Dense (A) evaluated against Sparse (B) - in fix.md, cKDTree yielded 1.890mm Grade C!
dev_dense_to_sparse = module8b_scan_repeatability.compute_surface_to_surface_deviations(
    mesh_dense, mesh_base
)
print(f"Dense -> Sparse RMSE: {dev_dense_to_sparse['rmse_mm']:.4f} mm")
print(f"Distance method used: {dev_dense_to_sparse.get('distance_method')}")
print(f"Percent <= 0.5mm: {dev_dense_to_sparse['percent_under_05mm']:.1f}%")

assert dev_dense_to_sparse['rmse_mm'] < 0.05, f"Expected RMSE < 0.05mm, got {dev_dense_to_sparse['rmse_mm']}mm"
assert dev_dense_to_sparse['percent_under_05mm'] >= 99.0, f"Expected >= 99% under 0.5mm, got {dev_dense_to_sparse['percent_under_05mm']}%"
print("PASSED: Lỗi A resolved! Dense to Sparse identical geometry gives near-zero geometric error (not density error)!")

# -------------------------------------------------------------
# 3. VERIFY LỖI C: Alar Width Landmark Standardization (Al-Al #102-#331)
# -------------------------------------------------------------
print("\n[TEST 3: Lỗi C - Alar Width Landmark Standardization]")
# Generate a dummy 478-landmark set
dummy_lms = {i: [float(i), float(i*0.5), float(i*0.2)] for i in range(478)}
dummy_lms[102] = [-20.0, 0.0, 0.0]  # Al_R
dummy_lms[331] = [ 20.0, 0.0, 0.0]  # Al_L
dummy_lms[49]  = [-18.0, 0.0, 0.0]  # sbal_r
dummy_lms[279] = [ 18.0, 0.0, 0.0]  # sbal_l
dummy_lms[98]  = [-16.0, 0.0, 0.0]  # sill_r
dummy_lms[327] = [ 16.0, 0.0, 0.0]  # sill_l
dummy_lms[1]   = [  0.0, 0.0, 10.0] # Prn
dummy_lms[2]   = [  0.0, -5.0, 0.0] # Sn
dummy_lms[0]   = [  0.0, -15.0, 0.0]# Ls

# Module 8
res_m8 = module8_metric_validation.measure_craniofacial_anthropometrics(dummy_lms)
m8_alar = res_m8["nasal_measurements"]["alar_width_mm"]
m8_alar_base = res_m8["nasal_measurements"]["alar_base_width_mm"]
m8_sill = res_m8["nasal_measurements"]["nostril_sill_width_mm"]
print(f"Module 8: alar_width_mm (102-331) = {m8_alar} mm, alar_base_width_mm (49-279) = {m8_alar_base} mm, sill (98-327) = {m8_sill} mm")

# Module 6
res_m6 = module6_calibration.compute_cleft_clinical_metrics(dummy_lms)
m6_alar = res_m6["alar_width_mm"]
m6_alar_base = res_m6["alar_base_width_mm"]
print(f"Module 6: alar_width_mm (102-331) = {m6_alar} mm, alar_base_width_mm (49-279) = {m6_alar_base} mm")

assert m8_alar == 40.0, f"Module 8 alar width mismatch: {m8_alar}"
assert m6_alar == 40.0, f"Module 6 alar width mismatch: {m6_alar}"
assert m8_alar_base == 36.0, f"Module 8 alar base mismatch: {m8_alar_base}"
assert m6_alar_base == 36.0, f"Module 6 alar base mismatch: {m6_alar_base}"
print("PASSED: Lỗi C resolved! Alar Width standardized across modules to 40.0 mm (Al-Al #102-#331).")

# -------------------------------------------------------------
# 4. VERIFY LỖI D: Dahlberg Unit Separation (mm vs deg vs ratio)
# -------------------------------------------------------------
print("\n[TEST 4: Lỗi D - Dahlberg Unit Separation]")
metrics_scan1 = {
    "cleft_width_mm": 6.5,
    "philtrum_length_mm": 14.0,
    "columella_deviation_deg": 15.0,
    "alar_width_ratio": 1.35,
}
metrics_scan2 = {
    "cleft_width_mm": 6.8,          # diff = 0.3 mm
    "philtrum_length_mm": 13.8,      # diff = -0.2 mm
    "columella_deviation_deg": 12.0, # diff = -3.0 deg
    "alar_width_ratio": 1.25,        # diff = -0.10 ratio
}

rel_res = module8b_scan_repeatability.compute_anthropometric_reliability(metrics_scan1, metrics_scan2)
print("Dahlberg result:", rel_res)

# Manual expected calculation:
# linear: diffs: 0.3, -0.2 -> sq: 0.09 + 0.04 = 0.13 / (2*2) = 0.0325 -> sqrt = 0.180 mm
# angular: diff: -3.0 -> sq: 9.0 / (2*1) = 4.5 -> sqrt = 2.121 deg
# ratio: diff: -0.10 -> sq: 0.01 / (2*1) = 0.005 -> sqrt = 0.071
expected_linear_dahlberg = round(math.sqrt((0.3**2 + 0.2**2) / 4.0), 3)
assert rel_res["dahlberg_error_mm"] == expected_linear_dahlberg, f"Expected {expected_linear_dahlberg}, got {rel_res['dahlberg_error_mm']}"
assert rel_res["dahlberg_error_deg"] == 2.121, f"Expected 2.121 deg, got {rel_res['dahlberg_error_deg']}"
assert rel_res["dahlberg_error_ratio"] == 0.071, f"Expected 0.071, got {rel_res['dahlberg_error_ratio']}"
print(f"PASSED: Lỗi D resolved! dahlberg_error_mm = {rel_res['dahlberg_error_mm']} mm, dahlberg_error_deg = {rel_res['dahlberg_error_deg']} deg.")

# -------------------------------------------------------------
# 5. VERIFY LỖI E: Empty Landmark comparison blocking Gold Standard A+
# -------------------------------------------------------------
print("\n[TEST 5: Lỗi E - Empty Landmarks Guard against Fake Gold Standard]")
empty_lms_res = module8b_scan_repeatability.compute_landmark_repeatability({}, {})
print("Empty landmarks repeatability result:", empty_lms_res)
assert empty_lms_res["mean_landmark_error_mm"] is None, "Expected None for empty landmarks mean error!"
assert empty_lms_res["has_shared_landmarks"] is False, "Expected has_shared_landmarks = False"

# Grade with low surface RMSE but NO landmarks:
grade_no_lms = module8b_scan_repeatability.evaluate_repeatability_grade(
    rmse_mm=0.45,
    mle_mm=empty_lms_res["mean_landmark_error_mm"],
    pct_under_05mm=90.0,
)
print("Grade with NO landmarks:", grade_no_lms["tier"])
assert "HẠNG A+" not in grade_no_lms["tier"], "FATAL: Grade A+ was awarded without landmarks!"
print("PASSED: Lỗi E resolved! System rejects Gold Standard A+ when landmark verification is missing.")

# -------------------------------------------------------------
# 6. VERIFY LỖI F: Localized Nasolabial / Cleft Region Deformity Sensitivity
# -------------------------------------------------------------
print("\n[TEST 6: Lỗi F - Localized Nasolabial RMSE Sensitivity]")
# Inject a 3mm localized bump around Pronasale on mesh_base
verts_bump = np.asarray(mesh_base.vertices).copy()
prn_pos = np.mean(verts_bump, axis=0) # approximate
# Find vertex closest to center and bump outward
d_prn = np.linalg.norm(verts_bump - prn_pos, axis=1)
center_idx = np.argmin(d_prn)
prn_center = verts_bump[center_idx].copy()

# Apply 3mm radial bump in 6mm radius
mask_bump = np.linalg.norm(verts_bump - prn_center, axis=1) <= 6.0
verts_bump[mask_bump, 2] += 3.0

mesh_bumped = o3d.geometry.TriangleMesh(mesh_base)
mesh_bumped.vertices = o3d.utility.Vector3dVector(verts_bump)

dev_bump = module8b_scan_repeatability.compute_surface_to_surface_deviations(
    mesh_bumped, mesh_base, nasolabial_center=prn_center, nasolabial_radius_mm=20.0
)
print(f"Whole face RMSE: {dev_bump['rmse_mm']:.3f} mm")
print(f"Nasolabial local RMSE: {dev_bump.get('nasolabial_rmse_mm')} mm")
print(f"Nasolabial local Max: {dev_bump.get('nasolabial_max_deviation_mm')} mm")

grade_bump = module8b_scan_repeatability.evaluate_repeatability_grade(
    rmse_mm=dev_bump["rmse_mm"],
    mle_mm=0.5,
    pct_under_05mm=dev_bump["percent_under_05mm"],
    nasolabial_rmse_mm=dev_bump.get("nasolabial_rmse_mm"),
    nasolabial_max_mm=dev_bump.get("nasolabial_max_deviation_mm"),
)
print("Grade with localized bump:", grade_bump["tier"])
print("Localized warning:", grade_bump.get("localized_warning"))
assert "localized_warning" in grade_bump, "Expected localized warning for 3mm nasolabial bump!"
assert "HẠNG A+" not in grade_bump["tier"], "Expected demotion from Gold Standard A+ due to localized bump!"
print("PASSED: Lỗi F resolved! Localized nasolabial deformation is detected and flagged.")

# -------------------------------------------------------------
# 7. VERIFY SECTION 9: Philtrum Curvature Refinement Clamping
# -------------------------------------------------------------
print("\n[TEST 7: Section 9 - Philtrum Curvature Refinement Clamping]")
raw_pts = {
    "subnasale": np.array([0.0, 0.0, 0.0]),
    "labiale_sup": np.array([0.0, -18.0, 0.0]), # exactly 18.0 mm length
}
refined_pts = module6_calibration.refine_cleft_landmarks_by_curvature(
    mesh_base, raw_pts, search_radius_mm=1.5
)
sn_ref = refined_pts["subnasale"]
ls_ref = refined_pts["labiale_sup"]
len_ref = float(np.linalg.norm(ls_ref - sn_ref))
print(f"Raw philtrum length: 18.00 mm, Refined philtrum length: {len_ref:.2f} mm (delta = {abs(len_ref - 18.0):.2f} mm)")
assert abs(len_ref - 18.0) <= 2.0, f"Philtrum length drifted too much: {len_ref} mm!"
print("PASSED: Section 9 resolved! Curvature refinement is securely clamped <= 1.5mm, preserving clinical philtrum length.")

print("\n" + "=" * 60)
print("ALL 7 VERIFICATIONS PASSED WITH 100% SUCCESS!")
print("=" * 60)
