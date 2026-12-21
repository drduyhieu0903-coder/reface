# ArUco 3D V3 — Detailed Refactor & Upgrade Guide

## 0. Mục tiêu của tài liệu

Tài liệu này là kế hoạch nâng cấp trực tiếp từ archive `aruco_face_3d_en.zip` sang một kiến trúc V3 định hướng **metric 3D craniofacial reconstruction** có thể kiểm định, tái lập và dùng làm nền cho nghiên cứu RHM/craniofacial.

Mục tiêu không phải viết lại toàn bộ chương trình. Mục tiêu là giữ lại các phần đang hoạt động tốt của V2, nhưng thay các heuristic có thể làm sai lệch phép đo bằng các thành phần có:

- hệ tọa độ metric rõ ràng;
- camera calibration thật;
- rigid ArUco rig có hình học đã biết;
- multiview triangulation robust;
- uncertainty / confidence cho từng landmark;
- separation giữa **measurement geometry** và **display geometry**;
- provenance đầy đủ cho mọi số đo;
- test synthetic + phantom + repeatability + clinical validation;
- failure states rõ ràng thay vì fallback im lặng.

---

# 1. Snapshot của V2 hiện tại

## 1.1. Những gì đã có

Archive hiện có khoảng 22.000+ dòng Python, trong đó:

```text
app.py                          ~5,500 lines
app_3d.py                       ~4,800 lines
pipeline/module3_aruco.py         953 lines
pipeline/module3b_camera...       960 lines
pipeline/module4_sfm.py         1,926 lines
pipeline/module6_calibration.py   892 lines
pipeline/module8_validation.py    707 lines
pipeline/module8b_repeatability   794 lines
```

Pipeline V2 đã có các lớp sau:

```text
Video
  ↓
Frame extraction
  ↓
Blur / expression filtering
  ↓
Face segmentation
  ↓
ArUco detection
  ↓
PnP / metric pose
  ↓
MediaPipe 478 landmarks
  ↓
Multiview triangulation
  ↓
PyCOLMAP sparse SfM
  ↓
Optional dense reconstruction
  ↓
Fusion / ICP
  ↓
Mesh
  ↓
Cephalometry / asymmetry / cleft metrics
  ↓
Validation / repeatability
  ↓
3D export / AI report
```

Đây là nền tảng tốt. Không cần phá bỏ.

---

# 2. Kết quả kiểm tra archive

## 2.1. Compile test

Đã chạy:

```bash
python -m compileall -q .
```

Kết quả:

```text
PASS
```

Có một `SyntaxWarning` tại `app.py` liên quan chuỗi có `\s`; nên sửa thành raw string hoặc escape đúng nếu chuỗi đó thực sự được dùng như regex.

## 2.2. Pytest

Đã chạy:

```bash
pytest -q tests --disable-warnings --maxfail=1
```

Quá trình collection dừng tại:

```text
ModuleNotFoundError: No module named 'open3d'
```

Nguyên nhân kiến trúc: `pipeline/__init__.py` import `module4_sfm` ngay khi package được import, dù test đang có thể chỉ cần module ArUco/2D. Vì vậy test không thể isolate module nhẹ.

### V2 nên sửa

`pipeline/__init__.py` không nên eagerly import toàn bộ pipeline nặng.

Thay vì:

```python
from .module4_sfm import run_anatomical_face_reconstruction
```

nên:

```python
# pipeline/__init__.py
# Chỉ export lightweight symbols.
# Heavy 3D imports được thực hiện ở module sử dụng chúng.
```

hoặc dùng lazy import nếu cần giữ API cũ.

---

# 3. Lỗi / điểm yếu cần sửa ngay

## P0-01 — GPU Dense MVS gọi module không tồn tại

Trong:

```text
pipeline/module4_sfm.py
```

có:

```python
from .module4b_dense_gpu import run_colmap_dense_mvs_cuda
```

nhưng archive không có:

```text
pipeline/module4b_dense_gpu.py
```

Trong archive hiện có:

```text
module4b_dense.py
GPU accelerator.py
```

### Hậu quả

Do code có:

```python
try:
    ...
except Exception as dense_err:
    print(...)
```

nên lỗi import có thể bị nuốt và pipeline tiếp tục. UI có thể tạo cảm giác rằng CUDA MVS đã chạy dù thực tế không chạy.

### Cách sửa

Tạo module rõ ràng:

```text
pipeline/
├── module4b_dense.py           # CPU
├── module4b_dense_gpu.py       # CUDA
└── dense_backend.py            # backend selector
```

Backend selector trả về trạng thái có cấu trúc:

```python
{
    "requested": True,
    "available": False,
    "executed": False,
    "backend": "cuda",
    "reason": "module4b_dense_gpu unavailable",
}
```

Không được dùng `except Exception` để biến một failure thành success.

---

## P0-02 — `measurement_valid` không nên đồng nghĩa `triangulation_success`

Trong `module4_sfm.py`, hiện có nhánh có thể đặt:

```python
measurement_valid = True
```

trong khi `plausibility_gate_passed` không nhất thiết là một independent validation layer.

### Cần tách thành 4 state

```text
geometry_valid
        ↓
metric_scale_valid
        ↓
surface_accuracy_validated
        ↓
clinical_measurement_ready
```

Ví dụ output:

```json
{
  "geometry_valid": true,
  "metric_scale_valid": true,
  "surface_accuracy_validated": false,
  "clinical_measurement_ready": false
}
```

### Quy tắc

- `geometry_valid`: rays + camera pose + triangulation đạt điều kiện hình học.
- `metric_scale_valid`: scale được neo bởi marker có kích thước vật lý đã biết.
- `surface_accuracy_validated`: có validation với reference 3D scanner / ground truth.
- `clinical_measurement_ready`: chỉ true khi protocol validation đã đạt tiêu chí đã định trước.

`clinical_measurement_ready` không được suy ra chỉ từ reprojection error.

---

## P0-03 — Camera calibration mặc định vẫn dựa trên FOV giả định

Hiện tại:

```python
fov_deg = 65.0
```

và:

```python
D = np.zeros((5, 1))
```

Đây chỉ nên là bootstrap/fallback, không phải metric source chính.

### Mục tiêu V3

Bắt buộc camera profile cho clinical/measurement mode:

```json
{
  "camera_id": "iPhone_main_1x",
  "resolution": [1920, 1080],
  "fx": 1584.23,
  "fy": 1586.11,
  "cx": 960.02,
  "cy": 540.18,
  "dist_coeffs": [-0.31, 0.12, 0.0004, -0.0002, -0.03],
  "model": "opencv_rational",
  "rms_px": 0.38,
  "calibration_date": "...",
  "calibration_target": "charuco"
}
```

Các con số trên chỉ là schema minh họa; không được dùng nguyên giá trị này.

---

## P0-04 — Không nên suy đoán 15 mm / 30 mm bằng kích thước pixel hoặc vị trí Y

Trong `module3_aruco.py`, marker có thể được phân loại bằng:

```python
max(raw_sides) / min(raw_sides)
```

và vị trí Y để suy đoán:

```text
30mm_headband
15mm_cheek
15mm_chin
```

### Vấn đề

Marker 15 mm ở gần camera có thể lớn hơn marker 30 mm ở xa camera.

### V3

Physical size phải là thuộc tính của marker key:

```text
(dictionary, id)
```

Ví dụ:

```json
{
  "DICT_6X6_250:0": 30.0,
  "DICT_6X6_250:1": 30.0,
  "DICT_6X6_250:2": 15.0,
  "DICT_6X6_250:3": 15.0
}
```

Không dùng vị trí Y để xác định kích thước.

---

## P0-05 — Dictionary + ID phải là một khóa duy nhất

Hiện `module3_aruco.py` lưu:

```python
all_ids = []
```

Nếu nhiều dictionary được scan, ID số có thể collision.

Ví dụ:

```text
DICT_6X6_250 : ID 1
DICT_4X4_100 : ID 1
```

đang dễ bị coi là cùng marker.

### V3

Dùng:

```python
MarkerKey = tuple[str, int]
```

ví dụ:

```python
("DICT_6X6_250", 1)
```

### Clinical mode

Tốt nhất chỉ cho phép **một dictionary đã định nghĩa trong protocol**.

Multi-dictionary chỉ để diagnostic / research testing.

---

# 4. Kiến trúc V3 đề xuất

```text
                         VIDEO
                           │
                           ▼
                  Acquisition QA
             blur / exposure / motion
                           │
                           ▼
                 Face / Expression Gate
                           │
                           ▼
                 Camera Intrinsic Profile
                           │
                     ChArUco
                           │
                           ▼
                 Metric Camera Model
                           │
                           ▼
                 Patient ArUco Rigid Rig
                           │
                           ▼
                 Per-frame Camera Pose
                           │
                           ▼
                MediaPipe VIDEO Mode
                           │
                           ▼
               Landmark Tracking + QA
                           │
                           ▼
                Robust Multiview 3D
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
          sparse landmarks       COLMAP / MVS
                 │                   │
                 ▼                   ▼
        uncertainty estimates    dense points
                 │                   │
                 └─────────┬─────────┘
                           ▼
                     Metric fusion
                           │
               ┌───────────┴───────────┐
               ▼                       ▼
       MEASUREMENT GEOMETRY      DISPLAY GEOMETRY
        raw / no sculpting       smoothing / filling
               │
               ▼
      Anthropometry / Cleft / Asymmetry
               │
               ▼
              QA ENGINE
               │
       ┌───────┼────────┐
       ▼       ▼        ▼
     scale  geometry  repeatability
       │
       ▼
  Clinical measurement readiness
       │
       ▼
  Report / export / AI explanation
```

---

# 5. Refactor folder structure

Nên tiến dần tới:

```text
aruco_face_3d_en/
│
├── app.py
├── app_3d.py
├── pyproject.toml
├── requirements/
│   ├── base.txt
│   ├── vision.txt
│   ├── geometry.txt
│   ├── ai.txt
│   └── dev.txt
│
├── config/
│   ├── clinical_thresholds.yaml
│   ├── marker_rig.yaml
│   └── camera_profiles/
│       ├── iphone_main_1x_1920x1080.json
│       └── ...
│
├── pipeline/
│   ├── acquisition/
│   ├── calibration/
│   ├── markers/
│   ├── landmarks/
│   ├── reconstruction/
│   ├── dense/
│   ├── mesh/
│   ├── validation/
│   └── reporting/
│
├── domain/
│   ├── models.py
│   ├── enums.py
│   └── schemas.py
│
├── tests/
│   ├── unit/
│   ├── synthetic/
│   ├── phantom/
│   ├── repeatability/
│   └── integration/
│
└── docs/
    └── V3_METRIC_PROTOCOL.md
```

Không cần refactor một lần. Có thể giữ file cũ, sau đó từng bước di chuyển function.

---

# 6. Bước 1 — Domain model: tạo schema trung tâm

Tạo:

```text
pipeline/domain/models.py
```

Khuyến nghị dùng `dataclasses` trước; chưa cần Pydantic nếu muốn giảm dependency.

## 6.1. Marker observation

```python
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class MarkerObservation:
    dictionary: str
    marker_id: int
    corners_px: np.ndarray       # (4, 2)
    center_px: np.ndarray        # (2,)
    side_length_px: float
    nominal_size_mm: float
    reprojection_error_px: Optional[float] = None
    rvec: Optional[np.ndarray] = None
    tvec_mm: Optional[np.ndarray] = None
    tilt_deg: Optional[float] = None
    accepted: bool = True
```

## 6.2. Camera pose

```python
@dataclass
class CameraPoseMetric:
    frame_id: int
    R: np.ndarray
    t_mm: np.ndarray
    camera_center_mm: np.ndarray
    reprojection_error_px: float
    visible_marker_keys: tuple
    baseline_to_previous_mm: Optional[float] = None
    rotation_deg_to_previous: Optional[float] = None
    quality_score: float = 0.0
```

## 6.3. Landmark result

```python
@dataclass
class Landmark3DResult:
    landmark_id: int
    xyz_mm: np.ndarray
    measured: bool
    n_views: int
    reprojection_rmse_px: float
    triangulation_angle_deg: float
    sigma_xyz_mm: np.ndarray
    ci95_mm: float
    source: str
```

`source` nên dùng enum-like values:

```text
optical_triangulation
bundle_adjustment
template_inference
missing
```

---

# 7. Bước 2 — Marker registry

Tạo:

```text
config/marker_rig.yaml
```

Ví dụ:

```yaml
protocol: ARUCO_FACE_V3_01

primary_dictionary: DICT_6X6_250

markers:
  - key: DICT_6X6_250:0
    role: forehead_left
    size_mm: 30.0
  - key: DICT_6X6_250:1
    role: forehead_right
    size_mm: 30.0
  - key: DICT_6X6_250:2
    role: cheek_left
    size_mm: 15.0
  - key: DICT_6X6_250:3
    role: cheek_right
    size_mm: 15.0
  - key: DICT_6X6_250:4
    role: chin
    size_mm: 15.0
```

Không dùng:

```text
if y > 70% image → chin
```

để quyết định physical scale.

---

# 8. Bước 3 — Rig geometry phải được định nghĩa bằng vật lý, không phải anthropometric guess

## 8.1. Vấn đề hiện tại

`MultiMarkerHeadRig._init_nominal_rig()` đang khởi tạo geometry danh định của marker theo các tọa độ kiểu anthropometric.

Điều đó chỉ phù hợp khi rigid fixture thật sự được sản xuất đúng geometry đó.

## 8.2. Cách V3 nên làm

Có 2 chế độ:

### Mode A — Manufactured rig

Tọa độ marker center được đo chính xác trên fixture bằng CAD / caliper / CMM / scan.

```yaml
rig:
  origin: forehead_center
  units: mm
  markers:
    DICT_6X6_250:0:
      center: [0.0, 0.0, 0.0]
      rotation_deg: [0, 0, 0]
    DICT_6X6_250:1:
      center: [72.5, 0.0, 1.2]
      rotation_deg: [0, 0, 0]
```

### Mode B — Calibration by reference scan

Tạo `rig_calibration.json` từ một reference capture.

Không để hệ thống suy đoán marker center bằng khoảng cách anthropometric giả định.

---

# 9. Bước 4 — ChArUco chỉ dùng cho camera calibration

Không cần bỏ ArUco trên bệnh nhân.

Tách rõ:

```text
ChArUco board
    ↓
Camera intrinsics + distortion
```

và:

```text
Patient ArUco rigid rig
    ↓
Extrinsic / metric head coordinate system
```

## 9.1. API mới

Tạo:

```text
pipeline/calibration/charuco.py
```

Các hàm:

```python
def collect_charuco_observations(frames, board_spec): ...

def calibrate_charuco(observations, image_size): ...

def validate_intrinsics(profile, validation_frames): ...

def save_camera_profile(profile, path): ...
```

## 9.2. Output profile

```json
{
  "schema_version": 1,
  "camera_id": "...",
  "lens_id": "...",
  "resolution": [1920, 1080],
  "camera_matrix": [[...], [...], [...]],
  "dist_coeffs": [...],
  "reprojection_rms_px": 0.42,
  "calibration_target": "charuco",
  "n_frames": 24,
  "coverage": {
    "yaw_deg": [-32, 31],
    "pitch_deg": [-24, 25]
  }
}
```

---

# 10. Bước 5 — Không dùng `build_default_camera_matrix()` trong clinical mode

Giữ hàm này cho:

```text
preview
sandbox
synthetic testing
```

nhưng clinical mode phải làm:

```python
profile = load_camera_profile(...)

if profile is None:
    raise ClinicalModeBlocked(
        "Camera calibration profile is required for metric mode."
    )
```

UI nên hiển thị:

```text
METRIC MODE: BLOCKED
Reason: calibrated camera profile not found
```

Thay vì silently fallback sang 65° FOV.

---

# 11. Bước 6 — Sửa `scale_camera_matrix_to_resolution()`

Hàm hiện tại scale fx/fy/cx/cy tuyến tính. Điều này chỉ an toàn khi resize không crop và principal point được transform tương ứng.

V3 cần thêm metadata:

```text
source_resolution
source_aspect_ratio
crop_rect
resize_mode
```

## Khi aspect ratio thay đổi

Không tự động chấp nhận:

```python
sx = target_w / orig_w
sy = target_h / orig_h
```

Nếu có crop:

```text
K_source
   ↓
crop transform
   ↓
K_crop
   ↓
resize transform
   ↓
K_target
```

Tạo:

```python
def transform_intrinsics_for_resize_and_crop(
    K,
    source_size,
    crop_rect=None,
    target_size=None,
): ...
```

---

# 12. Bước 7 — ArUco detection pipeline

## 12.1. Clinical mode chỉ scan dictionary đã cấu hình

```python
dictionary_name = protocol.primary_dictionary
```

Không scan 4 dictionary mặc định trong cùng một pass.

## 12.2. Diagnostic mode có thể scan nhiều dictionary

Nhưng key phải là:

```python
marker_key = (dictionary_name, marker_id)
```

## 12.3. Detector parameters cần đưa vào profile

Ví dụ:

```yaml
detector:
  corner_refinement: SUBPIX
  adaptive_window_min: 3
  adaptive_window_max: 45
  adaptive_window_step: 4
  min_marker_perimeter_rate: 0.018
  max_marker_perimeter_rate: 4.0
  polygonal_approx_accuracy: 0.05
```

Không hard-code trực tiếp khắp module.

---

# 13. Bước 8 — Benchmark corner refinement

Không nên giả định `CORNER_REFINE_SUBPIX` luôn tốt nhất.

Tạo test matrix:

```text
SUBPIX
CONTOUR
APRILTAG
```

trên:

```text
fronto-parallel
15° tilt
30° tilt
45° tilt
blur
low light
glare
small marker
```

Metric đánh giá:

```text
corner repeatability (px)
PnP reprojection RMS (px)
marker-side measurement error (%)
pose jitter (mm / deg)
```

Chọn phương pháp có bằng chứng tốt nhất trên protocol của bạn.

---

# 14. Bước 9 — ArUco marker physical size: ID → size mapping

Sửa `compute_marker_metrics()`.

## Không làm

```python
if mean_side_px > median_side:
    current_nominal_mm = 30
else:
    current_nominal_mm = 15
```

## Làm

```python
key = (dictionary_name, int(marker_id))
nominal_size_mm = registry[key].size_mm
```

Nếu key không có:

```text
measurement invalid
reason = UNKNOWN_MARKER_SIZE
```

Không tự động đoán.

---

# 15. Bước 10 — Không dùng `mm/px = nominal_size / side_px` làm scale 3D chính

`mm/px` vẫn hữu ích như QA display metric, nhưng không phải metric depth source chính khi camera có perspective.

Metric 3D phải dựa trên:

```text
camera intrinsics
+
marker pose
+
known 3D rig geometry
+
multi-view geometry
```

Không dùng average `mm_per_px` để “scale” toàn bộ face nếu đã có camera pose metric.

---

# 16. Bước 11 — Pose estimation: dùng toàn rig, không chỉ một marker

V3 nên dùng:

```text
all visible rig markers
        ↓
collect all 3D marker corners
        ↓
all corresponding 2D corners
        ↓
robust solvePnP / solvePnPRansac
        ↓
LM refinement
```

## Pseudocode

```python
object_points = []
image_points = []

for observation in observations:
    key = observation.marker_key
    rig_corners = rig.get_marker_world_corners(key)
    object_points.append(rig_corners)
    image_points.append(observation.corners_px)

object_points = np.concatenate(object_points)
image_points = np.concatenate(image_points)

ok, rvec, tvec, inliers = cv2.solvePnPRansac(
    object_points,
    image_points,
    K,
    D,
    flags=cv2.SOLVEPNP_ITERATIVE,
)
```

Sau đó refine bằng `solvePnPRefineLM` nếu số điểm đủ.

## Output

```json
{
  "success": true,
  "n_marker_corners": 16,
  "n_inliers": 15,
  "rms_px": 0.47,
  "pose_condition": "good"
}
```

---

# 17. Bước 12 — Camera trajectory cần kiểm soát chất lượng

Mỗi frame pose phải chứa:

```text
frame_id
camera_center_mm
view_direction
rotation
translation
visible_markers
reprojection_rms
translation_jump
rotation_jump
quality_score
```

## Reject frame khi

- marker count dưới protocol minimum;
- reprojection quá lớn;
- pose jump bất thường;
- quá gần previous pose;
- motion blur cao;
- expression / mouth motion vượt threshold;
- view direction không đủ khác nhau.

---

# 18. Bước 13 — MediaPipe chuyển sang VIDEO mode

Trong `module1b_expression_filter.py` và pipeline landmarking, với video sequence không nên coi từng frame hoàn toàn độc lập.

V3 nên dùng tracking-aware video mode.

Schema logic:

```text
frame 001
   ↓
initialize detector
   ↓
frame 002 timestamp
   ↓
tracking
   ↓
frame 003 timestamp
   ↓
tracking
```

Lưu:

```text
frame_timestamp_ms
face_presence
tracking_confidence
landmark_visibility
```

---

# 19. Bước 14 — Sửa bug logic của expression gate

Hiện tại có logic tương đương:

```python
if not expr["face_detected"]:
    passed = True
```

Điều này không phù hợp với measurement acquisition.

V3:

```python
if not expr["face_detected"]:
    return FrameDecision(
        accepted=False,
        reason="FACE_NOT_DETECTED"
    )
```

Các state nên là:

```text
ACCEPT
REJECT_FACE_NOT_DETECTED
REJECT_MOTION
REJECT_EXPRESSION
REJECT_BLUR
REJECT_MARKER_QA
REJECT_POSE_QA
```

---

# 20. Bước 15 — Multiview triangulation: bỏ pairwise-only logic làm nguồn cuối cùng

Trong `module4_sfm.py`, `triangulate_facial_landmarks_multiview()` hiện:

1. tìm pair;
2. kiểm tra baseline;
3. `cv2.triangulatePoints()`;
4. reprojection filtering;
5. aggregate nghiệm.

Đây là initial solution tốt nhưng chưa đủ mạnh cho metric endpoint cuối.

## Kiến trúc V3

```text
all observations of landmark k
           ↓
initial pairwise triangulation
           ↓
choose best initial XYZ
           ↓
robust multi-view refinement
           ↓
Huber loss / robust loss
           ↓
reprojection minimization
           ↓
final XYZ + covariance
```

---

# 21. Bước 16 — Multi-view refinement

Tạo:

```text
pipeline/reconstruction/landmark_bundle.py
```

Hàm:

```python
def refine_landmark_multiview(
    observations_2d,
    camera_poses,
    K,
    dist_coeffs,
    xyz0,
    robust_loss="huber",
):
    ...
```

Mục tiêu:

```math
min_X Σ_i ρ(||u_i - project(K,D,R_i,t_i,X)||²)
```

Trong đó `ρ` là robust loss.

Có thể triển khai bằng `scipy.optimize.least_squares` ở phiên bản đầu.

---

# 22. Bước 17 — Baseline phải đánh giá theo từng landmark

Không chỉ kiểm:

```text
mean baseline > threshold
```

Mà với từng landmark:

```text
visible observations
        ↓
all pair angles
        ↓
best triangulation angle
        ↓
median triangulation angle
        ↓
accepted / rejected
```

Output:

```json
{
  "landmark_id": 1,
  "n_views": 14,
  "best_angle_deg": 13.8,
  "median_angle_deg": 7.1,
  "accepted": true
}
```

Threshold không nên hard-code 2° rồi xem đó là “clinical”. Nó phải là protocol parameter được validate.

---

# 23. Bước 18 — Landmark không triangulate được: KHÔNG điền giả trong measurement data

Hiện có logic affine/local offset để thay giá trị cho landmark chưa reconstruct.

Đó là vấn đề lớn nếu cùng một array vừa làm measurement vừa làm display.

## V3 phải tách 2 array

### Measurement

```python
measurement_landmarks = np.full((478, 3), np.nan)
```

Chỉ landmark được đo thật mới được ghi.

### Display

```python
display_landmarks = measurement_landmarks.copy()
```

có thể dùng:

```text
interpolation
template completion
surface prior
```

nhưng tuyệt đối không đánh dấu là measured.

## Báo cáo

```text
478 detected by 2D detector
421 measured in 3D
37 inferred for display
20 missing
```

---

# 24. Bước 19 — Uncertainty cho từng landmark

Đây là một trong những nâng cấp có giá trị nhất.

Mỗi landmark nên có:

```text
XYZ
n_views
reprojection RMSE
triangulation angle
condition metric
sigma_x
sigma_y
sigma_z
CI95
```

## Sigma có thể lấy bằng

- Jacobian của reprojection function;
- numerical covariance từ least-squares Jacobian;
- bootstrap over frame subsets ở validation stage.

Phiên bản đầu có thể dùng bootstrap:

```text
N accepted observations
→ sample subsets
→ reconstruct 100–500 times
→ distribution of XYZ
→ mean + covariance
```

Đặc biệt hữu ích cho paper.

---

# 25. Bước 20 — Tách measurement mesh và display mesh

Đây là bắt buộc.

## Measurement mesh

```text
RAW_MEASUREMENT_MESH
```

Không:

```text
sculpt
hole fill
forehead extension
synthetic eye depth
Taubin smoothing trên measurement vertices
```

## Display mesh

```text
DISPLAY_MESH
```

Có thể:

```text
Taubin
subdivision
hole filling
texture smoothing
anatomical completion
```

## Quy tắc tuyệt đối

Anthropometry, cleft measurement, asymmetry quantitative endpoint phải chạy trên:

```text
measurement geometry
```

không chạy trên display geometry.

---

# 26. Bước 21 — Eye / mouth closure phải nằm ngoài measurement geometry

Trong V2 có:

```text
corneal seal
lip seal
forehead extension
```

Trong measurement mode, các điểm này không được sửa nếu chúng là input của phép đo.

Nếu cần watertight mesh:

```text
raw measured mesh
     ↓
copy
     ↓
display/watertight mesh
```

Do đó output nên chứa:

```json
{
  "mesh": {
    "measurement": "measurement_raw.obj",
    "display": "display_watertight.obj"
  }
}
```

---

# 27. Bước 22 — COLMAP fusion: bỏ deformation heuristic khỏi clinical measurement

Trong V2 có scale matching:

```python
scale = np.std(fused_mp_pts) / np.std(c_centered)
```

và deformation kiểu:

```python
deformed_mp_pts[i] = v + 0.18 * (target - v)
```

Đây là pragmatic visualization fusion, không nên là clinical metric source.

## V3

COLMAP nên được dùng để:

```text
camera pose / sparse geometry / dense texture
```

sau đó align với metric coordinate system bằng rigid/Sim(3) registration có constraint marker.

Không được phép biến dạng những landmark đã đo để phù hợp với COLMAP.

---

# 28. Bước 23 — Sim(3) registration thay cho std-based scale

Cấu trúc:

```text
metric landmarks / rig points
             ↕
COLMAP reconstruction points
```

Dùng Umeyama / similarity transform:

```text
R
s
t
```

sao cho:

```math
Y ≈ s R X + t
```

Nhưng scale `s` chỉ được chấp nhận nếu residual sau transform đạt QA.

Lưu:

```text
similarity_scale
rotation_residual
translation_residual
marker_alignment_RMSE
```

---

# 29. Bước 24 — ICP chỉ là refinement, không phải metric anchor

ICP không nên quyết định scale của measurement core.

Đúng:

```text
ArUco / calibrated camera
       ↓
metric coordinate system
       ↓
COLMAP / dense points
       ↓
ICP refinement
```

Sai:

```text
COLMAP
 ↓
ICP
 ↓
scale face
```

---

# 30. Bước 25 — Open3D tensor pipeline

Legacy:

```python
o3d.pipelines.registration.registration_icp
```

nên được benchmark với tensor API ở V3.

Không cần chuyển toàn bộ Open3D một lần.

Làm:

```text
Legacy ICP
    ↓
Tensor ICP adapter
    ↓
benchmark
    ↓
switch default if reproducibility confirmed
```

Test:

```text
point-to-point
point-to-plane
multi-scale
robust kernel
```

---

# 31. Bước 26 — Semantic face segmentation

`module2_segmentation.py` hiện thiên về face ROI + dilation.

V3 nên tách:

```text
face detection
        ↓
semantic face mask
        ├── skin
        ├── hair
        ├── eye
        ├── oral
        ├── background
        └── marker
```

Dense MVS chỉ nên dùng các pixel có mask hợp lệ.

Đối với cleft-lip use case, sau này thêm vùng:

```text
nose
alar
philtrum
cleft / perioral
```

để tăng độ tin cậy local reconstruction.

---

# 32. Bước 27 — Cleft-specific reconstruction

Không dùng một quality model cho toàn mặt.

V3 nên có 2 lớp QA:

```text
GLOBAL FACE QA
```

và:

```text
LOCAL CLEFT QA
```

Ví dụ global pass nhưng cleft region có:

```text
motion artifact
occlusion
marker contamination
landmark uncertainty cao
```

thì clinical cleft metric phải bị block hoặc gắn cờ.

---

# 33. Bước 28 — Clinical threshold configuration

Tạo:

```text
config/clinical_thresholds.yaml
```

Không rải số trong code.

Ví dụ:

```yaml
version: 1
status: research_only

frame_quality:
  max_reprojection_px: 1.0
  max_motion_score: ...

triangulation:
  min_views: 3
  min_best_angle_deg: ...
  max_reprojection_px: ...

landmark:
  max_sigma_mm: ...

repeatability:
  max_surface_rmse_mm: ...
```

Các giá trị `...` phải được xác định từ validation dataset; không lấy cảm tính.

---

# 34. Bước 29 — Không dùng nhãn “Gold Standard” khi chưa có reference validation

Trong `module3b_camera_calibration.py` hiện có text kiểu:

```text
Gold Standard

Dung sai đo đạc dưới 0.3 mm

Tỷ lệ 1:1 đạt 99.5%
```

Các claim như vậy không nên hard-code nếu chưa được kiểm chứng bằng ground truth.

Thay bằng:

```text
OPTIMAL ACQUISITION POSE
```

hoặc:

```text
RESEARCH TARGET
```

cho đến khi có validation.

---

# 35. Bước 30 — Quality score phải là QA score, không phải accuracy claim

Thay:

```text
98 = 99.5% accurate
```

bằng:

```json
{
  "acquisition_quality_score": 98,
  "quality_components": {
    "marker_visibility": 1.0,
    "reprojection": 0.95,
    "baseline": 0.92,
    "motion": 0.96
  }
}
```

Quality score chỉ nói về **quality of acquisition / reconstruction**, không tự nói accuracy so với scanner.

---

# 36. Bước 31 — AI assistant không được certify measurement

`module7_ai_assistant.py` cần thay đổi semantic.

Nếu hiện có output kiểu:

```python
{"status": "certified"}
```

thì bỏ ý nghĩa certification.

### Kiến trúc đúng

```text
Deterministic QA engine
         ↓
clinical readiness state
         ↓
Gemini
         ↓
explanation / report / interpretation
```

Gemini có thể:

- giải thích QA result;
- tạo report draft;
- gợi ý annotation;
- tóm tắt vùng bất thường;
- viết mô tả cho surgeon.

Gemini không được quyết định:

```text
measurement_valid
clinical_ready
accuracy grade
```

---

# 37. Bước 32 — Gemini SDK migration

Nếu tiếp tục dùng Gemini API, tách adapter:

```text
pipeline/ai/gemini_provider.py
```

Ứng dụng chỉ gọi:

```python
ai_provider.generate_explanation(...)
```

không import Google SDK trực tiếp trong clinical pipeline.

Mục tiêu:

```text
Google Gemini
OpenAI
Local model
Offline mode
```

đều có thể cắm qua interface.

---

# 38. Bước 33 — Dependency locking

`requirements.txt` hiện dùng nhiều range:

```text
opencv-python-headless>=...
pycolmap>=...
open3d>=...
streamlit>=...
mediapipe>=...
google-generativeai>=...
```

Đối với scientific pipeline nên tránh “silent upgrade”.

## Đề xuất

```text
pyproject.toml
requirements/
  base.in
  vision.in
  geometry.in
  ai.in
  dev.in

constraints-win.txt
```

Build release phải có lock/constraints cụ thể.

Không tự động nâng OpenCV/PyCOLMAP/Open3D chỉ vì có version mới; phải chạy regression suite sau mỗi upgrade.

---

# 39. Bước 34 — Unit test isolation

Không import toàn bộ pipeline từ `pipeline/__init__.py` trong unit tests.

Test trực tiếp:

```python
from pipeline.module3_aruco import ...
```

và module này phải không kéo theo Open3D.

### Quy tắc dependency

```text
module3_aruco
   → cv2 + numpy

module3b_calibration
   → cv2 + numpy

module4_sfm
   → open3d + pycolmap + scipy
```

Dependency direction phải đi từ nhẹ → nặng, không ngược lại.

---

# 40. Bước 35 — Test synthetic camera là bắt buộc

Tạo:

```text
tests/synthetic/test_metric_geometry.py
```

Pipeline:

```text
known 3D face points
        ↓
known K,D
        ↓
known camera poses
        ↓
project to 2D
        ↓
add controlled noise
        ↓
reconstruct
        ↓
compare with ground truth
```

Test các mức pixel noise:

```text
0.0 px
0.1 px
0.25 px
0.5 px
1.0 px
2.0 px
```

Output:

```text
3D RMSE
max landmark error
median landmark error
95th percentile
```

---

# 41. Bước 36 — Test synthetic phải có distortion

Không chỉ test:

```text
D = 0
```

Phải test:

```text
k1
k2
p1
p2
```

và kiểm tra:

```text
calibration correct → reconstruction stable
wrong calibration → error increases
```

Đây là một test quan trọng để chứng minh camera calibration thực sự có ý nghĩa.

---

# 42. Bước 37 — Phantom metric validation

Tạo phantom hoặc fixture với khoảng cách vật lý đã đo:

```text
15 mm
30 mm
50 mm
75 mm
100 mm
150 mm
```

Capture:

```text
front
15°
30°
45°
left-right
up-down
```

Tính:

```text
bias
MAE
RMSE
SD
95% LoA
CV
```

Nếu có nhiều lần scan, dùng mixed-effects hoặc repeated-measures analysis trong nghiên cứu nếu phù hợp.

---

# 43. Bước 38 — Human repeatability study

Ví dụ protocol:

```text
Subject A
  scan 1
  scan 2
  scan 3

Subject B
  scan 1
  scan 2
  scan 3
```

Endpoint:

```text
landmark repeatability
anthropometric repeatability
surface-to-surface RMSE
Hausdorff / 95th percentile
```

Tách:

```text
within-session repeatability
between-session reproducibility
```

---

# 44. Bước 39 — Reference scanner validation

Nếu có 3dMD / structured-light scanner / một reference system khác, đây là endpoint quan trọng nhất để chứng minh V3.

Không chỉ so sánh một vài khoảng cách.

Nên có:

```text
surface registration
landmark error
anthropometric error
local cleft-region error
```

## Phân vùng

```text
whole face
forehead
nose
perioral
cleft region
zygoma
mandible
```

Điều này sẽ cho bạn biết hệ thống có yếu ở vùng nào.

---

# 45. Bước 40 — Bland–Altman cho anthropometry

Với từng measurement:

```text
V3
vs
reference scanner
```

báo cáo:

```text
mean bias
SD of differences
95% limits of agreement
```

Không chỉ báo cáo Pearson r hoặc R².

Correlation cao không chứng minh agreement cao.

---

# 46. Bước 41 — Calibration curve cho confidence

Nếu mỗi landmark có confidence score, cần kiểm tra confidence có phản ánh error thật không.

Ví dụ bin:

```text
0–0.2
0.2–0.4
0.4–0.6
0.6–0.8
0.8–1.0
```

Sau đó so:

```text
predicted uncertainty
vs
observed absolute error
```

Có thể tính calibration error cho uncertainty score.

---

# 47. Bước 42 — Provenance / audit trail

Mỗi reconstruction nên xuất:

```text
case_id
software_version
git_commit
camera_profile_id
marker_protocol_id
model version
frame count
accepted frame count
pose count
landmark count
measured landmark count
inferred count
calibration RMS
triangulation RMS
surface validation state
```

Ví dụ:

```json
{
  "software": {
    "name": "ArUco 3D VSP Studio",
    "version": "3.0.0-dev",
    "git_commit": "abc123"
  },
  "protocol": "ARUCO_FACE_V3_01",
  "camera_profile": "iphone_main_1x_1920x1080",
  "measurement_state": {
    "geometry_valid": true,
    "metric_scale_valid": true,
    "surface_accuracy_validated": false,
    "clinical_measurement_ready": false
  }
}
```

---

# 48. Bước 43 — Export không được chỉ là OBJ

Nên export đồng bộ:

```text
case/
├── measurement_landmarks.csv
├── measurement_landmarks.json
├── display_landmarks.json
├── measurement_mesh.ply
├── display_mesh.ply
├── camera_poses.json
├── marker_observations.json
├── reconstruction_qc.json
├── metric_validation.json
├── metrics.csv
└── provenance.json
```

Điều này rất hữu ích cho manuscript, audit và re-analysis.

---

# 49. Bước 44 — Mesh confidence map

Mỗi vertex / landmark nên có confidence:

```text
high
medium
low
unknown
```

Nhưng confidence phải trace được về:

```text
observation count
reprojection
triangulation angle
surface support
```

Không nên chỉ có một “AI confidence”.

---

# 50. Bước 45 — Adaptive subdivision

Hiện subdivision level cao có runtime tăng rất mạnh.

Thay vì:

```text
subdivision level 3 toàn mặt
```

dùng adaptive density:

```text
nose / cleft / philtrum → high
perioral → high
mid-face → medium
forehead → low
neck / background → low
```

Measurement mesh có thể không cần subdivision.

Display export mới dùng high subdivision.

---

# 51. Bước 46 — Runtime architecture

`app.py` và `app_3d.py` quá lớn. Không cần rewrite ngay.

Tách dần business logic khỏi Streamlit.

## Target

```text
UI
 ↓
Application service
 ↓
Pipeline engine
 ↓
Geometry / vision primitives
```

Không nên:

```text
Streamlit callback
 → cv2
 → Open3D
 → save file
 → Gemini
```

trong cùng function dài hàng trăm dòng.

---

# 52. Bước 47 — Application service

Tạo:

```text
pipeline/services/reconstruction_service.py
```

Ví dụ:

```python
class ReconstructionService:
    def run_metric(self, request):
        self.validate_request(request)
        frames = self.acquire_frames(request)
        calibration = self.load_calibration(request)
        markers = self.detect_markers(frames, request.protocol)
        poses = self.estimate_camera_poses(markers, calibration)
        landmarks = self.reconstruct_landmarks(...)
        qa = self.run_metric_qa(...)
        return ReconstructionResult(...)
```

Streamlit chỉ hiển thị kết quả.

---

# 53. Bước 48 — Explicit failure states

Mỗi stage phải trả:

```text
success
status
reason
metrics
artifacts
```

Ví dụ:

```json
{
  "success": false,
  "status": "BLOCKED",
  "reason": "INSUFFICIENT_MULTIVIEW_BASELINE",
  "metrics": {
    "median_baseline_deg": 2.1
  },
  "artifacts": []
}
```

Không nên có:

```text
print warning
return something vaguely plausible
```

---

# 54. Bước 49 — Clinical gating

Đề xuất state machine:

```text
ACQUISITION
   ↓
FRAME_QA
   ↓
MARKER_QA
   ↓
CAMERA_QA
   ↓
POSE_QA
   ↓
LANDMARK_QA
   ↓
METRIC_QA
   ↓
RECONSTRUCTION_READY
```

Một bước fail phải ghi rõ:

```text
BLOCKED
```

không fallback sang synthetic geometry trong clinical measurement mode.

---

# 55. Bước 50 — Synthetic fallback chỉ dành cho display mode

Fallback hierarchy nên là:

```text
Clinical measurement mode
   ↓
NO VALID GEOMETRY
   ↓
BLOCK
```

Display mode:

```text
No optical triangulation
   ↓
template / display fallback
   ↓
show warning
```

Tuyệt đối không biến display fallback thành clinical measurement data.

---

# 56. API contract cho `run_anatomical_face_reconstruction()` V3

Thay vì một dictionary rất lớn với các field lẫn lộn, dùng output có cấu trúc:

```python
result = {
    "status": "READY" | "BLOCKED" | "DEGRADED",

    "geometry": {
        "camera_poses": ...,
        "landmarks": ...,
        "measurement_mesh": ...,
        "display_mesh": ...,
    },

    "qa": {
        "geometry_valid": True,
        "metric_scale_valid": True,
        "surface_accuracy_validated": False,
        "clinical_measurement_ready": False,
        "reasons": [],
    },

    "uncertainty": {...},

    "metrics": {...},

    "provenance": {...},
}
```

---

# 57. Bước 51 — Clinical metric calculation chỉ nhận `MeasurementLandmarks`

Ví dụ:

```python
def measure_craniofacial_anthropometrics(
    landmarks: MeasurementLandmarks,
    qa: MetricQA,
):
    if not qa.clinical_measurement_ready:
        raise MeasurementBlocked(...)
```

Nếu thiếu landmark:

```text
return NaN + explicit reason
```

không impute tự động.

---

# 58. Bước 52 — Cleft analysis phải báo confidence từng metric

Ví dụ:

```json
{
  "alar_width_mm": {
    "value": 24.31,
    "source_landmarks": [98, 327],
    "landmark_uncertainty_mm": [0.41, 0.37],
    "measurement_uncertainty_mm": 0.56,
    "status": "usable"
  }
}
```

Điều này rất mạnh khi viết paper về low-cost cleft VSP.

---

# 59. Bước 53 — Asymmetry phải chạy trên metric coordinates

Asymmetry engine cần nhận:

```text
measurement_landmarks
measurement_mesh
reference plane
```

Không chạy trên:

```text
smoothed display mesh
sculpted mesh
synthetic completion
```

Với heatmap, màu sắc chỉ là visualization; quantitative endpoint lấy từ raw deviations.

---

# 60. Bước 54 — Reference plane phải có protocol

Ví dụ mid-sagittal plane:

```text
Option A: anatomical landmarks
Option B: symmetry optimization
Option C: predefined protocol
```

Không để algorithm tự đổi method tùy input mà không ghi log.

Lưu:

```json
{
  "reference_plane_method": "ANATOMICAL_3POINT",
  "landmarks_used": [9, 10, 152]
}
```

---

# 61. Bước 55 — Test resolution invariance phải mạnh hơn hiện tại

Hiện test có synthetic scaling 1× / 1.5× / 2×.

Bổ sung:

```text
resize
crop
letterbox
JPEG compression
lens distortion
subpixel marker shift
```

Endpoint:

```text
pose difference
landmark difference
measurement difference
```

---

# 62. Bước 56 — Test motion robustness

Sinh hoặc lấy video có:

```text
0 px motion blur
small blur
moderate blur
high blur
```

Sau đó kiểm:

```text
frame rejection
marker detection
pose stability
landmark stability
final 3D accuracy
```

Quan trọng: không chỉ kiểm “face detected”.

---

# 63. Bước 57 — Test partial occlusion

Bệnh nhi có thể có:

```text
hand
parent hand
feeding tube
mask
marker occlusion
mouth motion
```

Test:

```text
10%
25%
40%
60%
```

occlusion.

Đo reconstruction degradation.

---

# 64. Bước 58 — Test marker size accuracy

Marker thực tế:

```text
15.0 mm
30.0 mm
```

Cố tình in sai:

```text
14.5
15.5
29.5
30.5
```

hệ thống phải phát hiện physical scale mismatch thay vì luôn báo valid.

---

# 65. Bước 59 — Print calibration QA

`get_pdf_standard_markers_info()` hiện đo marker trên rendered PDF.

V3 nên kiểm:

```text
page physical size
marker physical size
printer scaling
borderless vs non-borderless
```

Protocol in:

```text
100% / Actual size
NOT Fit to Page
```

Sau khi in, dùng thước vật lý xác nhận.

Hệ thống nên có field:

```json
{
  "printed_marker_verified": true,
  "measured_size_mm": 29.96
}
```

---

# 66. Bước 60 — Marker rig stability study

Đây là phần nên làm trước clinical dataset.

Cho rig đứng yên:

```text
50–100 frames
```

Đánh giá:

```text
marker center jitter
marker pose jitter
head pose jitter
```

Ví dụ:

```text
σ translation: mm
σ rotation: deg
```

Nếu camera đứng yên mà pose jitter lớn, chưa nên đi sang facial measurement.

---

# 67. Bước 61 — Camera trajectory sanity check

Vẽ:

```text
3D camera centers
```

và:

```text
view direction
```

Trình bày trong Studio:

```text
camera trajectory
+ accepted frames
+ rejected frames
+ baseline heatmap
```

Điều này giúp debug acquisition rất nhanh.

---

# 68. Bước 62 — Pose outlier rejection

Dùng robust filtering:

```text
translation jump > threshold
or
rotation jump > threshold
or
reprojection RMS > threshold
```

Không nên chỉ lấy toàn bộ pose có `success=True`.

---

# 69. Bước 63 — Frame selection tối ưu cho triangulation

Không nhất thiết dùng càng nhiều frame càng tốt.

Tạo selector tối ưu:

```text
maximize
    baseline diversity
    sharpness
    marker confidence
    face coverage
    landmark confidence
```

và minimize:

```text
motion
occlusion
redundant viewpoints
```

Ví dụ target 24–40 frame chất lượng cao thay vì 200 frame có chất lượng lẫn lộn.

---

# 70. Bước 64 — Benchmark frame count

Chạy:

```text
8 frames
12 frames
16 frames
24 frames
32 frames
48 frames
64 frames
```

Đánh giá:

```text
3D RMSE
processing time
landmark coverage
```

Tìm “elbow point”.

Đây có thể trở thành một figure nghiên cứu rất tốt.

---

# 71. Bước 65 — Dense MVS chỉ chạy khi texture/coverage đủ

Preflight trước khi chạy dense:

```text
texture score
blur score
pose count
registered image ratio
sufficient baseline
```

Nếu không đạt:

```text
skip dense MVS
```

Không chạy một cách mù quáng.

---

# 72. Bước 66 — Dense backend interface

Tạo:

```python
class DenseBackend:
    name: str

    def is_available(self) -> bool:
        ...

    def reconstruct(self, request) -> DenseResult:
        ...
```

Implement:

```text
CPU backend
CUDA backend
future Apple / other backend nếu cần
```

---

# 73. Bước 67 — GPU fallback phải observable

UI nên hiển thị:

```text
Dense MVS
Backend requested: CUDA
Backend available: YES
Backend executed: YES
Device: RTX ...
```

hoặc:

```text
Backend requested: CUDA
Backend available: NO
Backend executed: NO
Fallback: CPU
```

Không chỉ một dòng warning trong console.

---

# 74. Bước 68 — Performance profiling

Mỗi stage ghi:

```text
frame extraction: xx s
marker detection: xx s
MediaPipe: xx s
pose estimation: xx s
triangulation: xx s
COLMAP: xx s
dense MVS: xx s
mesh: xx s
export: xx s
```

Tạo benchmark JSON.

Mục tiêu là biết chính xác bottleneck trước khi tối ưu.

---

# 75. Bước 69 — Parallelism

Có thể parallelize:

```text
frame preprocessing
marker detection across independent frames
image quality calculation
```

Nhưng không parallel tùy tiện các thành phần GPU/Streamlit shared state.

Ưu tiên:

```text
joblib / concurrent.futures
```

cho CPU-bound preprocessing nếu benchmark cho thấy lợi ích.

---

# 76. Bước 70 — Cache

Cache nên dựa trên:

```text
video hash
camera profile hash
protocol hash
software version
```

Ví dụ:

```text
cache/
  <video_sha256>/
    frames/
    markers/
    poses/
    landmarks/
    reconstruction/
```

Nếu camera profile thay đổi thì invalid cache geometry.

---

# 77. Bước 71 — Immutable input / reproducibility

Không sửa trực tiếp frame gốc.

```text
raw/
processed/
results/
```

Tất cả artifact cần version metadata.

---

# 78. Bước 72 — Logging

Thay `print()` dần bằng logger:

```python
logger.info(...)
logger.warning(...)
logger.error(...)
```

Có field:

```text
case_id
stage
frame_id
```

Không log thông tin định danh bệnh nhân.

---

# 79. Bước 73 — PII-safe case ID

Không dùng tên file bệnh nhân làm ID trong result.

Tạo:

```text
anonymous_case_id
```

và lưu mapping riêng bên ngoài pipeline nếu cần.

---

# 80. Bước 74 — Report structure

Report nên có 6 phần:

```text
1. Acquisition
2. Calibration
3. Reconstruction
4. Metric QA
5. Clinical measurements
6. Limitations / warnings
```

Đặc biệt mục 6 phải xuất hiện nếu:

```text
inferred landmarks > 0
camera fallback used
surface validation absent
baseline insufficient
```

---

# 81. Bước 75 — “Clinical readiness” không phải “diagnosis”

Tên state đề xuất:

```text
CLINICAL_MEASUREMENT_READY
```

không phải:

```text
CLINICAL_DIAGNOSIS_VALID
```

Pipeline này là hệ thống imaging/measurement, không tự động biến thành diagnostic device chỉ nhờ reconstruction.

---

# 82. Bước 76 — Migration theo commit nhỏ

Không merge toàn bộ V3 trong một commit.

## Commit 01

```text
refactor: isolate lightweight pipeline imports
```

## Commit 02

```text
feat: add marker registry and physical size mapping
```

## Commit 03

```text
feat: add camera calibration profile schema
```

## Commit 04

```text
feat: add ChArUco calibration pipeline
```

## Commit 05

```text
refactor: metric camera pose from rigid marker rig
```

## Commit 06

```text
feat: robust multiview landmark refinement
```

## Commit 07

```text
feat: per-landmark uncertainty estimation
```

## Commit 08

```text
refactor: separate measurement and display geometry
```

## Commit 09

```text
feat: explicit clinical readiness state machine
```

## Commit 10

```text
feat: dense reconstruction backend interface
```

## Commit 11

```text
feat: provenance and reproducibility manifest
```

## Commit 12

```text
feat: synthetic and phantom validation suite
```

---

# 83. Bước 77 — Test gate trước mỗi release

Không tạo release V3 nếu chưa pass:

```text
[ ] compileall
[ ] unit tests
[ ] synthetic geometry
[ ] distortion test
[ ] marker physical size test
[ ] camera calibration validation
[ ] resolution invariance
[ ] baseline robustness
[ ] motion robustness
[ ] phantom accuracy
[ ] repeated scan
[ ] export integrity
```

---

# 84. Bước 78 — Acceptance criteria cho V3.0

## Acquisition

```text
100% frames in metric mode use a known camera profile
```

## Marker

```text
0 physical-size guesses from image position
0 dictionary/ID collisions
```

## Geometry

```text
metric pose comes from calibrated camera + rigid rig
```

## Landmark

```text
all measured vs inferred points explicitly separated
```

## Mesh

```text
measurement mesh contains no synthetic surface deformation
```

## QA

```text
clinical_readiness has deterministic gating
```

## Validation

```text
synthetic + phantom + repeatability tests exist
```

## Reproducibility

```text
camera profile + protocol + software commit saved with result
```

---

# 85. Bước 79 — Acceptance criteria cho V3.1

Sau khi V3.0 ổn định:

```text
[ ] landmark uncertainty
[ ] multi-scale ICP benchmark
[ ] semantic face mask
[ ] adaptive dense MVS
[ ] local cleft QA
[ ] per-region error map
[ ] confidence calibration
```

---

# 86. Bước 80 — Acceptance criteria cho V3.2 / research release

```text
[ ] reference 3D scanner validation
[ ] Bland–Altman
[ ] surface deviation analysis
[ ] pediatric acquisition stress test
[ ] cross-device camera study
[ ] manuscript-ready automated report
```

---

# 87. Mapping cụ thể từ file V2 → V3

| File hiện tại | Hướng sửa |
|---|---|
| `pipeline/__init__.py` | giảm eager imports / lazy loading |
| `pipeline/module3_aruco.py` | marker registry, dictionary-safe IDs, rigid-rig pose |
| `pipeline/module3b_camera_calibration.py` | ChArUco calibration + camera profile + crop-aware intrinsics |
| `pipeline/module4_sfm.py` | robust multiview geometry, separate metric/display, backend interfaces |
| `pipeline/module4b_dense.py` | giữ CPU backend, chuẩn hóa interface |
| `pipeline/module4b_dense_gpu.py` | tạo mới nếu dùng CUDA backend |
| `pipeline/module5_meshing.py` | measurement mesh vs display mesh |
| `pipeline/module6_calibration.py` | metric registration / scale only from validated geometry |
| `pipeline/module6b_cephalometrics.py` | chỉ nhận measurement landmarks |
| `pipeline/module6c_asymmetry_dmfr.py` | metric geometry only |
| `pipeline/module7_ai_assistant.py` | AI explanation, bỏ semantic certification |
| `pipeline/module8_metric_validation.py` | bias/MAE/RMSE/Bland–Altman/provenance |
| `pipeline/module8b_scan_repeatability.py` | uncertainty/repeatability expansion |
| `app.py` | UI thin layer |
| `app_3d.py` | viewer/report UI thin layer |
| `tests/*` | split unit/synthetic/phantom/integration |
| `requirements.txt` | migrate to lock/constraints |
| `config/user_settings.json` | protocol + calibration references |

---

# 88. P0 implementation — đoạn code mẫu cho readiness state

Tạo:

```text
pipeline/domain/qa.py
```

Ví dụ:

```python
from dataclasses import dataclass, field
from typing import List

@dataclass
class MetricReadiness:
    geometry_valid: bool = False
    metric_scale_valid: bool = False
    surface_accuracy_validated: bool = False
    clinical_measurement_ready: bool = False
    reasons: List[str] = field(default_factory=list)


def evaluate_readiness(
    *,
    geometry_valid: bool,
    metric_scale_valid: bool,
    surface_accuracy_validated: bool,
    required_validation: bool = True,
    reasons=None,
) -> MetricReadiness:
    reasons = list(reasons or [])
    ready = (
        geometry_valid
        and metric_scale_valid
        and (
            surface_accuracy_validated
            if required_validation
            else True
        )
    )
    return MetricReadiness(
        geometry_valid=geometry_valid,
        metric_scale_valid=metric_scale_valid,
        surface_accuracy_validated=surface_accuracy_validated,
        clinical_measurement_ready=ready,
        reasons=reasons,
    )
```

Không để Gemini hay UI tự quyết định `clinical_measurement_ready`.

---

# 89. P0 implementation — marker registry mẫu

Tạo:

```text
pipeline/markers/registry.py
```

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class MarkerSpec:
    dictionary: str
    marker_id: int
    role: str
    size_mm: float

    @property
    def key(self):
        return f"{self.dictionary}:{self.marker_id}"
```

Và:

```python
REGISTRY = {
    "DICT_6X6_250:0": MarkerSpec(
        dictionary="DICT_6X6_250",
        marker_id=0,
        role="forehead_left",
        size_mm=30.0,
    ),
}
```

---

# 90. P0 implementation — marker detection output

Không trả:

```python
{"ids": {0, 1, 2}}
```

mà trả:

```python
{
    "markers": [
        {
            "key": "DICT_6X6_250:0",
            "id": 0,
            "dictionary": "DICT_6X6_250",
            "nominal_size_mm": 30.0,
            "corners_px": ..., 
            "quality": ...,
        }
    ]
}
```

---

# 91. P0 implementation — measurement landmark array

Dùng:

```python
measurement_xyz = np.full(
    (478, 3),
    np.nan,
    dtype=np.float64,
)

measurement_valid = np.zeros(478, dtype=bool)

for lm in reconstructed_landmarks:
    if lm.measured and np.all(np.isfinite(lm.xyz_mm)):
        measurement_xyz[lm.landmark_id] = lm.xyz_mm
        measurement_valid[lm.landmark_id] = True
```

Display geometry có thể clone và complete riêng.

---

# 92. P1 implementation — robust landmark refinement

Pseudo-implementation:

```python
from scipy.optimize import least_squares


def project_point(X, R, t, K, D):
    # return 2D projected point
    ...


def residual_fn(X, observations, K, D):
    residuals = []
    X = np.asarray(X, dtype=np.float64).reshape(3)

    for obs in observations:
        uv_hat = project_point(
            X,
            obs.R,
            obs.t,
            K,
            D,
        )
        residuals.extend(obs.uv - uv_hat)

    return np.asarray(residuals)


res = least_squares(
    residual_fn,
    x0=xyz0,
    args=(observations, K, D),
    loss="huber",
    f_scale=1.0,
)
```

Sau đó lưu Jacobian để ước lượng uncertainty.

---

# 93. P1 implementation — separate mesh products

```python
measurement_mesh = build_raw_measurement_mesh(
    measurement_xyz,
    measurement_valid,
)

display_mesh = build_display_mesh(
    measurement_mesh,
    allow_completion=True,
    allow_smoothing=True,
)
```

Không dùng cùng object rồi mutate qua lại.

---

# 94. P1 implementation — dense backend

```python
class DenseBackend:
    name = "base"

    def is_available(self) -> bool:
        raise NotImplementedError

    def reconstruct(self, request):
        raise NotImplementedError
```

CPU:

```python
class CpuDenseBackend(DenseBackend):
    name = "cpu"
```

CUDA:

```python
class CudaDenseBackend(DenseBackend):
    name = "cuda"
```

Selector:

```python
def select_dense_backend(preferred="cuda"):
    if preferred == "cuda" and CudaDenseBackend().is_available():
        return CudaDenseBackend()
    return CpuDenseBackend()
```

Nhưng phải ghi rõ backend đã thực sự chạy.

---

# 95. P1 implementation — provenance manifest

Tạo:

```text
pipeline/reporting/provenance.py
```

```python
from datetime import datetime, timezone
import platform
import sys


def build_provenance(...):
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "software_version": software_version,
        "git_commit": git_commit,
        "camera_profile_id": camera_profile_id,
        "protocol_id": protocol_id,
    }
```

---

# 96. Cấu trúc output case V3 đề xuất

```text
case_001/
│
├── raw/
│   └── video.mp4
│
├── qa/
│   ├── frames.csv
│   ├── markers.json
│   ├── camera_poses.json
│   └── reconstruction_qc.json
│
├── geometry/
│   ├── measurement_landmarks.csv
│   ├── measurement_landmarks.json
│   ├── measurement_mesh.ply
│   ├── display_mesh.ply
│   └── dense_points.ply
│
├── metrics/
│   ├── anthropometry.csv
│   ├── cleft_metrics.csv
│   └── asymmetry.csv
│
├── validation/
│   ├── metric_validation.json
│   └── repeatability.json
│
└── provenance.json
```

---

# 97. Chiến lược nâng cấp thực tế trong 4 giai đoạn

## Phase A — Hardening

Ưu tiên:

```text
P0 bug fixes
lazy imports
marker registry
clinical gating
measurement/display separation
```

Kết quả: V2.5 ổn định hơn, chưa cần thay toàn bộ geometry.

## Phase B — Metric Core

```text
ChArUco calibration
rig geometry
all-rig PnP
camera trajectory
robust multiview triangulation
uncertainty
```

Kết quả: V3.0 metric prototype.

## Phase C — Dense + Research Validation

```text
COLMAP Sim(3)
dense backend
semantic mask
repeatability
phantom
reference scanner
```

Kết quả: research-ready.

## Phase D — Productization

```text
service architecture
UI refactor
installer/EXE
locked dependencies
logs/cache
```

Kết quả: deployable application.

---

# 98. Những phần của V2 nên giữ nguyên hoặc tái sử dụng

Không cần bỏ:

```text
MediaPipe 478
expression gating concept
ArUco printable protocol
MultiMarkerHeadRig API idea
COLMAP integration concept
cephalometric measurement layer
cleft atlas
repeatability framework
asymmetry engine
3D export
Streamlit viewer
```

Nhưng các thành phần trên phải được làm sạch về data contract và metric provenance.

---

# 99. Những phần không nên giữ trong “measurement truth path”

Không để các heuristic sau nằm trên path đo lường cuối:

```text
image-Y based marker size classification
mean mm/px global scale
synthetic landmark offset
18% COLMAP-driven landmark deformation
forehead +8 mm extension
smoothing of measured surface
AI certification
65° FOV assumption
zero distortion assumption
silent fallback
```

Chúng có thể vẫn tồn tại trong display / diagnostic mode nếu gắn nhãn rõ ràng.

---

# 100. V3 nên có 3 chế độ thay vì 2

## 1. Preview mode

Mục tiêu:

```text
fast
forgiving
visual
```

Có thể dùng default camera model.

## 2. Research metric mode

Mục tiêu:

```text
strict
reproducible
quantitative
```

Yêu cầu calibration + marker protocol.

## 3. Clinical measurement mode

Mục tiêu:

```text
strictest
validated thresholds
no synthetic fallback
```

Chỉ bật khi reference validation đã được thiết lập.

---

# 101. Checklist triển khai theo thứ tự

```text
[01] Fix missing module4b_dense_gpu reference
[02] Fix pipeline/__init__.py eager imports
[03] Add marker registry
[04] Use (dictionary, id) as marker key
[05] Remove Y-position scale inference
[06] Remove global mm/px as 3D scale source
[07] Add camera profile schema
[08] Add ChArUco calibration
[09] Block metric mode without calibration
[10] Build physical marker-rig geometry
[11] All-rig solvePnPRansac + LM
[12] Add frame pose QA
[13] MediaPipe VIDEO mode
[14] Fix no-face acceptance bug
[15] Robust multiview initialization
[16] Multi-view nonlinear refinement
[17] No inferred points in measurement array
[18] Add landmark uncertainty
[19] Split measurement/display mesh
[20] Replace heuristic COLMAP fusion with Sim(3)
[21] ICP only as refinement
[22] Dense backend interface
[23] Semantic face segmentation
[24] Clinical thresholds YAML
[25] Provenance manifest
[26] Synthetic tests
[27] Distortion tests
[28] Phantom tests
[29] Repeatability tests
[30] Reference scanner validation
```

---

# 102. Tiêu chí “đã sửa thật”

Một mục chỉ được đánh dấu DONE khi có cả 3:

```text
CODE
+ TEST
+ OUTPUT EVIDENCE
```

Ví dụ camera calibration:

```text
CODE: ChArUco calibration implemented
TEST: calibration regression passes
EVIDENCE: calibration_profile.json + RMS report
```

Không đánh dấu DONE chỉ vì function chạy không báo exception.

---

# 103. Kết luận kỹ thuật

V2 hiện tại có architecture đủ tốt để trở thành nền của V3. Điểm cần thay đổi không phải số lượng feature mà là **measurement integrity**.

Thứ tự ưu tiên thực tế:

```text
1. Camera metric truth
2. Marker physical truth
3. Rigid head coordinate system
4. Robust multiview geometry
5. Uncertainty
6. Measurement/display separation
7. Deterministic QA
8. Reference validation
9. Dense refinement
10. UI / AI / productization
```

Nếu chỉ có thời gian làm một cụm thay đổi, hãy làm:

```text
ChArUco camera calibration
+
physical marker registry
+
rig-based PnP
+
robust multiview triangulation
+
measurement/display separation
+
explicit readiness states
```

Đây là phần biến hệ thống từ một **3D facial reconstruction prototype** thành một **metric craniofacial measurement research platform**.

---

# 104. Ghi chú về các version dependency

Không nên nâng dependency theo kiểu “latest everything”. Archive hiện dùng range khá rộng trong `requirements.txt`. Sau khi refactor core ổn định, quy trình nên là:

```text
pin versions
→ run full regression
→ benchmark geometry
→ benchmark runtime
→ record environment
→ release
```

Đặc biệt cần regression-test sau mỗi thay đổi của:

```text
OpenCV
PyCOLMAP
Open3D
MediaPipe
NumPy
SciPy
```

---

# 105. Recommended first implementation milestone

Milestone đầu tiên nên tạo branch:

```text
a> feature/metric-core-v3
```

và hoàn thành đúng 8 deliverables:

```text
1. marker_rig.yaml
2. camera_profile.json schema
3. ChArUco calibration function
4. all-rig PnP
5. robust landmark triangulation
6. uncertainty output
7. measurement/display mesh split
8. metric readiness state
```

Sau khi 8 mục này pass test, mới quay lại dense MVS, semantic segmentation và UI optimization.

---

# 106. Definition of Done cho Metric Core V3

```text
CAMERA
  [ ] calibrated
  [ ] distortion known
  [ ] crop/resize tracked

MARKER
  [ ] dictionary fixed
  [ ] physical size fixed by registry
  [ ] rigid geometry measured

POSE
  [ ] all-rig PnP
  [ ] reprojection QA
  [ ] trajectory QA

LANDMARK
  [ ] multiview refinement
  [ ] measured vs inferred separated
  [ ] uncertainty available

MESH
  [ ] raw measurement mesh
  [ ] display mesh separated

QA
  [ ] geometry_valid
  [ ] metric_scale_valid
  [ ] surface_accuracy_validated
  [ ] clinical_measurement_ready

REPRODUCIBILITY
  [ ] protocol ID
  [ ] camera ID
  [ ] software version
  [ ] git commit
  [ ] artifact manifest
```

---

# 107. Final note

Đây là **migration specification**, không phải patch đã tự động sửa code trong archive. Các code block trong tài liệu là target implementation / skeleton để triển khai tuần tự.

Các lỗi đã xác minh từ archive gồm:

1. `module4_sfm.py` tham chiếu `module4b_dense_gpu.py` nhưng file đó không tồn tại trong archive.
2. `pipeline/__init__.py` eager-import `module4_sfm`, làm unit-test nhẹ bị block khi `open3d` không có trong environment.
3. `module3_aruco.py` đang dùng ID số mà không gắn dictionary trong cấu trúc detection tổng hợp.
4. `compute_marker_metrics()` vẫn có logic suy đoán kích thước marker từ kích thước pixel / vị trí ảnh.
5. `triangulate_facial_landmarks_multiview()` hiện có fallback/inference cho landmark không triangulate được; dữ liệu measurement cần tách riêng khỏi display completion.
6. `module4_sfm.py` có nhánh fusion COLMAP dùng global scale matching và deformation heuristic; không nên để nhánh này sửa metric landmarks trong clinical measurement path.
7. `module1b_expression_filter.py` có logic cần xem lại để đảm bảo `face_not_detected` không bị coi là frame đạt trong metric acquisition.

---

## Appendix A — File priority matrix

| Priority | File | Work |
|---|---|---|
| P0 | `pipeline/__init__.py` | isolate imports |
| P0 | `pipeline/module3_aruco.py` | marker registry + key + scale |
| P0 | `pipeline/module3b_camera_calibration.py` | calibrated camera |
| P0 | `pipeline/module4_sfm.py` | metric geometry + fallback separation |
| P0 | `pipeline/module1b_expression_filter.py` | correct frame gate |
| P1 | `pipeline/module5_meshing.py` | raw/display mesh |
| P1 | `pipeline/module6_calibration.py` | metric registration |
| P1 | `pipeline/module8_metric_validation.py` | error + uncertainty |
| P1 | `pipeline/module8b_scan_repeatability.py` | repeatability |
| P1 | `pipeline/module4b_dense.py` | backend abstraction |
| P2 | `pipeline/module2_segmentation.py` | semantic segmentation |
| P2 | `pipeline/module7_ai_assistant.py` | AI adapter |
| P2 | `app.py` | UI refactor |
| P2 | `app_3d.py` | viewer refactor |
| P3 | packaging | Windows EXE / installer |

---

## Appendix B — Suggested research figures generated automatically by V3

1. **Camera trajectory + accepted/rejected frames**
2. **Per-landmark reprojection error histogram**
3. **Per-landmark uncertainty heatmap**
4. **Triangulation baseline-angle distribution**
5. **Reference scanner surface deviation map**
6. **Bland–Altman plots for anthropometric measurements**
7. **Frame-count vs 3D RMSE curve**
8. **Resolution / crop invariance plot**
9. **Repeatability heatmap**
10. **Cleft-region local accuracy map**

Các figure này có giá trị nghiên cứu cao hơn việc bổ sung thêm các hiệu ứng UI.

---

**Document status:** Draft V3 migration specification based on direct inspection of `aruco_face_3d_en.zip`.
