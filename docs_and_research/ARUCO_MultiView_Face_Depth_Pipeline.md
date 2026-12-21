# Quy trình tạo bản đồ độ sâu khuôn mặt 3D từ ArUco và video đa góc độ

## 1. Mục tiêu

Xây dựng một pipeline giá rẻ để biến **video RGB đa góc độ của khuôn mặt** thành:

- point cloud / mesh 3D khuôn mặt;
- hệ tọa độ metric với đơn vị **mm**;
- bản đồ độ sâu (depth map) hoặc height/depth map;
- các landmark 3D có tọa độ `(X, Y, Z)` theo mm;
- các phép đo nhân trắc 3D như khoảng cách Euclidean, độ sâu mũi, độ nhô môi, độ bất đối xứng.

### Nguyên tắc quan trọng

**ArUco không tự tạo ra bản đồ độ sâu.**

ArUco cung cấp:

1. kích thước chuẩn đã biết;
2. các điểm chuẩn hình học;
3. pose của camera/marker;
4. metric scale.

Phần tạo ra chiều sâu của khuôn mặt phải đến từ một phương pháp tái tạo 3D như:

- Stereo triangulation;
- Structure from Motion (SfM);
- Multi-View Stereo (MVS);
- hoặc depth model, sau đó được hiệu chuẩn metric.

Pipeline khuyến nghị cho nghiên cứu:

```text
RGB video đa góc
      │
      ▼
Camera calibration
      │
      ▼
ArUco detection
      │
      ▼
Camera / marker pose
      │
      ▼
Multi-view reconstruction
      │
      ▼
3D face
      │
      ▼
Metric registration bằng ArUco
      │
      ▼
XYZ (mm)
      │
      ├─────────────► Depth map
      │
      └─────────────► Facial landmarks / anthropometry
```

---

# 2. Kiến trúc tổng thể

```text
                 VIDEO RGB
                     │
                     ▼
            Frame extraction
                     │
                     ▼
          Camera calibration
                     │
                     ▼
       ┌─────────────┴─────────────┐
       │                           │
       ▼                           ▼
 ArUco detection             Face tracking /
       │                    landmark detection
       ▼                           │
 Marker corners + pose             │
       │                           │
       └─────────────┬─────────────┘
                     ▼
             Multi-view geometry
                     │
             ┌───────┴───────┐
             ▼               ▼
            SfM             MVS
             │               │
             └───────┬───────┘
                     ▼
              3D face model
                     │
                     ▼
       Metric alignment / scaling
                     │
                     ▼
                XYZ in mm
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
      Depth map              Landmarks
          │                     │
          ▼                     ▼
   2.5D visualization      Measurements
```

---

# 3. Phần cứng và dữ liệu đầu vào

## 3.1. Camera

Có thể bắt đầu với:

- iPhone/smartphone RGB;
- camera mirrorless;
- webcam chất lượng cao;
- hai camera stereo nếu muốn cải thiện độ chính xác depth.

Ưu tiên:

- độ phân giải cao;
- tiêu cự cố định hoặc khóa tiêu cự;
- exposure/white balance cố định;
- tránh autofocus thay đổi trong khi quay;
- tránh motion blur.

## 3.2. ArUco

Nên sử dụng marker có:

- kích thước được đo thực tế bằng thước chính xác;
- độ phẳng tốt;
- in trên vật liệu cứng;
- cạnh sắc, không bị cong;
- kích thước marker đủ lớn để phát hiện ổn định.

Ví dụ:

```text
Marker size = 30.00 mm
```

Không được chỉ lấy kích thước "thiết kế trên file in". Nên xác nhận kích thước thực tế của marker sau khi in.

## 3.3. Bố trí marker

Một bố trí ban đầu phù hợp cho khuôn mặt:

```text
             [A1]

       [A2]       [A3]

             [A4]
```

Mục tiêu:

- marker phân bố quanh khuôn mặt;
- càng nhiều marker được nhìn thấy đồng thời càng tốt;
- tạo một vùng chuẩn có kích thước thực;
- tránh marker che các landmark lâm sàng quan trọng.

Đối với nghiên cứu định lượng, nên đánh giá thêm:

- khoảng cách giữa các marker;
- độ ổn định cơ học;
- chuyển động tương đối của marker so với da;
- reprojection error.

---

# 4. Camera calibration

Đây là bước bắt buộc nếu mục tiêu là đo lường.

Cần xác định:

```text
fx
fy
cx
cy
k1
k2
p1
p2
k3 ...
```

Ma trận camera:

```text
K = | fx  0  cx |
    | 0  fy  cy |
    | 0   0   1 |
```

## 4.1. Khuyến nghị

Có thể dùng:

- chessboard;
- ChArUco board.

Chụp nhiều tư thế của board trong toàn bộ vùng hình ảnh.

## 4.2. Đánh giá calibration

Không chỉ lưu camera matrix. Cần lưu:

- RMS reprojection error;
- distortion coefficients;
- resolution;
- calibration date;
- camera/lens configuration.

Ví dụ:

```text
Image size: 1920 × 1080
RMS reprojection error: 0.25 px
```

Không nên trộn camera calibration giữa các camera/lens khác nhau.

---

# 5. Tiền xử lý video

## 5.1. Đọc video

Tách video thành frame:

```text
video.mp4
   │
   ├── frame_0001.jpg
   ├── frame_0002.jpg
   ├── frame_0003.jpg
   └── ...
```

Không nhất thiết phải dùng mọi frame.

Có thể lấy mỗi:

```text
5–10 frame
```

hoặc chọn frame dựa trên mức thay đổi góc nhìn.

## 5.2. Kiểm tra chất lượng frame

Loại bỏ frame có:

- motion blur;
- ArUco bị che;
- phản chiếu mạnh;
- overexposure;
- khuôn mặt bị nhòe;
- thay đổi biểu cảm quá lớn;
- góc nhìn quá cực đoan nếu hệ thống không xử lý tốt.

---

# 6. Detect ArUco

Mỗi frame:

```text
frame
  │
  ▼
ArUco detector
  │
  ├── marker ID
  ├── 4 corners
  └── detection confidence / quality metrics
```

Ví dụ:

```python
corners, ids, rejected = detector.detectMarkers(frame)
```

Các corner cần được lưu theo đúng thứ tự.

Ví dụ:

```text
C1 ───────── C2
│             │
│   ArUco     │
│             │
C4 ───────── C3
```

---

# 7. Ước lượng pose ArUco

Nếu biết:

- camera matrix `K`;
- distortion coefficients;
- marker length;

ta có thể ước lượng:

```text
rvec
tvec
```

Trong OpenCV:

```python
rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(
    corners,
    marker_length,
    camera_matrix,
    dist_coeffs
)
```

Nếu marker length được đưa vào theo mm, các tọa độ `tvec` cũng theo mm.

Ví dụ:

```text
marker_length = 30.0   # mm
```

### Lưu ý

Không nên hiểu:

```text
ArUco pose = face depth map
```

Mà đúng hơn:

```text
ArUco pose = geometric reference
```

---

# 8. Xây dựng hệ tọa độ metric

Giả sử marker có kích thước thực:

```text
L = 30.0 mm
```

Ta định nghĩa bốn corner trong hệ tọa độ marker:

```text
(-L/2, +L/2, 0)
(+L/2, +L/2, 0)
(+L/2, -L/2, 0)
(-L/2, -L/2, 0)
```

Kết hợp với `rvec`, `tvec`, ta có vị trí thực của marker trong camera coordinate system.

Nếu có nhiều marker, có thể hợp nhất chúng thành một **rigid reference coordinate system**.

---

# 9. Camera pose theo video đa góc

Với từng frame `i`:

```text
Frame i
  │
  ├── ArUco
  │      └── camera pose
  │
  └── facial image
```

Ta có:

```text
R_i
t_i
```

cho camera tại từng thời điểm.

Tập camera poses:

```text
C1, C2, C3, C4, ..., CN
```

được dùng để tái tạo hình học 3D.

---

# 10. Multi-view reconstruction

Có hai hướng chính.

## 10.1. SfM + MVS

Khuyến nghị cho pipeline nghiên cứu.

### SfM

Tìm:

- camera poses;
- feature correspondences;
- sparse 3D points.

```text
Images
  ↓
Feature matching
  ↓
SfM
  ↓
Camera poses + sparse point cloud
```

### MVS

Dùng nhiều view để tạo:

```text
dense point cloud
```

hoặc mesh.

```text
Sparse reconstruction
       ↓
Dense reconstruction
       ↓
Face point cloud
       ↓
Mesh
```

## 10.2. Stereo / depth camera

Nếu sử dụng hai camera đã calibration:

```text
Left camera      Right camera
      \             /
       \           /
        \         /
         \       /
           FACE
```

Depth có thể được tính từ triangulation:

```text
Z = fB / d
```

Trong đó:

- `f` = focal length;
- `B` = baseline;
- `d` = disparity;
- `Z` = depth.

Phương pháp stereo có ưu điểm là depth mang tính hình học trực tiếp.

---

# 11. Vấn đề scale trong SfM

SfM thông thường có thể tạo một model ở **arbitrary scale**.

Ví dụ:

```text
Model distance:
20.3 units
```

không có nghĩa là:

```text
20.3 mm
```

Đây là lý do ArUco rất hữu ích.

Ta dùng các điểm có tọa độ:

```text
P_model
```

và điểm thực:

```text
P_real
```

để xác định phép biến đổi:

```text
P_real = s R P_model + t
```

Trong đó:

- `s` = scale;
- `R` = rotation;
- `t` = translation.

Đây là **similarity transformation**.

---

# 12. Metric registration bằng ArUco

Đây là bước trung tâm.

## 12.1. Tạo tập điểm tương ứng

Ví dụ 4 marker × 4 corner:

```text
16 correspondences
```

Hệ model:

```text
P_model_1
P_model_2
...
P_model_16
```

Hệ metric:

```text
P_real_1
P_real_2
...
P_real_16
```

## 12.2. Giải similarity transform

Tìm:

```text
s, R, t
```

sao cho:

```text
Σ ||P_real_i - (s R P_model_i + t)||²
```

nhỏ nhất.

Có thể dùng:

- Umeyama alignment;
- Procrustes similarity transform;
- Horn method.

### Khuyến nghị

**Umeyama similarity alignment** là lựa chọn thực dụng và dễ kiểm tra.

---

# 13. Vì sao không chỉ nhân một scale?

Cách đơn giản:

```text
Depth_real = Depth_model × scale
```

có thể đủ để visualization, nhưng không phải lựa chọn tốt nhất cho đo nhân trắc.

Model có thể có:

- sai scale;
- sai orientation;
- sai origin;
- sai trục XYZ.

Do đó nên dùng:

```text
P_real = s R P_model + t
```

thay vì:

```text
P_real = P_model × s
```

---

# 14. Tạo metric face model

Sau khi có `s`, `R`, `t`, biến đổi toàn bộ point cloud:

```python
P_metric = s * (R @ P_model) + t
```

Kết quả:

```text
X_mm
Y_mm
Z_mm
```

Tất cả điểm trên face model nay nằm trong hệ tọa độ metric.

---

# 15. Tạo bản đồ độ sâu

Sau khi có point cloud/mesh metric:

```text
(X, Y, Z) in mm
```

có thể tạo depth map.

## 15.1. Camera depth map

Nếu muốn depth theo hướng camera:

```text
Depth(u,v) = Z_camera
```

Ví dụ:

```text
pixel (512,380)
depth = 483.7 mm
```

## 15.2. Facial surface depth map

Có thể chọn một reference plane:

```text
Z = 0
```

hoặc một plane lâm sàng được xác định từ landmark/reference markers.

Sau đó:

```text
Depth = Z_surface - Z_reference
```

hoặc dùng khoảng cách vuông góc đến reference plane.

### Không nên gọi mọi `Z` là "độ sâu"

Cần ghi rõ:

- camera-axis depth;
- perpendicular distance;
- Euclidean distance.

---

# 16. Reference plane cho khuôn mặt

Một cách thực dụng:

1. xác định một mặt phẳng tham chiếu;
2. đưa khuôn mặt vào hệ tọa độ đó;
3. tính khoảng cách vuông góc của từng vertex tới mặt phẳng.

Ví dụ:

```text
                 Face
                  ●
                 / \
                /   \
---------------/-----\---------  Reference plane
```

Bản đồ khi đó biểu diễn:

```text
distance_to_reference_plane (mm)
```

Cách này thường dễ diễn giải hơn `raw camera Z`.

---

# 17. Facial landmarks

Sau khi có metric 3D:

```text
Face mesh
   │
   ▼
Landmark model
   │
   ▼
2D landmark
   │
   ▼
3D correspondence
   │
   ▼
XYZ (mm)
```

Các landmark có thể gồm:

- Trichion;
- Nasion;
- Pronasale;
- Subnasale;
- Labrale superius;
- Labrale inferius;
- Alare;
- Chelion;
- Pogonion;
- Menton.

Nếu sử dụng MediaPipe hoặc model khác, cần kiểm tra:

- landmark có thực sự cùng coordinate frame với reconstruction hay không;
- depth của model là metric hay relative;
- sai số landmark.

---

# 18. Đo khoảng cách 3D

Với hai landmark:

```text
P1 = (X1,Y1,Z1)
P2 = (X2,Y2,Z2)
```

Khoảng cách:

```text
d = sqrt(
    (X1-X2)^2 +
    (Y1-Y2)^2 +
    (Z1-Z2)^2
)
```

Đơn vị:

```text
mm
```

Ví dụ có thể tính:

```text
Al-Al
Sn-Ls
Prn-Sn
Ch-Ch
```

---

# 19. Đo chiều sâu khuôn mặt

Nếu cần đo độ nhô của mũi:

```text
Reference plane
       │
       │      Prn
       │       ●
       │      /
       │     /
       └────/────────
```

Không nên chỉ lấy một tọa độ `Z` tùy ý.

Nên xác định:

```text
distance(Prn, reference_plane)
```

tức khoảng cách vuông góc từ Prn tới mặt phẳng tham chiếu.

Công thức khoảng cách từ điểm:

```text
P = (x,y,z)
```

tới plane:

```text
ax + by + cz + d = 0
```

là:

```text
distance =
|ax + by + cz + d|
-------------------
sqrt(a² + b² + c²)
```

---

# 20. Validation bắt buộc

Một pipeline nghiên cứu không nên chỉ tạo ra một mesh đẹp.

Cần validation.

## 20.1. Validation scale

Đặt các khoảng cách đã biết vào reference setup.

Ví dụ:

```text
30.00 mm ArUco
50.00 mm reference distance
100.00 mm reference distance
```

So sánh:

```text
Measured
vs
Known
```

## 20.2. Reprojection error

Chiếu điểm 3D trở lại ảnh:

```text
3D point
   ↓
projection
   ↓
predicted pixel
```

so sánh với pixel quan sát.

Báo:

- mean reprojection error;
- median;
- RMS;
- 95th percentile;
- maximum.

## 20.3. Landmark validation

So sánh khoảng cách trên 3D model với phép đo chuẩn:

```text
Reference measurement
vs
3D measurement
```

Báo:

- MAE;
- RMSE;
- bias;
- ICC nếu phù hợp;
- Bland–Altman nếu cần đánh giá agreement.

---

# 21. Kiểm soát lỗi đặc biệt với khuôn mặt

Khuôn mặt là vật thể **non-rigid**.

Các yếu tố gây sai số:

- chớp mắt;
- nói;
- cười;
- chuyển động môi;
- thay đổi tư thế;
- thở;
- da mềm;
- marker dịch chuyển trên da.

Do đó nên yêu cầu:

```text
Neutral expression
Head stabilized
Mouth relaxed
Eyes open
Minimal movement
```

Trong nghiên cứu trẻ khe hở môi, vấn đề chuyển động sẽ nghiêm trọng hơn.

---

# 22. Quy trình khuyến nghị cho video 10 giây

Ví dụ:

```text
Video: 10 s
FPS: 30
```

Không nhất thiết xử lý cả 300 frame.

Có thể:

```text
Video
 ↓
Quality filtering
 ↓
50–100 good frames
 ↓
ArUco tracking
 ↓
SfM
 ↓
MVS
 ↓
Metric registration
 ↓
Face mesh
```

Tùy mức GPU/CPU.

---

# 23. Pseudocode toàn bộ pipeline

```python
# 1. Load video
frames = extract_frames(video)

# 2. Detect ArUco
for frame in frames:
    markers = detect_aruco(frame)

# 3. Estimate camera / marker pose
for frame in frames:
    pose = estimate_marker_pose(
        markers,
        K,
        dist_coeffs,
        marker_size_mm
    )

# 4. Select high-quality frames
frames = quality_filter(frames)

# 5. Multi-view reconstruction
sfm_model = run_sfm(frames)

dense_model = run_mvs(
    frames,
    sfm_model
)

# 6. Find ArUco points in reconstruction
P_model = get_marker_corner_points(
    dense_model
)

# 7. Known metric marker coordinates
P_real = get_metric_aruco_coordinates(
    marker_size_mm
)

# 8. Similarity alignment
s, R, t = umeyama_similarity(
    P_model,
    P_real
)

# 9. Convert all 3D points to mm
P_metric = transform(
    dense_model,
    s, R, t
)

# 10. Generate facial depth map
depth_map = generate_depth_map(
    P_metric,
    reference_plane
)

# 11. Facial landmarks
landmarks = detect_face_landmarks(frames)

# 12. Map landmarks onto 3D surface
landmarks_3d = lift_landmarks_to_3d(
    landmarks,
    P_metric
)

# 13. Measurements
measurements = calculate_anthropometry(
    landmarks_3d
)

# 14. Validation
report = validate(
    reprojection_error,
    reference_distances,
    landmarks_3d
)
```

---

# 24. Công cụ đề xuất

## Capture

- iPhone / smartphone RGB
- ArUco / ChArUco
- tripod hoặc head stabilization

## Calibration

- OpenCV
- ChArUco calibration

## Marker tracking

- OpenCV ArUco

## SfM

- COLMAP

## Dense reconstruction

- COLMAP MVS
- OpenMVS
- hoặc pipeline MVS tương đương

## Mesh processing

- Open3D
- PyMeshLab / MeshLab
- trimesh

## Landmark

- MediaPipe Face Mesh
- HRNet hoặc facial landmark network chuyên biệt
- model tùy mục tiêu nghiên cứu

## Visualization

- Open3D
- Plotly
- PyVista
- Streamlit

---

# 25. Cấu trúc thư mục dự án

```text
face_depth_project/
│
├── data/
│   ├── video/
│   ├── frames/
│   ├── calibration/
│   └── aruco/
│
├── reconstruction/
│   ├── sfm/
│   ├── dense/
│   └── mesh/
│
├── landmarks/
│
├── metric/
│   ├── registration.py
│   ├── scale.py
│   └── validation.py
│
├── depth/
│   ├── depth_map.py
│   └── reference_plane.py
│
├── measurements/
│
├── visualization/
│
└── README.md
```

---

# 26. Tiêu chí để một model được xem là metric

Không nên chỉ dựa vào việc:

```text
"Mesh nhìn đúng."
```

Một model nên đáp ứng đồng thời:

### A. Metric scale

Marker 30.00 mm được tái tạo gần 30.00 mm.

### B. Reprojection

Sai số pixel thấp.

### C. Geometric consistency

Các marker không bị biến dạng bất hợp lý.

### D. Landmark accuracy

Các landmark 3D có sai số chấp nhận được.

### E. Anthropometric agreement

Các phép đo 3D phù hợp với phương pháp tham chiếu.

---

# 27. Điểm cần tránh

## Không nên:

```text
MediaPipe Z × một hệ số = mm
```

mà không có validation.

## Không nên:

```text
Monocular depth AI
      ↓
một marker
      ↓
global scale
```

rồi kết luận rằng toàn bộ depth đã chính xác.

## Không nên:

- dùng marker có kích thước không được kiểm tra;
- bỏ qua camera distortion;
- để autofocus/exposure thay đổi mạnh;
- trộn nhiều camera calibration;
- dùng biểu cảm khác nhau giữa các frame;
- đánh giá độ chính xác chỉ bằng mắt.

---

# 28. Pipeline "chuẩn" đề xuất cho nghiên cứu

Pipeline mục tiêu:

```text
                MULTI-VIEW RGB VIDEO
                         │
                         ▼
                CAMERA CALIBRATION
                         │
                         ▼
                   ARUCO TRACKING
                         │
                         ▼
                  CAMERA POSE / SCALE
                         │
                         ▼
                SfM + MVS RECONSTRUCTION
                         │
                         ▼
                     FACE MESH
                         │
                         ▼
              ARUCO-BASED METRIC REGISTRATION
                         │
                         ▼
                    XYZ IN MM
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        DEPTH MAP                LANDMARKS
              │                     │
              ▼                     ▼
      Reference-plane          3D anthropometry
           depth                    │
              │                     ▼
              └──────────────► VALIDATION
```

---

# 29. Mục tiêu cuối cùng

Kết quả nên xuất được ít nhất:

```text
face_mesh_metric.ply
face_mesh_metric.obj
face_depth_map.png
face_depth_map.csv
landmarks_3d.csv
measurements.csv
validation_report.json
```

Trong đó `landmarks_3d.csv` có thể có dạng:

```text
landmark,X_mm,Y_mm,Z_mm
Nasion,12.31,45.27,481.22
Pronasale,14.72,30.18,503.81
Subnasale,13.91,24.67,494.10
Labrale_superius,13.62,18.20,491.34
```

---

# 30. Phiên bản tối ưu cho project khuôn mặt giá rẻ

Đối với một hệ thống low-cost có khả năng triển khai trên smartphone/PC:

```text
SMARTPHONE RGB
      ↓
ARUCO + FACE LANDMARK
      ↓
MULTI-VIEW VIDEO
      ↓
COLMAP / MVS
      ↓
OPEN3D
      ↓
ARUCO METRIC REGISTRATION
      ↓
3D FACE (mm)
      ↓
DEPTH MAP
      ↓
CLINICAL LANDMARKS
      ↓
ANTHROPOMETRY / ASYMMETRY
```

### Nguyên tắc thiết kế

**ArUco = metric reference**

**SfM/MVS = geometric reconstruction**

**Face landmark model = anatomical correspondence**

**Open3D/Mesh processing = surface/depth computation**

**Validation = chứng minh độ chính xác**

Đây là cách phân chia vai trò rõ ràng nhất và tránh nhầm rằng ArUco hoặc MediaPipe tự mình có thể tạo ra "chiều sâu thực".
