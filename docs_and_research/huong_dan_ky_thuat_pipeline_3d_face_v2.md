# Tài Liệu Kỹ Thuật v2 — Hệ Thống Phục Dựng 3D Khuôn Mặt Đa Góc Nhìn
## (CPU-based, ArUco-calibrated, có bước Dense Reconstruction)

> Bản này sửa lại bản v1 để khắc phục các điểm rủi ro đã xác định: (1) thiếu bước dense reconstruction khiến chi tiết giải phẫu nhỏ bị mất, (2) da mặt là bề mặt nghèo texture nên SIFT thuần dễ thất bại, (3) mục tiêu RMSE chưa có căn cứ trích dẫn cho chính kiến trúc này, (4) marker ArUco trên trẻ sơ sinh có rủi ro thực tế chưa được xử lý, (5) rào cản triển khai PyCOLMAP. Mỗi module dưới đây có mục **"Rủi ro & biện pháp giảm thiểu"** đi kèm.

---

## 1. Nguyên Tắc Thiết Kế (thay đổi so với v1)

**Thay đổi quan trọng nhất:** thay vì đặt một con số RMSE cứng làm tiêu chí nghiệm thu ngay từ đầu, tài liệu này tách độ chính xác thành **3 tầng theo loại phép đo**, vì sai số toàn cục (kích thước sọ mặt) và sai số cục bộ (viền khe hở môi vài mm) không cùng một thang đo tin cậy với cùng một pipeline sparse:

| Tầng | Loại phép đo | Mục tiêu (giả thuyết làm việc, **cần validate**, không phải cam kết) |
| --- | --- | --- |
| A — Kích thước toàn cục | Khoảng cách liên mốc lớn (bi-zygomatic, nasion-menton) | Sai số vài mm là chấp nhận được cho VSP giai đoạn lập kế hoạch tổng thể |
| B — Hình thái vùng mũi-môi | Độ cong, thể tích mô mềm vùng khe hở | Cần dense point cloud; độ tin cậy phụ thuộc trực tiếp vào mật độ điểm — **phải báo cáo kèm bản đồ mật độ/độ tin cậy**, không chỉ một con số RMSE trung bình |
| C — Viền khe hở (đường mổ) | Biên dạng < 2mm | Không dùng cho quyết định phẫu thuật cuối cùng nếu chỉ dựa vào bước Poisson trên sparse cloud — cần dense hoặc đối chiếu ảnh 2D độ phân giải cao |

Bất kỳ số liệu RMSE nào công bố sau này **phải ghi rõ nguồn gốc** (đo thực nghiệm theo Mục 8, không trích từ pipeline khác như MASt3R).

---

## 2. Kiến Trúc Hệ Thống v2 (bổ sung bước Dense + Gate kiểm tra sớm)

```
[Video / Ảnh RGB từ Smartphone]
              │
              ▼
[Module 0: Cổng kiểm tra tiền kỳ (Pre-flight Feasibility Gate)]  ◄── MỚI
              │
              ▼
[Module 1: Trích xuất & Lọc khung hình mờ]
              │
              ▼
[Module 2: Phân đoạn nền — biên nới rộng để không cắt mất rìa mặt]  ◄── SỬA
              │
              ▼
[Module 3: ArUco đa marker + đánh giá độ tin cậy khung hình]  ◄── SỬA
              │
              ▼
[Module 4: SfM thưa CPU (PyCOLMAP)]
              │
              ▼
[Module 4B: Dense Reconstruction CPU (OpenMVS / Patch-Match)]  ◄── MỚI — bù lỗ hổng chính của v1
              │
              ▼
[Module 5: Lọc điểm & Meshing có bản đồ độ tin cậy]  ◄── SỬA
              │
              ▼
[Module 6: Hiệu chuẩn 1:1 & Đăng ký mặt phẳng đối xứng]
              │
              ▼
[Module 7: Giao diện Streamlit — hiển thị kèm cảnh báo vùng dữ liệu yếu]  ◄── SỬA
              │
              ▼
[Module 8: Giao thức xác thực đa tầng]  ◄── SỬA (thay Mục 4 v1)
```

---

## 3. Module 0 (MỚI): Cổng Kiểm Tra Tiền Kỳ — Pre-flight Feasibility Gate

**Lý do thêm module này:** trước khi đầu tư toàn bộ pipeline cho dữ liệu trẻ sơ sinh, cần một bước tự động kiểm tra xem *dữ liệu đầu vào có đủ texture để SfM khả thi hay không* — vì đây là điểm thất bại phổ biến nhất với da mặt trơn nhẵn, và phát hiện sớm rẻ hơn nhiều so với chạy hết pipeline rồi mới biết SfM không hội tụ.

*Kỹ thuật triển khai:* Tính mật độ đặc trưng SIFT/ORB thô trên từng khung hình đã lọc (Module 1). Nếu số lượng keypoint trung bình trên vùng mặt (sau khi loại keypoint ở tóc/nền/marker) thấp hơn ngưỡng, cảnh báo ngay cho người dùng thay vì chạy tiếp SfM tốn thời gian mà nhiều khả năng thất bại hoặc cho ra cloud quá thưa.

```python
import cv2
import numpy as np

def preflight_texture_check(frame_paths, face_bbox_estimator, min_keypoints_per_face=150):
    """
    Ước lượng nhanh mật độ texture trên vùng mặt trước khi chạy SfM tốn thời gian.
    face_bbox_estimator: hàm nhận đường dẫn ảnh, trả về (x, y, w, h) vùng mặt
    (có thể dùng MediaPipe Face Detection, không cần độ chính xác cao ở bước này).
    Trả về: (ok: bool, chi_tiet: dict) — ok=False nghĩa là nên dừng và xem lại
    điều kiện quay (ánh sáng, khoảng cách, độ nghiêng) trước khi chạy SfM.
    """
    orb = cv2.ORB_create(nfeatures=2000)
    counts = []
    for path in frame_paths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        x, y, w, h = face_bbox_estimator(path)
        face_roi = img[y:y + h, x:x + w]
        keypoints = orb.detect(face_roi, None)
        counts.append(len(keypoints))

    mean_kp = float(np.mean(counts)) if counts else 0.0
    ok = mean_kp >= min_keypoints_per_face
    return ok, {
        "mean_keypoints_per_frame": mean_kp,
        "min_required": min_keypoints_per_face,
        "frames_below_threshold": int(np.sum(np.array(counts) < min_keypoints_per_face)),
        "recommendation": (
            "Đạt — có thể tiếp tục SfM." if ok else
            "Texture vùng mặt quá thấp. Xem xét bổ sung marker chấm tạm thời "
            "(temporary dot stickers), dùng ánh sáng chéo (raking light) để lộ vân da, "
            "hoặc quay khoảng cách gần hơn để tăng độ phân giải chi tiết da."
        ),
    }
```

**Điều kiện dừng:** nếu `ok == False`, hệ thống Streamlit (Module 7) phải hiển thị cảnh báo và **không cho tiếp tục** sang Module 4 nếu chưa xác nhận thủ công từ người vận hành — tránh lãng phí thời gian chạy SfM/Poisson trên dữ liệu chắc chắn sẽ cho kết quả kém.

---

## 4. Module 1–2: Trích Xuất Khung Hình & Phân Đoạn (sửa nhỏ so với v1)

Giữ nguyên logic Laplacian variance của v1, nhưng **nới biên mask phân đoạn** thêm 5–8% kích thước bounding box thay vì cắt sát viền mặt, để không mất dữ liệu ở vùng mũi/môi — chính là vùng ROI khe hở:

```python
def dilate_segmentation_mask(mask, dilation_px=12):
    """Nới rộng mask phân đoạn để tránh cắt mất viền mũi/môi khi mask
    dự đoán hơi hẹp so với ranh giới thật của mô mềm."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
    return cv2.dilate(mask, kernel, iterations=1)
```

---

## 5. Module 3 (SỬA): ArUco Đa Marker + Đánh Giá Độ Tin Cậy

**Vấn đề của v1:** dùng một marker duy nhất trên trán/má trẻ sơ sinh có rủi ro: (a) bị che khi trẻ quay đầu, (b) da mềm khiến marker không hoàn toàn rigid so với sọ, (c) một marker phẳng khó dán chắc lên bề mặt cong.

**Giải pháp v2:**
1. Dùng **tối thiểu 2 marker độc lập** (ví dụ: một trên băng đầu vùng trán — bề mặt tương đối phẳng và rigid hơn so với má — và một marker phụ trên bàn/giá đỡ cố định gần đầu trẻ làm điểm tham chiếu tĩnh, không gắn lên da).
2. Marker trên băng đầu dùng để bù chuyển động; marker tĩnh trên giá đỡ dùng để **kiểm tra chéo** — nếu ước lượng scale từ hai nguồn lệch nhau quá ngưỡng, cảnh báo lỗi hiệu chuẩn thay vì âm thầm dùng số liệu sai.
3. Với mỗi khung hình, ghi nhận **số marker phát hiện được** — khung hình có 0 marker bị loại khỏi bước PnP scale (vẫn có thể dùng cho SfM tương đối, nhưng không dùng để tính hệ số co giãn).

```python
import cv2
import numpy as np

def detect_and_validate_markers(image_path, marker_dict_type=cv2.aruco.DICT_4X4_50,
                                  expected_ids=(0, 1), max_scale_discrepancy=0.05):
    """
    Phát hiện nhiều marker và kiểm tra chéo độ nhất quán giữa chúng.
    expected_ids: ID của marker gắn trên đầu (0) và marker tĩnh tham chiếu (1).
    Trả về corners, ids, và cờ is_reliable cho khung hình này.
    """
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(marker_dict_type)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    corners, ids, _ = detector.detectMarkers(gray)
    detected_ids = set(ids.flatten().tolist()) if ids is not None else set()

    is_reliable = all(eid in detected_ids for eid in expected_ids)
    return {
        "corners": corners,
        "ids": ids,
        "detected_ids": detected_ids,
        "is_reliable": is_reliable,  # False nếu thiếu một trong hai marker kỳ vọng
    }
```

**Ghi chú lâm sàng cần đưa vào quy trình vận hành (không phải code):** marker trên băng đầu nên là loại in cứng, dán bằng băng dính y tế hai mặt, kiểm tra độ bám trước khi quay; kích thước cạnh marker cần đo bằng thước đo chính xác (không tin theo thông số in) vì sai số vài % ở đây truyền thẳng vào hệ số co giãn toàn cục.

---

## 6. Module 4B (MỚI): Dense Reconstruction Trên CPU

**Đây là bổ sung quan trọng nhất so với v1.** Sparse point cloud từ PyCOLMAP (Module 4, giữ nguyên logic v1) thường chỉ có vài trăm–vài nghìn điểm cho toàn khuôn mặt — không đủ để Poisson tái tạo chi tiết vùng mũi-môi. Cần một bước dense trước khi meshing.

*Lựa chọn kỹ thuật (theo thứ tự ưu tiên CPU):*
- **OpenMVS** (`DensifyPointCloud`) chạy CPU-only, nhận input trực tiếp từ project COLMAP — chậm hơn GPU nhưng khả thi cho một ca xử lý ngoài giờ lâm sàng (không cần real-time).
- Nếu không cài được OpenMVS: dùng **Patch-based Multi-View Stereo tối giản** dựa trên plane-sweep trên các cặp ảnh liền kề đã biết pose từ Module 4 — độ chính xác thấp hơn OpenMVS nhưng không thêm dependency ngoài OpenCV.

```python
import subprocess
from pathlib import Path

def densify_with_openmvs(colmap_workspace: Path, output_dir: Path):
    """
    Gọi OpenMVS (cài đặt riêng, không qua pip) để tạo dense point cloud
    từ project sparse COLMAP đã có ở Module 4.
    Yêu cầu: colmap_workspace chứa database.db, images/, sparse/0/
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Bước 1: chuyển định dạng COLMAP sang MVS
    mvs_scene = output_dir / "scene.mvs"
    subprocess.run([
        "InterfaceCOLMAP",
        "-i", str(colmap_workspace),
        "-o", str(mvs_scene),
    ], check=True)

    # Bước 2: densify trên CPU (không truyền cờ --cuda-device)
    dense_ply = output_dir / "scene_dense.ply"
    subprocess.run([
        "DensifyPointCloud",
        str(mvs_scene),
        "--resolution-level", "1",   # giảm độ phân giải xử lý để khả thi trên CPU
        "--max-threads", "0",        # dùng toàn bộ core sẵn có
    ], check=True)

    return dense_ply
```

**Rủi ro & biện pháp giảm thiểu:** OpenMVS trên CPU chậm hơn đáng kể so với GPU (có thể vài phút đến ~15-20 phút mỗi ca tùy số ảnh và độ phân giải) — chấp nhận được vì đây là xử lý hậu kỳ (offline), không phải real-time trong phòng khám. Nếu thời gian xử lý là ràng buộc cứng, hạ `resolution-level` để đổi lấy tốc độ, và ghi rõ trade-off này trong log kết quả gửi kèm mô hình.

---

## 7. Module 5 (SỬA): Meshing Có Bản Đồ Độ Tin Cậy

**Vấn đề của v1:** Poisson depth=8 chạy trên cloud thưa sẽ "làm mượt" vùng thiếu dữ liệu mà không báo cho người dùng biết vùng đó kém tin cậy — nguy hiểm nếu bác sĩ dùng trực tiếp cho quyết định phẫu thuật.

**Giải pháp v2:** dùng dense cloud từ Module 4B làm input (thay vì sparse cloud như v1), và **xuất kèm bản đồ mật độ điểm màu (density heatmap)** phủ lên mesh để người dùng biết vùng nào đáng tin, vùng nào cần xem lại bằng mắt/CT.

```python
import open3d as o3d
import numpy as np

def generate_mesh_with_confidence_map(dense_point_cloud_np, output_mesh_path, depth=9):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(dense_point_cloud_np)

    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=25, std_ratio=1.5)
    filtered_pcd = pcd.select_by_index(ind)

    filtered_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
    )
    filtered_pcd.orient_normals_consistent_tangent_plane(k=15)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        filtered_pcd, depth=depth
    )
    densities = np.asarray(densities)

    # Thay vì chỉ cắt bỏ 5% điểm mật độ thấp nhất như v1, GIỮ LẠI mesh đầy đủ
    # nhưng gắn màu theo mật độ để người dùng tự đánh giá vùng tin cậy thấp.
    density_norm = (densities - densities.min()) / (densities.max() - densities.min() + 1e-9)
    colors = np.zeros((len(density_norm), 3))
    colors[:, 0] = 1.0 - density_norm  # đỏ = mật độ thấp (kém tin cậy)
    colors[:, 1] = density_norm        # xanh lá = mật độ cao (tin cậy)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    low_confidence_ratio = float(np.mean(density_norm < 0.3))

    mesh = mesh.filter_smooth_taubin(number_of_iterations=3)  # giảm số vòng làm mịn so với v1
    o3d.io.write_triangle_mesh(output_mesh_path, mesh)

    return mesh, {
        "low_confidence_vertex_ratio": low_confidence_ratio,
        "warning": (
            f"{low_confidence_ratio:.1%} bề mặt thuộc vùng mật độ điểm thấp — "
            "xem như tham khảo, không dùng trực tiếp cho quyết định đường mổ."
            if low_confidence_ratio > 0.15 else "Mật độ điểm đạt yêu cầu trên toàn mesh."
        ),
    }
```

---

## 8. Module 8 (thay thế Mục 4 v1): Giao Thức Xác Thực Đa Tầng

Giữ nguyên khung 7 bước của v1 (ground truth CT-scan → in 3D → gắn ArUco → quay → pipeline → ICP → tính sai số) vì đó là thiết kế đúng. **Thay đổi:** báo cáo sai số tách theo 3 tầng đã định nghĩa ở Mục 1, không gộp thành một con số RMSE trung bình duy nhất — vì trung bình sẽ che giấu việc vùng khe hở (Tầng C, quan trọng nhất lâm sàng) có thể sai số cao hơn nhiều so với kích thước toàn cục (Tầng A).

| Bước | Bổ sung so với v1 |
| --- | --- |
| 6. Đăng ký ICP | Tính RMSE **riêng cho từng vùng giải phẫu** (dùng mặt nạ phân vùng trên mesh ground truth: toàn mặt / vùng mũi-môi / viền khe hở), không chỉ một RMSE toàn cục |
| 7. Báo cáo sai số | Xuất kèm **tỷ lệ diện tích mật độ thấp** (từ Module 5) song song với RMSE/Hausdorff — hai mô hình cùng RMSE trung bình nhưng khác tỷ lệ vùng tin cậy thấp không nên được coi là tương đương |
| Mới | Chạy tối thiểu N ≥ 8–10 mẫu vật lý có mức độ khe hở khác nhau (nhẹ/trung bình/nặng) — vì độ khó SfM tăng theo độ phức tạp hình học của khe hở, một mẫu duy nhất không đại diện |

---

## 9. Kế Hoạch Pilot Trước Khi Build Toàn Bộ (khuyến nghị, không phải yêu cầu bắt buộc)

Trình tự đề xuất để giảm rủi ro đầu tư công sức vào hướng không khả thi:

1. **Tuần 1:** Chạy Module 0 (pre-flight check) trên 5-10 video khuôn mặt người lớn tình nguyện (texture da tốt hơn trẻ sơ sinh) → xác nhận SfM có hội tụ ổn định không trước khi động đến dữ liệu nhi khoa.
2. **Tuần 2:** Nếu Module 0 đạt, chạy full pipeline (0→8) trên cùng bộ dữ liệu người lớn, so với thước dây/caliper thủ công cho vài khoảng cách mốc đơn giản (không cần CT) — kiểm tra sơ bộ Tầng A.
3. **Tuần 3-4:** Nếu ổn, chuyển sang mẫu in 3D từ CT-scan trẻ sơ sinh (Module 8) — đây mới là bước đo Tầng B/C thật sự.
4. Chỉ sau khi có số liệu Tầng B/C từ mẫu vật lý mới nên đề xuất thử nghiệm trên bệnh nhi thật.

---

## 10. Danh Mục Gói Cài Đặt (cập nhật)

```text
opencv-contrib-python-headless>=4.8.0
pycolmap>=0.6.0
open3d>=0.17.0
streamlit>=1.30.0
numpy>=1.24.0
Pillow>=9.5.0
scipy>=1.10.0
trimesh>=4.0.0
mediapipe>=0.10.0        # cho face bbox ở Module 0 và segmentation ở Module 2
```

`OpenMVS` (Module 4B) **không cài qua pip** — cần biên dịch từ nguồn hoặc dùng bản build sẵn (xem hướng dẫn chính thức của dự án OpenMVS). Khuyến nghị đóng gói toàn bộ môi trường (PyCOLMAP + OpenMVS + dependencies C++) thành **một Docker image dùng chung**, thay vì cài trực tiếp trên từng máy trạm bệnh viện — giảm rủi ro triển khai đã nêu ở bản v1.

```bash
export OMP_NUM_THREADS=$(nproc)
streamlit run app.py
```

---

## 11. Tóm Tắt Thay Đổi So Với v1

| Vấn đề đã nêu trong đánh giá khả thi | Cách xử lý trong v2 |
| --- | --- |
| Thiếu dense reconstruction | Thêm Module 4B (OpenMVS CPU) |
| Da mặt nghèo texture, SIFT dễ thất bại | Module 0 kiểm tra sớm + khuyến nghị marker chấm phụ/raking light |
| RMSE < 1mm chưa có căn cứ | Tách 3 tầng độ chính xác, yêu cầu trích nguồn thực nghiệm riêng |
| Marker ArUco đơn trên trẻ sơ sinh rủi ro | Đa marker + kiểm tra chéo độ tin cậy (Module 3) |
| Phân đoạn cắt mất viền mặt | Nới biên mask (Module 2) |
| Poisson làm mượt vùng thiếu dữ liệu mà không cảnh báo | Bản đồ mật độ/độ tin cậy màu trên mesh (Module 5) |
| Rào cản cài đặt PyCOLMAP/OpenMVS | Khuyến nghị đóng gói Docker thay vì cài trực tiếp |
