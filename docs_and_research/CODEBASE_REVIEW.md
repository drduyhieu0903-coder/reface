# Codebase Review — ArUco 3D Craniofacial VSP Studio

> Ngày review: 2026-11-06 · Phạm vi: toàn bộ mã nguồn trong `D:\Temp\Code\aruco` (trừ `.venv`, model `.onnx`/`.task`, file zip)
> Phương pháp: đọc mã tĩnh, so sánh (diff) giữa các bản, tìm kiếm mẫu mã rủi ro. **Không chạy test** trong lần review này.

---

## 1. Tổng quan kiến trúc

### 1.1 Mục đích
Ứng dụng Streamlit dựng mô hình 3D khuôn mặt **tỉ lệ 1:1** từ video điện thoại, dùng thẻ **ArUco** dán trên trán/má làm thước đo vật lý. Kết quả phục vụ lập kế hoạch phẫu thuật ảo (VSP): đo nhân trắc (cephalometrics), phân tích bất đối xứng, khe hở môi, in 3D máng NAM.

### 1.2 Bố cục thư mục

| Thư mục / file | Vai trò |
|---|---|
| `app.py` (gốc) | Entry point: `chdir` vào `aruco_face_3d_cpu` rồi `exec` file `app.py` của bản CPU |
| `aruco_face_3d_cpu/` | **Bản chính** (tiếng Việt, CPU) |
| `aruco_face_3d_gpu/` | Bản sao của bản CPU + thêm dense GPU (COLMAP CUDA), `app_vi.py` |
| `aruco_face_3d_en/` | Bản sao của bản CPU, chuỗi giao diện đã dịch sang tiếng Anh, thêm module iPhone RGB-D/LiDAR |
| `asymmetry/` | App phân tích bất đối xứng độc lập; có 4 bản sao song song: `modules/`, `update/`, `ui_update/`, `heatmap_fix/` |
| `original_aruco/` | Prototype ban đầu + đề cương nghiên cứu |
| `tests/` (gốc), `aruco_face_3d_*/tests/` | Test (pytest + script in ra màn hình) |
| `tools/`, `scripts/` | Script build/đóng gói và **script vá mã nguồn bằng thay thế chuỗi** |
| `*.bat`, `Launch_Menu.bat` | Launcher cho Windows |

Quy mô: khoảng **170.000 dòng Python** (không tính `.venv`). Nhưng phần lớn là bản sao: ba bản cpu/gpu/en giống nhau gần như toàn bộ.

### 1.3 Luồng xử lý chính (`aruco_face_3d_cpu/pipeline/`)

```
Video ─► module0 preflight ─► module1 trích khung + lọc biểu cảm (1b)
      ─► module2 phân vùng mặt (BiSeNet ONNX)
      ─► module3 phát hiện ArUco ─► 3b hiệu chuẩn camera / 3c xoá marker
      ─► module4 SfM (pycolmap) ─► 4b dense ─► 4c texture ─► 4d atlas khe hở môi
      ─► module5 tạo lưới ─► 5b đặc khối để in 3D
      ─► module6 hiệu chuẩn tỉ lệ ─► 6b cephalometrics ─► 6c bất đối xứng
      ─► module7 trợ lý Gemini ─► module8 kiểm định đo lường / độ lặp lại
```

Giao diện nằm gần như toàn bộ trong [app.py](../aruco_face_3d_cpu/app.py) (6.967 dòng, 12 hàm, 284 lần truy cập `st.session_state`) và [app_3d.py](../aruco_face_3d_cpu/app_3d.py) (8.000 dòng).

**Điểm tựa của toàn bộ hệ thống là kích thước vật lý của marker.** Mọi giá trị đo mm đều phụ thuộc vào việc gán đúng 15 mm hay 30 mm cho từng marker. Vì vậy các phát hiện về marker ở mục 2.1 được xếp ưu tiên cao nhất.

---

## 2. Các phát hiện

Thang mức độ: 🔴 Critical (sai kết quả, crash, lộ dữ liệu) · 🟠 High · 🟡 Medium · 🟢 Low (xem Phụ lục)

### 2.1 Tính đúng đắn (correctness)

#### 🔴 C1. Registry gán sai kích thước cho marker in sẵn → sai tỉ lệ gấp 2 lần
- **Vị trí:** [registry.py:53-64](../aruco_face_3d_cpu/pipeline/markers/registry.py:53) và [generate_markers.py:64-65](../aruco_face_3d_cpu/generate_markers.py:64)
- **Mô tả:** `generate_markers.py` in `DICT_4X4_50` id 1 và id 2 ở cỡ **15 mm** (`marker_4x4_id1_15mm_cheek.png`, `marker_4x4_id2_15mm_cheek.png`), nhưng registry khai báo hai id này là **30 mm** (`headband_left/right`).
- **Tình huống lỗi:** Người dùng in bộ marker 4x4 có sẵn trong `printable_markers/` và dán lên má. Pipeline coi marker 15 mm là 30 mm, nên mọi số đo mm trên mô hình sai **×2** mà không có cảnh báo nào.
- **Đề xuất:** Lấy một nguồn sự thật duy nhất: sinh file PNG/PDF **từ chính registry**, không hard-code kích thước trong `generate_markers.py`. Thêm test đối chiếu tên file `*_15mm_*` / `*_30mm_*` với `resolve_marker_size_mm`.

#### 🔴 C2. Marker chưa đăng ký lặng lẽ được coi là 30 mm
- **Vị trí:** [module3_aruco.py:293](../aruco_face_3d_cpu/pipeline/module3_aruco.py:293), cùng các dòng 331 và 390; [registry.py:114-129](../aruco_face_3d_cpu/pipeline/markers/registry.py:114)
- **Mô tả:** `resolve_marker_size_mm` trả về cờ `is_from_registry`, nhưng nơi gọi bỏ qua cờ này (`nom_size, _ = ...`). Marker `DICT_ARUCO_MIP_36h12` id 243 (15 mm, có trong `printable_markers/`) **không có** trong registry nên bị gán mặc định 30 mm. Các id 5–7 của tờ PDF A4 `DICT_6X6_250` cũng không được đăng ký.
- **Tình huống lỗi:** Dùng marker MIP 36h12 dán má sẽ cho tỉ lệ sai ×2.
- **Đề xuất:** Marker không có trong registry thì **loại bỏ** khỏi bước tính tỉ lệ (hoặc dừng pipeline với thông báo rõ), không dùng fallback. Bổ sung đủ các marker đang được phát hành.

#### 🔴 C3. Import registry thất bại → mọi marker thành 30 mm
- **Vị trí:** [module3_aruco.py:53-58](../aruco_face_3d_cpu/pipeline/module3_aruco.py:53)
- **Mô tả:** Khối `except Exception:` thay registry bằng hàm giả luôn trả về `fallback_size_mm` (30 mm). Chỉ cần một lỗi import bất kỳ (sai `sys.path` hoặc lỗi cú pháp trong `domain/models.py`) là toàn bộ marker 15 mm bị đo sai, và người dùng không thấy lỗi gì.
- **Đề xuất:** Bỏ fallback. Lỗi import registry phải làm app dừng ngay (fail fast).

#### 🟠 H1. Hai nguồn sự thật mâu thuẫn để xác định 15/30 mm
- **Vị trí:** [module3b_camera_calibration.py:788-792](../aruco_face_3d_cpu/pipeline/module3b_camera_calibration.py:788), [module3b_camera_calibration.py:600-603](../aruco_face_3d_cpu/pipeline/module3b_camera_calibration.py:600)
- **Mô tả:** Docstring của registry ghi rõ *"Không dùng vị trí Y hoặc kích thước pixel để đoán kích thước"* (P0-04). Thế nhưng module 3b vẫn đoán theo pixel (`max_px_side >= 0.72 * max_global_spx`, `side_px > 250`). Marker 30 mm ở xa camera có thể bị coi là 15 mm, và ngược lại.
- **Đề xuất:** Mọi module đều phải tra registry theo `(dictionary, id)`. Kích thước đo bằng pixel chỉ dùng để **kiểm tra chéo** và phát cảnh báo.

#### 🟠 H2. Nuốt lỗi hàng loạt che giấu kết quả sai
- **Vị trí:** toàn bộ bản CPU có **336** khối `except Exception`, trong đó **146** khối chỉ có `pass`. Ví dụ [app.py:34-63](../aruco_face_3d_cpu/app.py:34) và [app.py:73-79](../aruco_face_3d_cpu/app.py:73).
- **Mô tả:** Với phần mềm đo lường lâm sàng, kiểu "chạy được nhưng sai" nguy hiểm hơn crash. Các lỗi như C3 hiện không thể phát hiện.
- **Đề xuất:** Rà theo thứ tự ưu tiên: pipeline đo lường (module3, 6, 8) trước, rồi đến UI. Bắt exception cụ thể, có `logging`, và hiển thị cảnh báo trên UI khi bước đo bị bỏ qua.

### 2.2 Bảo mật và quyền riêng tư dữ liệu bệnh nhân

#### 🔴 S1. Ảnh khuôn mặt bệnh nhân gửi lên Gemini mà không có bước đồng ý
- **Vị trí:** [module7_ai_assistant.py:438-441](../aruco_face_3d_cpu/pipeline/module7_ai_assistant.py:438), [module7_ai_assistant.py:277-278](../aruco_face_3d_cpu/pipeline/module7_ai_assistant.py:277)
- **Mô tả:** Ảnh khuôn mặt (dữ liệu sinh trắc học/y tế) kèm số đo lâm sàng được gửi tới Google Gemini. Không tìm thấy bước xin đồng ý, ẩn danh hoá hay cảnh báo nào trong UI. Prompt còn yêu cầu AI **đề xuất kỹ thuật phẫu thuật** (Millard/Fisher/Mohler) nhưng không kèm disclaimer "chỉ mang tính tham khảo".
- **Đề xuất:** Thêm checkbox đồng ý trước khi gửi, mặc định chỉ gửi số đo (không gửi ảnh), và hiển thị disclaimer cố định trên mọi kết quả AI.

#### 🟠 S2. Server lắng nghe trên mạng LAN, tắt XSRF và CORS
- **Vị trí:** [.streamlit/config.toml:3-4](../.streamlit/config.toml:3) (bản CPU giống hệt)
- **Mô tả:** `enableXsrfProtection = false` và `enableCORS = false`, trong khi không đặt `server.address`, nên Streamlit mặc định bind `0.0.0.0`. Bất kỳ máy nào cùng mạng Wi-Fi phòng khám đều mở được app và tải dữ liệu bệnh nhân.
- **Đề xuất:** Đặt `server.address = "localhost"` và bật lại XSRF. Nếu cần truy cập qua LAN thì phải có xác thực.

#### 🟠 S3. Video bệnh nhân bị bỏ lại trong thư mục tạm
- **Vị trí:** [app.py:137](../aruco_face_3d_cpu/app.py:137), [app.py:2402](../aruco_face_3d_cpu/app.py:2402), [app.py:2580](../aruco_face_3d_cpu/app.py:2580)
- **Mô tả:** Dùng `mkdtemp()` và `cached_<tên file>` trong `%TEMP%` nhưng không có `rmtree` nào trong `app.py`. Mỗi lần chạy để lại một bản video (tối đa 4 GB) cùng khung hình khuôn mặt. Hệ quả là rò rỉ dữ liệu y tế và đầy ổ đĩa.
- **Đề xuất:** Dùng `TemporaryDirectory()` làm context manager, hoặc dọn dẹp khi kết thúc phiên. Thêm nút "Xoá dữ liệu phiên".

### 2.3 Kiến trúc và trùng lặp

#### 🟠 A1. Ba bản app là bản sao thủ công của nhau
- **Bằng chứng:** `module4_sfm.py` (3.188 dòng), `module3_aruco.py` (1.406 dòng) và `module6_calibration.py` giống hệt nhau byte-by-byte ở cả 3 bản. Bản `en` chỉ khác ở chuỗi đã dịch (ví dụ `asymmetry_engine/geometry.py` lệch 268 dòng, toàn là text). Bản `gpu/app.py` lệch 301 dòng so với CPU.
- **Hệ quả:** Mọi bản sửa lỗi phải làm 3 lần. Repo đã phải viết hẳn các script vá như [tools/update_kwargs.py](../tools/update_kwargs.py) để thay chuỗi đồng loạt trong 3 bản. Lỗi C1–C3 hiện tồn tại ở cả 3 nơi.
- **Đề xuất:** Gom về **một package lõi** `aruco_face_3d/`. Phần khác biệt GPU đưa vào tham số `backend="cpu"|"gpu"` (đã có sẵn `pipeline/dense/backend.py` làm điểm nối). Ngôn ngữ xử lý bằng file dịch (`i18n/vi.json`, `en.json`) thay vì nhân bản code.

#### 🟠 A2. Không có quản lý phiên bản (git)
- **Bằng chứng:** Thư mục không phải git repo. Lịch sử thay đổi đang được lưu bằng các thư mục sao chép (`asymmetry/update`, `ui_update`, `heatmap_fix`, mỗi thư mục có `viewer.py` khoảng 1.400 dòng), file zip 28 MB và [tools/create_backup.py](../tools/create_backup.py).
- **Đề xuất:** `git init` ngay, commit trạng thái hiện tại, và dùng branch thay cho thư mục sao chép. `.gitignore` đã viết sẵn khá tốt.

#### 🟡 A3. File UI khổng lồ, gần như không có hàm
- **Vị trí:** [app.py](../aruco_face_3d_cpu/app.py) có 6.967 dòng nhưng chỉ 12 hàm; [app_3d.py](../aruco_face_3d_cpu/app_3d.py) có 8.000 dòng.
- **Hệ quả:** Không thể unit test logic UI. Trạng thái nằm rải rác trong 284 lần truy cập `st.session_state`.
- **Đề xuất:** Tách mỗi tab thành một module `ui/tab_*.py`, mỗi module có một hàm `render(state)`. Mọi tính toán chuyển xuống `pipeline/`.

#### 🟡 A4. `importlib.reload` chạy lại trên mỗi lần rerun của Streamlit
- **Vị trí:** [app.py:68-77](../aruco_face_3d_cpu/app.py:68), cùng các dòng 168, 190, 253, 265 và 2644
- **Mô tả:** Mỗi lần người dùng bấm một widget, Streamlit chạy lại script và nạp lại các module nặng (`module4_sfm` 3.188 dòng, `app_3d` 8.000 dòng). Điều này làm chậm UI. Ngoài ra, nạp lại module khiến class bị định nghĩa lại, nên `isinstance` có thể sai với object cũ trong `session_state`. Đây là mẹo tiện cho lúc phát triển nhưng bị để lại trong bản phát hành.
- **Đề xuất:** Xoá các lệnh reload. Streamlit đã có cơ chế tự reload khi file thay đổi trong lúc dev.

#### 🟡 A5. Entry point gốc dùng `exec` và `chdir`
- **Vị trí:** [app.py (gốc)](../app.py)
- **Mô tả:** Lệnh `os.chdir` làm mọi đường dẫn tương đối phụ thuộc vào cách khởi động, còn `exec` khiến traceback và debugger khó theo dõi.
- **Đề xuất:** Sau khi gom package (A1), dùng `streamlit run -m aruco_face_3d.app` hoặc một file entry duy nhất import hàm `main()`.

### 2.4 Phụ thuộc và đóng gói

#### 🟡 D1. Cài đồng thời `opencv-python-headless` và `opencv-contrib-python`
- **Vị trí:** [requirements.txt:1-2](../requirements.txt:1)
- **Mô tả:** Hai gói này cùng ghi vào module `cv2`, nên gói nào cài sau sẽ ghi đè gói kia. Nếu bản headless thắng thì mất `cv2.aruco` của contrib (tuỳ phiên bản) và mất GUI. Đây là lỗi kinh điển của OpenCV.
- **Đề xuất:** Chỉ giữ `opencv-contrib-python-headless`.

#### 🟡 D2. Không ghim phiên bản (chỉ dùng `>=`)
- **Mô tả:** Các gói `pycolmap`, `open3d`, `mediapipe` và `streamlit` thường đổi API giữa các phiên bản. Chính đoạn monkey-patch `image_to_url` ở [app.py:34-63](../aruco_face_3d_cpu/app.py:34) tồn tại vì Streamlit đã đổi API.
- **Đề xuất:** Tạo file lock (`pip freeze > requirements.lock` hoặc dùng `uv`) từ `.venv` đang chạy ổn.

### 2.5 Kiểm thử

#### 🟠 T1. Không có test bảo vệ phần cốt lõi là tỉ lệ marker
- [test_v3_phase_a.py:85-100](../tests/test_v3_phase_a.py:85) chỉ kiểm tra `DICT_6X6_250`, không đối chiếu registry với các marker thực tế được phát hành, nên C1 và C2 lọt qua.
- **Đề xuất:** Viết test end-to-end: sinh ảnh tổng hợp có marker 15 mm và 30 mm ở khoảng cách đã biết, chạy module 3 và 6, rồi assert sai số tỉ lệ dưới 1%.

#### 🟡 T2. Bộ test không chạy được trên máy khác
- Đường dẫn cứng tới máy khác: [tests/test_recon.py:2](../tests/test_recon.py:2) (`d:\Desktop\ar uco\...`, `C:\Users\DELL\...`), [tests/check_mesh.py:1](../tests/check_mesh.py:1), [test_full_sweep_metric.py:21](../aruco_face_3d_cpu/tests/test_full_sweep_metric.py:21).
- Có 4 file trong `tests/` không chứa hàm `test_` nào (chỉ là script).
- Mỗi file tự viết `sys.path.insert` theo cách riêng, có file dùng đường dẫn tương đối theo thư mục đang đứng.
- **Đề xuất:** Thêm `conftest.py` với `pytest.mark.skipif` cho test cần video thật, chuyển các script sang `tools/`, và cài package ở chế độ editable (`pip install -e .`).

---

## 3. Top hành động ưu tiên

Xếp theo tác động so với công sức:

| # | Hành động | Giải quyết | Công sức |
|---|---|---|---|
| 1 | `git init` và commit trạng thái hiện tại | A2 | 10 phút |
| 2 | Sửa registry cho khớp với marker in sẵn, bỏ fallback 30 mm, fail-fast khi import lỗi | C1, C2, C3 | 1–2 giờ |
| 3 | Viết test đối chiếu registry ↔ marker phát hành, cộng test tỉ lệ tổng hợp | T1 | 2–4 giờ |
| 4 | `server.address = localhost`, bật XSRF | S2 | 5 phút |
| 5 | Thêm checkbox đồng ý và disclaimer cho Gemini, mặc định không gửi ảnh | S1 | 1 giờ |
| 6 | Dọn thư mục tạm cuối mỗi phiên | S3 | 1 giờ |
| 7 | Module 3b dùng registry thay cho heuristic pixel | H1 | 2–3 giờ |
| 8 | Sửa requirements: một gói OpenCV duy nhất, tạo file lock | D1, D2 | 30 phút |
| 9 | Gom cpu/gpu/en thành một package lõi, ngôn ngữ chuyển qua i18n | A1 | 2–4 ngày |
| 10 | Tách `app.py` theo tab, bỏ `importlib.reload` | A3, A4 | 2–3 ngày |

Nên làm bước 1 trước tiên, để mọi thay đổi sau đó có thể hoàn tác. Bước 2 cần áp dụng cho cả 3 bản cho đến khi bước 9 hoàn thành.

---

## Phụ lục — Phát hiện mức Low 🟢

| Vị trí | Vấn đề | Gợi ý |
|---|---|---|
| [1_Run_CPU_App.bat:8](../1_Run_CPU_App.bat:8) | `taskkill /f` mọi tiến trình đang chiếm cổng 8501, kể cả app không liên quan | Đổi sang cổng trống, hoặc chỉ kill nếu tiến trình đó là `streamlit` |
| [app.py:2402](../aruco_face_3d_cpu/app.py:2402), [app.py:2588](../aruco_face_3d_cpu/app.py:2588) | Ghép `uploaded_file.name` (do client gửi lên) thẳng vào đường dẫn | Dùng `Path(name).name` hoặc đặt tên ngẫu nhiên |
| [app.py:143](../aruco_face_3d_cpu/app.py:143) | `zipfile.extractall` không giới hạn dung lượng (zip bomb) | Kiểm tra tổng `file_size` trước khi giải nén |
| [module7_ai_assistant.py:161](../aruco_face_3d_cpu/pipeline/module7_ai_assistant.py:161) | Regex `\{.*\}` kiểu greedy để tách JSON khỏi phản hồi AI, dễ vỡ | Dùng `response_mime_type="application/json"` của Gemini |
| [requirements.txt](../requirements.txt) | `google-generativeai` là SDK cũ đã ngừng phát triển | Chuyển sang `google-genai` |
| [module7_ai_assistant.py:24](../aruco_face_3d_cpu/pipeline/module7_ai_assistant.py:24) | Nạp `.env` từ 4 vị trí, cái sau ghi đè cái trước, khó biết key thực sự lấy từ đâu | Chỉ dùng một vị trí `.env` |
| [module4b_dense.py:31](../aruco_face_3d_cpu/pipeline/module4b_dense.py:31) | Gọi `subprocess.run` tới OpenMVS mà không đặt `timeout` | Thêm `timeout` như bản GPU đã làm |
| `tools/*.py`, `scripts/*.py` | Có 6 script sửa trực tiếp `app.py`/`app_3d.py` bằng thay chuỗi, cùng đường dẫn cứng `d:\Desktop\ar uco` | Xoá sau khi có git (đã hết tác dụng) |
| `asymmetry/` | 4 bản `geometry.py`/`viewer.py` song song, không rõ bản nào đang dùng | Giữ một bản, các bản còn lại để trong lịch sử git |
| Thư mục gốc | File zip 28 MB và model `.onnx` bị nhân bản ở 3 nơi | Đưa ra khỏi mã nguồn; [tools/download_cpu_onnx_models.py](../tools/download_cpu_onnx_models.py) đã có sẵn |
