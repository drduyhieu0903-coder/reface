# 🩺 HƯỚNG DẪN SỬ DỤNG HỆ THỐNG PHỤC DỰNG 3D KHUÔN MẶT & THIẾT KẾ PHẪU THUẬT ẢO (VSP)
### ArUco Marker-Assisted 3D Craniofacial Reconstruction & Cleft VSP Studio
*Phiên bản: 2.0 (CPU & GPU Edition) — Định chuẩn Tỷ lệ Thực 1:1 mm*

---

## 📑 MỤC LỤC
1. [Giới Thiệu Tổng Quan Hệ Thống](#1-giới-thiệu-tổng-quan-hệ-thống)
2. [Yêu Cầu Phần Cứng & Môi Trường](#2-yêu-cầu-phần-cứng--môi-trường)
3. [Quy Trình Chuẩn Bị & Ghi Hình Tiền Phẫu (Clinical Protocol)](#3-quy-trình-chuẩn-bị--ghi-hình-tiền-phẫu-clinical-protocol)
   - [In và dán thẻ định vị ArUco](#a-in-và-dán-thẻ-định-vị-aruco)
   - [Kỹ thuật quay video bệnh nhân / bệnh nhi](#b-kỹ-thuật-quay-video-bệnh-nhân--bệnh-nhi)
4. [Hướng Dẫn Khởi Chạy Ứng Dụng](#4-hướng-dẫn-khởi-chạy-ứng-dụng)
5. [Hướng Dẫn Chi Tiết Từng Phân Hệ Giao Diện (Tab-by-Tab Guide)](#5-hướng-dẫn-chi-tiết-từng-phân-hệ-giao-diện-tab-by-tab-guide)
   - [Tab 1: Phục dựng (3D Reconstruction Pipeline)](#tab-1-phục-dựng-3d-reconstruction-pipeline)
   - [Tab 2: Mốc khe hở (Cleft Landmarks & VSP Morphometry)](#tab-2-mốc-khe-hở-cleft-landmarks--vsp-morphometry)
   - [Tab 3: Bất đối xứng (Facial Asymmetry Analysis)](#tab-3-bất-đối-xứng-facial-asymmetry-analysis)
   - [Tab 4: Cấu hình (Configuration & Settings)](#tab-4-cấu-hình-configuration--settings)
   - [Tab 5: 3D Studio (Virtual Flap Planning Studio)](#tab-5-3d-studio-virtual-flap-planning-studio)
   - [Tab 6: Thư viện frame (Frame Library & Marker Inspector)](#tab-6-thư-viện-frame-frame-library--marker-inspector)
   - [Tab 7: Nguồn chuẩn (Metrology Standards & Camera Calibration)](#tab-7-nguồn-chuẩn-metrology-standards--camera-calibration)
   - [Tab 8: Chi tiết (Diagnostics & Execution Profiler)](#tab-8-chi-tiết-diagnostics--execution-profiler)
6. [Xuất Dữ Liệu & Báo Cáo Lâm Sàng (Export & Reports)](#6-xuất-dữ-liệu--báo-cáo-lâm-sàng-export--reports)
7. [Xử Lý Sự Cố Thường Gặp (Troubleshooting & FAQs)](#7-xử-lý-sự-cố-thường-gặp-troubleshooting--faqs)

---

## 1. Giới Thiệu Tổng Quan Hệ Thống

**ArUco 3D Craniofacial VSP Studio** là giải pháp phần mềm y tế chuyên sâu phục vụ tái tạo không gian 3D khuôn mặt từ video quay bằng điện thoại thông minh tiêu chuẩn. Bằng việc kết hợp hệ thống mã vạch trắc địa quang học **ArUco Markers**, hệ thống có khả năng tự động khôi phục **tỷ lệ kích thước thực tế tuyệt đối (1:1 mm)** mà không cần máy quét 3D đắt tiền (laser scanner hay CBCT).

### Ứng dụng lâm sàng chính:
* **Phẫu thuật tạo hình khe hở môi - vòm miệng (Cheilorhinoplasty):** Định lượng khuyết hổng mô mềm, độ lệch trụ mũi, khoảng hụt nhân trung và hỗ trợ thiết kế đường rạch xoay vạt (Delaire, Millard, Fisher).
* **Đánh giá bất đối xứng mặt (Facial Asymmetry):** Tự động xác định mặt phẳng đối xứng dọc giữa (Mid-sagittal Plane), ánh xạ gương 3D ICP và tạo bản đồ nhiệt sai lệch hình thái (Signed Distance Heatmap).
* **Theo dõi tiến trình chỉnh hình tiền phẫu (NAM / PNAM):** So sánh sự thu hẹp khe hở xương ổ răng và mô mềm qua từng lần tái khám.

---

## 2. Yêu Cầu Phần Cứng & Môi Trường

### Cấu hình máy tính khuyến nghị (Phiên bản CPU):
* **Hệ điều hành:** Windows 10 / Windows 11 (64-bit).
* **Bộ vi xử lý (CPU):** Intel Core i5 / AMD Ryzen 5 thế hệ 8 trở lên (4 nhân 8 luồng tối thiểu).
* **Bộ nhớ RAM:** Tối thiểu 8 GB (Khuyến nghị 16 GB).
* **Card đồ họa (GPU):** Không bắt buộc (Pipeline tối ưu hóa 100% bằng OpenMP, NumPy và Open3D CPU multi-threading).
* **Môi trường Python:** Python 3.10 hoặc 3.11.

---

## 3. Quy Trình Chuẩn Bị & Ghi Hình Tiền Phẫu (Clinical Protocol)

### A. In và dán thẻ định vị ArUco
1. **Tải file in PDF chuẩn:**
   - Trong ứng dụng, tại Tab **Nguồn chuẩn** hoặc Tab **Mốc khe hở**, nhấp tải tệp:
     - `ARUCO_A4_8x30mm_8x15mm_HQ.pdf` (Khuyến nghị).
     - Hoặc `ARUCO_A4_6x30mm_6x15mm_HQ.pdf`.
2. **Quy cách in ấn:**
   - In trên giấy trắng mờ (matte sticker paper) hoặc decal không bóng (tránh phản quang ánh đèn phẫu thuật).
   - **BẮT BUỘC:** Chọn chế độ in **`Actual Size`** (hoặc **`100% Scale`** / Không chọn *Fit to Page*).
3. **Cắt và dán lên mặt bệnh nhân:**
   - **Thẻ Trán (ID 0):** Kích thước chuẩn **$30.0 \times 30.0\text{ mm}$**, dán tại chính giữa trán (vùng Glabella / Trichion).
   - **Thẻ Cằm (ID 1):** Kích thước chuẩn **$15.0 \times 15.0\text{ mm}$**, dán tại chính giữa ụ cằm (vùng Pogonion / Gnathion).
   - *Lưu ý y tế:* Sử dụng băng dính y tế sinh học chống dị ứng da dành cho trẻ sơ sinh và trẻ nhỏ.

> **LƯU Ý QUAN TRỌNG:** Hai thẻ ArUco đóng vai trò là "thước đo trắc địa chuẩn" (Metrological Ground-Truth). Sai số in ấn cần dưới $0.1\text{ mm}$ để đảm bảo độ chính xác phục dựng đạt mức y khoa ($0.22 \pm 1.29\text{ mm}$).

---

### B. Kỹ thuật quay video bệnh nhân / bệnh nhi
* **Thiết bị:** Camera điện thoại độ phân giải Full HD (1080p) hoặc 4K, tốc độ 30fps hoặc 60fps.
* **Ánh sáng:** Đảm bảo ánh sáng trắng tỏa đều hai bên mặt, tránh bóng đổ sẫm màu dưới cánh mũi và cằm.
* **Biểu cảm bệnh nhân:** 
  - Người lớn/trẻ lớn: Ngồi thẳng, mắt nhìn thẳng, thả lỏng cơ mặt, ngậm miệng tự nhiên ở tư thế nghỉ sinh lý.
  - Trẻ sơ sinh/bệnh nhi: Ghi hình khi trẻ đang ngủ hoặc bú bình yên tĩnh. Hệ thống đã tích hợp **Bộ lọc biểu cảm bệnh nhi (Pediatric Expression Gate)** giúp tự động loại bỏ các khung hình khóc, há miệng hoặc chớp mắt.
* **Quỹ đạo di chuyển camera:**
  - Giữ khoảng cách cố định từ $35 - 50\text{ cm}$ đến mặt bệnh nhân.
  - Quét nhẹ nhàng theo hình vòng cung bán nguyệt $120^\circ - 180^\circ$ từ tai trái qua chính diện sang tai phải.
  - Thời lượng video tối ưu: Từ **5 đến 12 giây** (khoảng 150 - 350 khung hình).
  - Đảm bảo trong suốt quá trình quay, ít nhất 1 trong 2 thẻ ArUco luôn nằm trọn trong khung hình mà không bị che khuất ngón tay hay tóc.

---

## 4. Hướng Dẫn Khởi Chạy Ứng Dụng

### Khởi động nhanh trên Windows:
1. Mở thư mục dự án `d:\Desktop\ar uco\`.
2. **Bản tiếng Việt:** Nhấp đúp chuột vào file **`run_cpu_app.bat`** (hoặc `aruco_face_3d_cpu\run_app.bat`).
3. **Bản tiếng Anh:** Nhấp đúp chuột vào file **`run_en_app.bat`** (hoặc `aruco_face_3d_en\run_app.bat`).
4. Cửa sổ dòng lệnh sẽ tự động kích hoạt môi trường và khởi chạy máy chủ Streamlit.
5. Trình duyệt mặc định sẽ tự động mở địa chỉ:
   ```
   http://localhost:8502
   ```

---

## 5. Hướng Dẫn Chi Tiết Từng Phân Hệ Giao Diện (Tab-by-Tab Guide)

---

### Tab 1: Phục dựng (3D Reconstruction Pipeline)

Đây là trung tâm điều khiển chính của chuỗi tái tạo 3D:
1. **Sidebar Trái - Nạp dữ liệu đầu vào:**
   - **Tải lên video mới:** Chọn tệp `.mp4` hoặc `.mov` từ máy tính.
   - **Hoặc chọn video mẫu:** Nhấp chọn mẫu có sẵn `ar uco.mp4` để thực nghiệm nhanh.
2. **Cài đặt Bộ Lọc Biểu Cảm Bệnh Nhi (Pediatric Expression Gate):**
   - *Chuẩn lâm sàng cân bằng (Balanced - Khuyến nghị):* Ngưỡng há miệng $\text{MAR} = 0.28$, chớp mắt $\text{EAR} = 0.18$.
   - *Nghiêm ngặt trạng thái nghỉ (Strict Neutral):* Loại bỏ mọi biểu cảm dù nhỏ nhất ($\text{MAR} = 0.22$).
   - *Tắt bộ lọc (Off):* Giữ nguyên toàn bộ khung hình không phân loại biểu cảm.
3. **Thực thi phục dựng:**
   - Nhấp nút **🚀 BẮT ĐẦU PHỤC DỰNG 3D (START RECONSTRUCTION)**.
   - Thanh tiến trình sẽ hiển thị trực quan qua 7 giai đoạn:
     - `Stage 1`: Trích xuất keyframe theo độ sắc nét Laplacian và lọc biểu cảm trẻ em.
     - `Stage 2`: Phân vùng mặt AI (BiBNet / MediaPipe Face Parsing) loại bỏ phông nền rác.
     - `Stage 3`: Nhận diện ArUco Sub-pixel & Tính toán hệ số tỷ lệ thực 1:1 mm ($S_{scale}$).
     - `Stage 4`: Tái tạo đám mây điểm dày đặc 468 mốc hình học 3D.
     - `Stage 5`: Tái tạo lưới bề mặt đa giác (Poisson Surface Reconstruction) kết hợp lọc trọng số tin cậy.
     - `Stage 6`: Chiếu ảnh chụp độ phân giải cao & Trải phẳng bản đồ vân bề mặt UV Texture.
     - `Stage 7`: Kiểm toán kiểm định chất lượng 3D & Khởi tạo tư vấn lâm sàng Gemini AI.
4. **Cửa sổ hiển thị 3D tương tác:**
   - Xoay (Chuột trái), Thu phóng (Con lăn), Di chuyển (Chuột phải).
   - Chuyển đổi linh hoạt giữa các chế độ: *Textured Mesh (Có vân ảnh)*, *Wireframe (Lưới khung dây)*, *Point Cloud (Đám mây điểm)*.

---

### Tab 2: Mốc khe hở (Cleft Landmarks & VSP Morphometry)

Không gian làm việc chuyên sâu cho phẫu thuật viên tạo hình hàm mặt:

#### Phân hệ 1: Bản Đồ 18 Mốc & Sơ Đồ Vector Trực Quan
* **Sơ đồ Vector SVG:** Thể hiện trực quan biến dạng hình học của khe hở 1 bên (Cánh mũi xẹp, trụ mũi lệch trục, viền môi co rút).
* **Bảng tra cứu 18 mốc nhân trắc học sọ mặt Farkas:**
  - $Prn$ (Đỉnh mũi), $Sn$ (Chân trụ mũi), $Cm$ (Điểm giữa trụ mũi).
  - $Cph_R / Cph_L$ (Đỉnh cung Cupid phải/trái), $Ls$ (Đáy cung Cupid / Môi trên giữa).
  - $Sbal_R / Sbal_L$ (Chân cánh mũi phải/trái), $Al_R / Al_L$ (Bờ ngoài cánh mũi phải/trái).
  - $Sto$ (Điểm tiếp xúc môi), $Li$ (Môi dưới), $Ch_R / Ch_L$ (Khóe mép), $En_R / En_L$ (Khóe mắt trong), $N$ (Gốc mũi), $Pog$ (Ụ cằm).
* **Phác Đồ Phẫu Thuật Tiền Phẫu & Đơn Vị Giải Phẫu Chuẩn Y Khoa:**
  - **Kỹ thuật Đơn vị Giải phẫu Fisher (Tiêu chuẩn Vàng Khe hở 1 bên):** Đường rạch bám sát ranh giới giải phẫu tự nhiên; bù trừ độ hụt nhân trung bằng vạt tam giác hình học ($h_\Delta = \Delta h = h_{\text{lành}} - h_{\text{hở}}$) kết hợp vạt tam giác niêm mạc môi đỏ Noordhoff chống khuyết lõm huýt sáo.
  - **Kỹ thuật Xoay - Trượt Millard (Tiêu chuẩn Cổ điển):** Vạt xoay nhân trung ($M$), vạt kéo dài trụ mũi ($C$), vạt trượt má - môi bên ($L$), và treo sụn cánh mũi thì đầu Tajima.
  - **Phác đồ Tạo hình Khe hở 2 bên Mulliken (Tiêu chuẩn Vàng Khe hở 2 bên):** Chủ đích thu hẹp khối nhân trung giữa ($4.0 - 5.5\text{ mm}$), khâu nối cơ vòng môi liên tục sau prolabium phục hồi cơ thắt miệng, tái tạo củ nhân trung từ vạt môi đỏ hai bên, và treo nâng đỉnh mũi hai bên nguyên thì.
  - **4 Trụ Cột Vàng Y Khoa:** Ranh giới Đơn vị Giải phẫu $\to$ Tái thiết Vòng cơ Thắt Không Sức căng $\to$ Định vị Sụn Cánh mũi & Trụ mũi Nguyên thì $\to$ Đo đạc Lượng hóa 3D VSP & Nắn chỉnh Tiền phẫu NAM.

#### Phân hệ 2: Bảng 8 Chỉ Số Lâm Sàng & Phân Cấp Khuyết Hổng
Tự động tính toán các thông số hình học lượng hóa:
1. **$CW$ (Cleft Width - Độ rộng khe hở):** Đo khoảng cách thực $Cph_c \leftrightarrow Cph_{nc}$. Nếu $> 10\text{ mm}$, chỉ định tạo hình khí cụ nắn chỉnh xương ổ răng trước mổ (NAM).
2. **$\Delta h$ (Philtrum Height Deficit - Khoảng hụt nhân trung):** Quyết định biên độ xoay hạ vạt nhân trung.
3. **$\theta_{col}$ (Columella Deviation - Góc lệch trụ mũi):** Góc lệch so với trục thẳng đứng giữa mặt $N-Sn$.
4. **$R_{alar}$ (Alar Width Ratio - Tỷ lệ bè cánh mũi):** Lượng hóa mức độ bẹp dẹt sụn cánh mũi bên dị tật.
5. **$CL$ (Columellar Length - Chiều dài trụ mũi)**.
6. **$NTP$ (Nasal Tip Projection - Độ nhô đỉnh mũi)**.
7. **$\Delta v$ (Vermilion Mismatch - Khoảng hở viền môi đỏ)**.
8. **$\alpha_{bow}$ (Cupid's Bow Canting - Góc nghiêng cung Cupid)**.
* Hệ thống tự động phân loại mức độ dị tật: **Nhẹ (Mild)**, **Vừa (Moderate)**, hoặc **Nặng / Toàn bộ (Severe / Complete)**.

#### Phân hệ 3: Hướng Dẫn Kỹ Thuật Đo & Ví Dụ Xoay Vạt VSP
* Chi tiết kỹ thuật mổ xoay vạt **Millard (Rotation-Advancement)**.
* Kỹ thuật xẻ vạt theo đơn vị giải phẫu **Fisher (Anatomical Subunit Approximation)**.
* Kỹ thuật tạo hình chức năng **Delaire (Functional Cheilorhinoplasty)**.

#### Phân hệ 4: Nguồn Chuẩn ArUco PDF & Y Văn
* Nút tải trực tiếp các bộ thẻ in vector PDF độ nét cao.
* Tổng hợp các trích dẫn y văn quốc tế từ Grabb & Smith, McCarthy, Farkas và nghiên cứu trắc địa *Sensors 2024 UPV Valencia*.

---

### Tab 3: Bất đối xứng (Facial Asymmetry Analysis)

1. **Thuật toán phân tích:**
   - Hệ thống tự động xác định mặt phẳng đối xứng dọc giữa (Mid-sagittal Symmetry Plane) đi qua $Nasion (N)$ và $Subnasale (Sn)$.
   - Tạo mô hình gương 3D (Mirrored Mesh) và áp dụng thuật toán đối sánh bề mặt **ICP (Iterative Closest Point)**.
2. **Bản đồ nhiệt độ màu (Signed Distance Heatmap):**
   - 🔴 **Đỏ / Cam:** Vùng lồi / phì đại mô mềm so với bên đối diện ($+1.0\text{ mm}$ đến $+5.0\text{ mm}$).
   - 🔵 **Xanh dương / Tím:** Vùng lõm / khuyết hổng mô mềm ($-1.0\text{ mm}$ đến $-5.0\text{ mm}$).
   - 🟢 **Xanh lá cây:** Vùng cân xứng giải phẫu lý tưởng (sai lệch $\le \pm 0.5\text{ mm}$).
3. **Chỉ số bất đối xứng tổng thể:** Cung cấp sai số trung bình tuyệt đối (MAE), độ lệch bình phương căn quân phương (RMSD) và phân vị thứ 90 (P90 mm).

---

### Tab 4: Cấu hình (Configuration & Settings)

Tùy biến các tham số hoạt động của pipeline:
* **Tần số trích xuất khung hình (Sampling Rate):** Mặc định bước nhảy 2-5 frames.
* **Ngưỡng lọc mờ nhòe (Blur Threshold):** Loại bỏ khung hình rung lắc tay cầm.
* **Thông số vật lý ArUco:** 
  - Kích thước thẻ trán: Mặc định $30.0\text{ mm}$.
  - Kích thước thẻ cằm: Mặc định $15.0\text{ mm}$.
* **Cấu hình Trí tuệ nhân tạo Gemini AI:**
  - Nhập Google Gemini API Key để kích hoạt tính năng Hội chẩn lâm sàng AI tự động.
  - Chọn model: `gemini-1.5-pro` (Phân tích chuyên sâu) hoặc `gemini-1.5-flash` (Tốc độ cao).
* **Quản lý cấu hình:** Lưu cấu hình (`Save Config`), Khôi phục mặc định (`Reset`), hoặc Xuất/Nhập tệp JSON (`Export/Import Config`).

---

### Tab 5: 3D Studio (Virtual Flap Planning Studio)

Studio đồ họa Three.js chuyên nghiệp trực tiếp trên nền web:
* **Thước đo 3D Caliper:** Nhấp chọn 2 điểm bất kỳ trên mô hình để đo khoảng cách không gian 3D chính xác theo milimet thực tế.
* **Đo góc phẫu thuật:** Đo góc nghiêng trụ mũi, góc rãnh mũi môi.
* **Mô phỏng rạch xoay vạt ảo:** Dùng công cụ cắt đa giác để khoanh vùng vạt mô mềm và kéo thử nghiệm hạ vạt nhân trung.

---

### Tab 6: Thư viện frame (Frame Library & Marker Inspector)

* Hiển thị danh sách ảnh chụp từ toàn bộ các keyframes đã trích xuất.
* Đóng khung xanh hiển thị 4 góc tọa độ sub-pixel của thẻ ArUco nhận diện được.
* Ghi chú điểm số độ nét và trạng thái bộ lọc biểu cảm nhi trên từng khung hình.

---

### Tab 7: Nguồn chuẩn (Metrology Standards & Camera Calibration)

* Bảng ma trận nội thông số camera (Camera Intrinsic Matrix $K$): Tiêu cự $f_x, f_y$, điểm chính $c_x, c_y$.
* Các hệ số khử méo quang học ống kính (Distortion Coefficients $k_1, k_2, p_1, p_2$).
* Chứng nhận hiệu chuẩn thước đo trắc địa ArUco.

---

### Tab 8: Chi tiết (Diagnostics & Execution Profiler)

* Biểu đồ thời gian thực thi chi tiết của từng bước xử lý (Benchmarking Breakdown).
* Thống kê dung lượng RAM tiêu thụ và số luồng CPU đa nhân vận hành.

---

## 6. Xuất Dữ Liệu & Báo Cáo Lâm Sàng (Export & Reports)

Sau khi phục dựng và phân tích hoàn tất, phẫu thuật viên có thể tải về:
1. **Gói mô hình 3D hoàn chỉnh (`.ZIP`):**
   - `model.obj`: Lưới đa giác bề mặt 3D.
   - `model.mtl`: Tệp định nghĩa vật liệu quang học.
   - `texture.png`: Bản đồ vân ảnh thực độ phân giải cao.
2. **Định dạng in 3D (`.STL` / `.PLY`):** Dùng cho máy in 3D tạo mô hình khuôn mặt thực tế để uốn nẹp trước mổ.
3. **Báo cáo chẩn đoán lâm sàng 3D PDF:** Tự động tổng hợp đầy đủ thông tin bệnh nhân, hình ảnh 3D, bản đồ nhiệt bất đối xứng và bảng 8 chỉ số đo đạc $CW, \Delta h, \theta_{col}$.
4. **Tệp số liệu (`.CSV` / `.JSON`):** Bảng tọa độ 468 mốc và các chỉ số hình học phục vụ nghiên cứu khoa học.

---

## 7. Xử Lý Sự Cố Thường Gặp (Troubleshooting & FAQs)

| Vấn đề | Nguyên nhân khả dĩ | Giải pháp xử lý |
|:---|:---|:---|
| **Không nhận diện được thẻ ArUco** | Thẻ in bị bóng lóa, bị ngón tay che khuất hoặc camera quá xa. | In lại thẻ trên giấy mờ (matte). Đảm bảo thẻ nằm phẳng trên trán/cằm và camera cách $35-50\text{ cm}$. |
| **Tỷ lệ kích thước mô hình bị sai** | Đặt sai kích thước thẻ trong cấu hình hoặc in thẻ bị co dãn (*Fit to page*). | Kiểm tra file PDF in đúng $100\%$ scale. Dùng thước kẻ cơ học đo lại cạnh thẻ đúng $30\text{ mm}$ và $15\text{ mm}$. |
| **Mặt bị méo hoặc nhiều nhiễu** | Video quay quá nhanh hoặc bệnh nhân cử động mạnh. | Quay lại video chậm đều trong 8-10 giây. Đặt chế độ Bộ lọc biểu cảm sang *Strict Neutral*. |
| **Lỗi xung đột cổng mạng (Port in use)** | Một phiên bản Streamlit khác đang chạy ngầm trên cổng 8502. | Tắt bớt cửa sổ cmd cũ hoặc chạy file bat sẽ tự động nhảy sang cổng 8503/8504. |
| **Thiếu module hoặc thư viện** | Môi trường Python chưa kích hoạt đúng. | Đảm bảo kích hoạt `venv` hoặc chạy qua file `.bat` đi kèm dự án. |

---
*Bản quyền phát triển © 2026 ArUco Facial 3D VSP Research Team. Phát triển phục vụ y tế và nghiên cứu khoa học.*
