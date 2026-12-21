# Hướng dẫn sử dụng & Khuyến nghị tối ưu
## Hệ thống Đánh giá Bất đối xứng Khuôn mặt 3D — MVP 1.2

---

## A. HƯỚNG DẪN SỬ DỤNG

### 1. Cài đặt & khởi chạy
```bash
cd facial_asymmetry_app
pip install -r requirements.txt
streamlit run app.py
```
Mở `http://localhost:8501`. Nên dùng **Chrome/Edge** (WebGL ổn định nhất
cho viewer Three.js).

### 2. Chuẩn bị file đầu vào
- Quét mặt bằng Scaniverse → Export **.zip** (chứa `.obj` + `.mtl` +
  texture `.jpg/.png`).
- Yêu cầu chất lượng quét: bệnh nhân **nhắm mắt, thư giãn cơ mặt, không
  cười**, ánh sáng đều, quét đủ vùng tai → tai, trán → dưới cằm (để 2
  điểm Exocanthion và Pogonion không bị "lỗ" khi decimation).

### 3. Wizard chọn 6 điểm mốc (cột giữa + cột trái)
1. Tải `.zip` ở sidebar trái.
2. Cột trái hiển thị **thanh tiến trình** "Đã chọn x/6" và điểm mốc đang
   chờ chọn (HUD góc trên-trái của viewport cũng hiển thị tên + gợi ý).
3. Trong viewport: **click trái** vào đúng vị trí giải phẫu trên mô hình
   → một quả cầu màu + nhãn tên xuất hiện.
4. Bấm **"🔄 Đồng bộ điểm mốc"** ở cột trái để đưa toạ độ vào hệ thống.
   *Lưu ý:* do cơ chế component của Streamlit, lần đồng bộ đầu có thể cần
   bấm **2 lần** (lần 1 nạp dữ liệu, lần 2 hiển thị) — bản hiện tại đã tự
   động rerun 1 lần để giảm hiện tượng này.
5. Nếu chọn sai, dùng **"↩️ Hoàn tác điểm cuối"** để xoá điểm vừa chọn rồi
   chọn lại, hoặc mở khung **"✏️ Bảng tọa độ"** để gõ tay X/Y/Z chính xác
   (đơn vị mm, theo hệ tọa độ gốc của file scan).
6. Dùng nút **FRONT / LEFT / RIGHT / TOP / BOTTOM** (góc phải viewport) để
   xoay nhanh đến góc nhìn phù hợp cho từng điểm mốc:
   - Glabella, Pronasale, Subnasale, Pogonion → **FRONT**
   - Left/Right Exocanthion → **FRONT** hoặc xoay nhẹ bằng chuột để thấy
     rõ góc mắt.

### 4. Ngưỡng lâm sàng & Tính toán
- Đặt **"Ngưỡng (mm)"** (mặc định 1.5mm). Đây là ngưỡng quyết định FAS.
- Bấm **"🚀 TÍNH TOÁN BẤT ĐỐI XỨNG"** → thanh tiến trình hiển thị 6 bước
  (Decimation → Coordinate Frame → Mirror/ICP → Signed Distance → IDW →
  FAS/RMSE). Với mesh ~50-100k đỉnh, toàn bộ thường mất **5-20 giây** trên
  CPU thường.

### 5. Đọc kết quả (Heatmap + Dashboard)
- **Heatmap 3D** (cột giữa): đỏ = vùng lồi hơn bên đối diện, xanh = vùng
  lõm hơn. Kéo **"Ngưỡng cô lập |d|"** để làm trong suốt vùng lệch nhỏ
  (lòi da thật bên dưới), giúp khu trú vùng lệch nặng. Nút **Heatmap /
  Wireframe** để bật/tắt lớp phủ.
- **Dashboard** (cột phải): FAS (%), RMSE (mm), ICP fitness/RMSE,
  histogram phân phối `d` (gradient xanh→trắng→đỏ, 2 đường vàng = ±ngưỡng).
- Nếu **ICP fitness < 0.70** → cảnh báo vàng "Căn chỉnh không chính xác" và
  nút xuất PDF bị khóa. Cách xử lý: bấm **"🔄 Chọn lại điểm mốc / Ca mới"**,
  kiểm tra lại 6 điểm (đặc biệt 2 Exocanthion và 4 điểm MSP phải nằm đúng
  vị trí, không lệch sang vùng tóc/tai), hoặc tăng
  `ICP max_correspondence_distance` trong **"⚙️ Tham số nâng cao"**.

### 6. Đổi ngưỡng sau khi đã tính
- Sau khi có kết quả, đổi **"Ngưỡng (mm)"** ở cột trái rồi bấm
  **"🔁 Tính toán lại FAS"** → chỉ tính lại FAS (tức thì, không chạy lại
  ICP/IDW).

### 7. Xuất báo cáo PDF
- (Tuỳ chọn) nhập **Mã hồ sơ bệnh nhân**.
- Bấm **"📄 Xuất Báo cáo PDF"** (chỉ khả dụng khi ICP fitness ≥ 0.70) →
  chờ vài giây render 3 góc (Front/45°/Submental) + histogram → bấm
  **"⬇️ Tải PDF Báo cáo"**.

### 8. Bắt đầu ca mới
- **"🗑️ Xóa ca hiện tại / Chọn lại điểm mốc"** (sidebar) hoặc tải `.zip`
  khác để reset toàn bộ landmarks/kết quả.

---

## B. KHUYẾN NGHỊ TỐI ƯU

### B1. Tối ưu đã áp dụng trong bản này
| Hạng mục | Trước | Sau |
|---|---|---|
| Phản hồi khi tính toán | `st.spinner` (không rõ đang ở bước nào) | `st.progress` 6 bước, có label tiếng Việt |
| Đổi ngưỡng FAS | tính lại toàn bộ pipeline | chỉ `compute_fas()` trên `d_values`/`face_areas` đã cache (tức thì) |
| Sửa điểm mốc sai | phải gõ lại từ đầu | nút **Hoàn tác điểm cuối** + bảng toạ độ tự đồng bộ khi click 3D |
| Đồng bộ landmark | luôn cần 2 lần bấm | tự `st.rerun()` 1 lần đầu để giảm thao tác |
| Thanh trượt Opacity | — | chạy 100% client-side (uniform shader), không round-trip |

### B2. Tối ưu thuật toán (đề xuất nâng cấp tiếp theo)

1. **Cache theo file (`st.cache_data`)**
   - Bọc `io_utils.load_scan_from_zip` bằng `st.cache_data(hash_funcs=...)`
     theo nội dung file để tránh decode lại OBJ/MTL/texture khi rerun do
     thao tác khác (hiện đã tránh nhờ kiểm tra `_uploaded_name`, nhưng
     cache sẽ giúp khi cùng 1 phiên mở lại nhiều ca).

2. **Song song hoá Proxy Mesh & Decimation**
   - `decimate_mesh` (Open3D) là bước nặng nhất với mesh lớn (>200k đỉnh).
     Có thể giảm `target_vertices` mặc định xuống 15.000–20.000 cho máy
     yếu (vẫn đáp ứng PHẦN 2: 20.000–30.000 là khuyến nghị, không bắt
     buộc cứng).

3. **ICP nhiều giai đoạn (coarse-to-fine)**
   - Hiện chạy ICP 1 lần với `max_correspondence_distance=1.5mm`. Với mesh
     lệch ban đầu lớn (do landmark chưa hoàn hảo), có thể thêm 1 vòng ICP
     "thô" trước (correspondence lớn hơn, ví dụ 5mm, 30 iteration) rồi mới
     chạy vòng "tinh" 1.5mm — giúp tăng tỉ lệ `fitness ≥ 0.7` mà không cần
     bệnh nhân/bác sĩ chọn lại điểm mốc.

4. **Outlier rejection cho Signed Distance**
   - `compute_signed_distance` hiện lấy điểm gần nhất không giới hạn
     khoảng cách. Với vùng quét bị thiếu (lỗ mesh), khoảng cách "gần nhất"
     có thể rất lớn và làm méo IDW/FAS. Có thể thêm bước: loại các đỉnh có
     `|distance| > ngưỡng_lỗi` (ví dụ 10mm) khỏi `d_proxy` trước khi IDW,
     và hiển thị số đỉnh bị loại cho bác sĩ biết.

5. **Đa luồng cho 3 ảnh render PDF**
   - `report.render_mesh_view` chạy tuần tự 3 lần (~1-2s/ảnh với 8.000
     mặt). Có thể dùng `concurrent.futures.ThreadPoolExecutor` để render
     song song 3 góc, giảm ~50% thời gian xuất PDF.

6. **Giảm cỡ payload Three.js**
   - Với mesh High-Res rất lớn (>150k đỉnh), payload base64 gửi cho
     `render_heatmap_viewer` có thể nặng (>10MB), gây giật khi load
     viewport. Khuyến nghị: nếu `len(vertices) > 150_000`, hiển thị heatmap
     trên **Proxy Mesh đã tô màu** (vẫn IDW để tính FAS/RMSE trên High-Res,
     nhưng chỉ render Proxy) — giảm payload ~5-10x mà độ chính xác hiển
     thị không đổi đáng kể.

### B3. Tối ưu giao diện (đề xuất)

1. **Responsive trên màn hình nhỏ**: 3 cột tự xếp dọc trên mobile (Streamlit
   mặc định) — nên đặt **Viewport 3D lên đầu** trên mobile bằng cách kiểm
   tra `st.session_state` chiều rộng hoặc dùng `st.tabs(["Viewport",
   "Landmarks", "Dashboard"])` thay `st.columns` khi màn hình hẹp.

2. **Thanh trạng thái ICP rõ ràng hơn**: thêm badge màu (🟢 ≥0.85 / 🟡
   0.70–0.85 / 🔴 <0.70) thay vì chỉ số thô, giúp bác sĩ đánh giá nhanh.

3. **Lưu/nạp bộ điểm mốc (.json)**: cho phép `st.download_button` xuất 6
   điểm mốc đã chọn ra `.json`, và `st.file_uploader` nạp lại — hữu ích khi
   cần tái lập kết quả hoặc so sánh trước/sau điều trị trên cùng 1 file scan.

4. **So sánh trước/sau (longitudinal)**: thêm tab "So sánh" cho phép tải 2
   kết quả (2 lần quét) và hiển thị Δd (hiệu số signed-distance theo từng
   vùng) — hữu ích cho theo dõi điều trị chỉnh hình.

5. **Phím tắt**: hiện README đã mô tả nav buttons; có thể bổ sung phím tắt
   thật (R/F/H/L như đặc tả PHẦN 3.2) bằng `window.addEventListener('keydown', ...)`
   trong `viewer.py` (đã có sẵn khung `init()` để gắn thêm).

---

> Nếu cần, mình có thể triển khai trực tiếp bất kỳ mục nào ở phần B2/B3 —
> cho biết mục bạn muốn ưu tiên (ví dụ: "outlier rejection" hoặc "ICP
> coarse-to-fine") để mình code thẳng vào `geometry.py`/`app.py`.
