# Hệ thống Đánh giá Bất đối xứng Khuôn mặt 3D — MVP 1.2 (Streamlit)

Triển khai DMFR Q1-Optimized Protocol v3.0 (PHẦN 1–6 của tài liệu kỹ thuật):
Proxy Mesh (Quadric Decimation) → Hệ tọa độ trực giao (Mid-Sagittal Plane +
Frankfort axis) → Mirror + Point-to-Plane ICP (Open3D) → Signed Distance →
IDW recovery lên High-Res Mesh → Chỉ số FAS / RMSE → Dashboard 3 cột +
Báo cáo PDF.

## 1. Cài đặt & chạy

```bash
cd facial_asymmetry_app
pip install -r requirements.txt
streamlit run app.py
```

Tải lên một file `.zip` xuất từ Scaniverse (chứa `.obj` + `.mtl` + texture
`.jpg/.png`).

## 2. Cấu trúc module

```
facial_asymmetry_app/
├── app.py                  # UI chính - layout 3 cột (Trái/Giữa/Phải)
├── requirements.txt
└── modules/
    ├── geometry.py          # PHẦN 2 - Core engine (decimation, coord frame,
    │                         #   mirror+ICP, signed distance, IDW, FAS/RMSE)
    ├── io_utils.py           # Đọc .zip Scaniverse -> trimesh + base64 cho viewer
    ├── colormap.py           # Bảng màu Blue-White-Red (TwoSlopeNorm 'bwr')
    ├── viewer.py             # 2 viewer Three.js (landmark picker, heatmap)
    └── report.py             # Render 3 góc (matplotlib) + histogram + PDF (ReportLab)
```

## 3. Quy trình sử dụng

1. **Tải file .zip** ở sidebar.
2. **Wizard chọn 6 điểm mốc** ở Viewport (Glabella, Pronasale, Subnasale,
   Pogonion, Left/Right Exocanthion). Mỗi lần click sẽ tạo marker màu trên
   mô hình. Nhấn **"🔄 Đồng bộ điểm mốc từ Viewport"** ở cột trái để đưa toạ độ
   vừa chọn vào hệ thống (có thể cần bấm 2 lần do round-trip của component).
   Có thể tinh chỉnh số liệu thủ công trong bảng toạ độ.
3. Đặt **Ngưỡng lâm sàng (mm)** rồi nhấn **"🚀 TÍNH TOÁN BẤT ĐỐI XỨNG"**.
4. Xem **Heatmap 3D** (cột giữa) — kéo thanh **"Ngưỡng cô lập |d|"** để làm
   trong suốt các vùng lệch nhỏ, lòi màu da thật bên dưới.
5. Xem **FAS / RMSE / ICP fitness** và histogram phân phối ở cột phải.
   Nếu `ICP fitness < 0.70`, hệ thống cảnh báo và khoá nút xuất PDF
   (PHẦN 5 - Bẫy hội tụ ICP).
6. Nhấn **"📄 Xuất Báo cáo PDF"** để tạo báo cáo gồm 3 góc nhìn (Front, 45°,
   Submental), histogram và bảng điểm mốc.

## 4. Các điểm khác biệt so với đặc tả Desktop (PyQt/PyVista)

Đặc tả gốc (PHẦN 3, 5) nhắm tới ứng dụng Desktop offline dùng PyQt +
PyVistaQt + QThread. Vì yêu cầu triển khai trên **Streamlit (web)**, các
điểm sau được thích ứng:

- **Render 3D**: dùng **Three.js** (qua `st.iframe`) thay PyVistaQt — vẫn
  chạy được trên CPU, không cần GPU/OpenGLES, không cần đóng gói PyInstaller.
- **LOD theo MouseMove**: không cần thiết vì Three.js xử lý 20-30k vertex
  trên WebGL rất nhẹ; thay vào đó, Proxy Mesh vẫn được dùng cho ICP/Signed
  Distance để tối ưu tốc độ thuật toán (đúng PHẦN 2).
- **QThread**: thay bằng mô hình rerun của Streamlit; pipeline chạy đồng bộ
  trong `geo.run_pipeline()` với `del` + `gc.collect()` sau khi xử lý
  (đúng PHẦN 5 - Memory Management).
- **Thanh trượt Opacity**: được cài đặt **hoàn toàn phía client** bằng
  `ShaderMaterial` (uniform `uThreshold`) — kéo thanh trượt phản hồi tức thì,
  không cần round-trip Python.
- **Wizard chọn điểm mốc & đồng bộ toạ độ**: do `st.iframe`/`components.html`
  chạy trong iframe `srcdoc` (cùng origin với app), JS ghi toạ độ vào
  `window.parent.localStorage`; nút "Đồng bộ" gọi `streamlit_javascript`
  để đọc lại giá trị này vào `session_state`. Đây là giải pháp 2-chiều nhẹ,
  không cần build custom component (npm/React).
- **Xuất PDF 3 góc**: thay vì chụp ảnh canvas Three.js (cần
  html2canvas + cross-iframe RPC, dễ vỡ), hệ thống **render lại mesh màu
  bằng matplotlib** (Poly3DCollection) ở 3 góc quy định — ổn định, chạy
  hoàn toàn server-side, không phụ thuộc trạng thái trình duyệt.

## 5. Tham số có thể chỉnh (sidebar > "Tham số nâng cao")

- Số đỉnh Proxy Mesh (mặc định 25,000, theo PHẦN 2 Bước 1: 20,000–30,000).
- `max_correspondence_distance` ICP (mặc định 1.5mm).
- `max_iteration` ICP (mặc định 100, `relative_fitness`/`relative_rmse` cố
  định 1e-7 theo đặc tả).

## 6. Ghi chú kỹ thuật

- Trục toạ độ: X = Left→Right Exocanthion; Y = pháp tuyến mặt phẳng dọc giữa
  (least-squares qua Glabella/Pronasale/Subnasale/Pogonion), hướng theo
  Pronasale; Z = X × Y. Gốc toạ độ = trung điểm 2 Exocanthion.
- `d > 0` (đỏ) = vùng lồi hơn bản gương; `d < 0` (xanh) = vùng lõm hơn.
- FAS = % diện tích các tam giác có `|d_trung_bình| > ngưỡng`.
- Nếu 2 trục X/Y gần song song (bộ điểm mốc không hợp lệ), hệ thống báo lỗi
  rõ ràng yêu cầu chọn lại điểm mốc.
