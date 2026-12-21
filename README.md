# 🚀 ArUco 3D Craniofacial VSP Studio (CPU Windows Edition)

Hệ thống phục dựng 3D khuôn mặt từ video điện thoại thông minh kết hợp thẻ định vị ArUco và Trắc địa Phóng đại Đa góc nhìn (Virtual Surgical Planning).

## 💻 Yêu Cầu Hệ Thống
- Hệ điều hành: Windows 10/11 64-bit
- Python: 3.10 hoặc 3.11 (Khuyến nghị 3.10/3.11)
- RAM: Tối thiểu 8 GB (Khuyến nghị 16 GB)

## 🏃 Cách Khởi Động Nhanh
1. Nhấp đúp chuột vào file **`run_app.bat`**
2. Trình duyệt web sẽ tự động mở giao diện ứng dụng tại: `http://localhost:8502`

## 📁 Cấu Trúc Thư Mục
- `app.py`: Giao diện chính Streamlit lâm sàng
- `app_3d.py`: 3D Three.js Studio đo đạc nhân trắc học & lập kế hoạch vạt da
- `pipeline/`: Chuỗi module xử lý từ trích xuất khung hình đến SfM & AI
- `printable_markers/`: Bộ nhãn dán ArUco (Trán 30mm, Cằm 15mm)
- `data/`: Video mẫu và dữ liệu bệnh nhân

## 🔬 Ghi Chú Khoa Học Về Tái Tạo & Đo Đạc (Clinical & Scientific Accuracy)
- **Độ chính xác Marker (Marker RMSE)**: Chỉ số RMSE/MAE từ Module 8 phản ánh **độ nhất quán kích thước cạnh marker vật lý**, KHÔNG phải sai số bề mặt mô mềm khuôn mặt (facial soft-tissue surface error).
- **Làm dày đám mây điểm CPU (CPU Densification)**: Thuật toán native CPU sử dụng **nội suy hình học Laplacian/Barycentric** trên tam giác giải phẫu, không phải Multi-View Stereo (MVS) quang trắc thực sự. Để có MVS quang trắc ảnh thực, sử dụng bản GPU với CUDA PyCOLMAP PatchMatch.
- **Bảo toàn mốc lâm sàng (Measurement Integrity)**: Mặc định quy trình chạy ở chế độ `measurement_mode=True`, bảo tồn nguyên trạng mốc quang trắc đa hướng mà không can thiệp điêu khắc thẩm mỹ.

## ⚙️ Tùy Chọn Dòng Lệnh CLI (`run_cpu_pipeline.py`)
```bash
python run_cpu_pipeline.py --video "data/ar uco.mp4" --output "output_dir" \
    --subdivision 1 --texture_size 1024 --max_frames 20 \
    --frame_scale 0.75 --frame_step 16 \
    --aruco_dicts DICT_6X6_250 \
    --marker_sizes "3=30,1=15,4=15,6=15"
```
- `--frame_scale`: Hệ số co giãn độ phân giải khung hình (mặc định: 0.75).
- `--frame_step`: Bước nhảy trích xuất khung hình (mặc định: 16).
- `--display_mesh`: Kích hoạt điêu khắc thẩm mỹ cho lưới trình diễn (mặc định tắt để đo lâm sàng chuẩn xác).
- `--aruco_dicts`: Tên bộ từ điển ArUco (ví dụ `DICT_6X6_250`).
- `--marker_sizes`: Kích thước mm thực tế theo ID marker (ví dụ `3=30,1=15,4=15,6=15`).
