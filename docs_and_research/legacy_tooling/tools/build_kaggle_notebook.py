# -*- coding: utf-8 -*-
"""Script to build production-grade Kaggle Notebook for ArUco 3D Depth & LiDAR Studio GPU."""
import json
import os
import shutil

cell0_md = """# 🚀 ARUCO 3D DEPTH & LIDAR STUDIO — KAGGLE GPU EDITION
### Hệ thống Tái tạo 3D Khuôn mặt & Phân tích Bất đối xứng Chuẩn Metric 1:1
**Tối ưu hóa đặc biệt cho phần cứng: NVIDIA Tesla T4 (2x16GB VRAM) / Tesla P100 trên Kaggle**

---

## ⚙️ HƯỚNG DẪN 3 BƯỚC BẮT ĐẦU TRÊN KAGGLE (CHỈ MẤT 1 PHÚT):

### 1️⃣ BẬT GPU & INTERNET (Cột bên phải `Notebook Settings`):
- **Accelerator**: Chọn **GPU T4 x2** (khuyên dùng) hoặc **GPU P100**.
- **Internet**: BẬT switch sang **Internet on** (BẮT BUỘC để tải thư viện & mở Web App).

### 2️⃣ NẠP DATASET MÃ NGUỒN VÀO NOTEBOOK:
- Bấm nút **`+ Add Input`** ở góc trên bên phải màn hình Kaggle.
- Chọn tab **`Upload`** ➔ **`Dataset`**.
- Kéo thả tệp **`aruco_face_3d_depth_kaggle_gpu.zip`** (hoặc `aruco_face_3d_gpu.zip`) từ máy tính của bạn vào.
- Đặt tên Dataset bất kỳ (ví dụ: `aruco-depth-repo`) rồi bấm **`Create`**.

### 3️⃣ CHẠY LẦN LƯỢT CÁC Ô LỆNH (CELLS):
- Chạy **[BƯỚC 1]**: Kiểm tra GPU & Internet.
- Chạy **[BƯỚC 2]**: Cài đặt Open3D, MediaPipe, Streamlit, PyCOLMAP & Cloudflare.
- Chạy **[BƯỚC 3]**: Tự động giải nén mã nguồn vào `/kaggle/working/aruco_depth`.
- Chạy **[BƯỚC 4]**: Khởi chạy Web App Streamlit ➔ **Bấm vào đường link Cloudflare** để mở giao diện 3D Studio trực tiếp!
- *(Tùy chọn)* **[BƯỚC 5]**: Nếu muốn chạy Batch CLI tự động không qua Web.
"""

cell1_code = """# ==============================================================================
# [BƯỚC 1]: KIỂM TRA PHẦN CỨNG GPU VÀ KẾT NỐI INTERNET TRÊN KAGGLE
# ==============================================================================
import os
import sys
import subprocess
import urllib.request

print("🔍 [1/3] Kiểm tra kết nối Internet trên Kaggle...")
try:
    urllib.request.urlopen("https://www.google.com", timeout=5)
    print("   ✅ Internet: ĐÃ BẬT (Internet Connected)!")
except Exception:
    print("   ❌ LỖI: Internet chưa bật! Hãy nhìn sang cột phải -> Notebook Settings -> BẬT 'Internet on'.")

print("\\n🔍 [2/3] Kiểm tra card đồ họa NVIDIA GPU...")
try:
    smi_output = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]).decode("utf-8").strip()
    print("   ✅ Phát hiện GPU thành công:")
    for line in smi_output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        print(f"      • Card: {parts[0]} | VRAM: {parts[1]} | Driver: {parts[2]}")
except Exception as e:
    print("   ⚠️ Không phát hiện GPU qua nvidia-smi. Hãy kiểm tra Notebook Settings -> Accelerator -> Chọn GPU T4 x2 hoặc P100.")

print("\\n🔍 [3/3] Kiểm tra PyTorch CUDA Acceleration...")
try:
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        count = torch.cuda.device_count()
        print(f"   ✅ PyTorch CUDA khả dụng: {count}x {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("   ⚠️ PyTorch chưa kích hoạt CUDA. Bước 2 sẽ tự động cài cấu hình phù hợp.")
except ImportError:
    print("   ℹ️ PyTorch sẽ được nạp tại Bước 2.")

print("\\n🎉 HOÀN TẤT BƯỚC 1: SẴN SÀNG CHUYỂN SANG BƯỚC 2!")
"""

cell2_code = """# ==============================================================================
# [BƯỚC 2]: CÀI ĐẶT THƯ VIỆN ĐỒ HỌA, OPEN3D, PYCOLMAP, STREAMLIT & CLOUDFLARE
# ==============================================================================
import os
import sys
import subprocess

print("📦 [1/3] Cài đặt thư viện hệ thống Linux (OpenGL, GLX, Wget, Curl)...")
!apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 wget curl > /dev/null 2>&1

print("📦 [2/3] Cài đặt các gói Python chuyên sâu: Open3D, MediaPipe, PyCOLMAP, Streamlit, Plotly, Trimesh...")
!pip install -q pycolmap open3d mediapipe streamlit trimesh reportlab python-dotenv plotly opencv-contrib-python-headless numba onnxruntime

print("🌐 [3/3] Tải Cloudflare Tunnel binary cho Linux x86_64...")
CLOUDFLARED_PATH = "/kaggle/working/cloudflared"
if not os.path.exists(CLOUDFLARED_PATH):
    !wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O {CLOUDFLARED_PATH}
    !chmod +x {CLOUDFLARED_PATH}

print("\\n🧪 Kiểm tra xác thực các thư viện đồ họa 3D:")
!python -c "import open3d, mediapipe, streamlit, trimesh; print('   ✓ Open3D:', open3d.__version__); print('   ✓ MediaPipe:', mediapipe.__version__); print('   ✓ Streamlit:', streamlit.__version__); print('   ✓ Trimesh:', trimesh.__version__)"
print("\\n🎉 HOÀN TẤT BƯỚC 2: MÔI TRƯỜNG KAGGLE GPU ĐÃ CẤU HÌNH THÀNH CÔNG!")
"""

cell3_code = """# ==============================================================================
# [BƯỚC 3]: ĐỒNG BỘ VÀ CHUẨN HÓA MÃ NGUỒN VÀO /kaggle/working/aruco_depth
# Hỗ trợ 100%: Tự động nhận diện mọi cấu trúc nạp Dataset hoặc tệp ZIP
# ==============================================================================
import os
import glob
import zipfile
import shutil

WORK_DIR = "/kaggle/working/aruco_depth"
os.makedirs(WORK_DIR, exist_ok=True)

# 1. Quét tìm mã nguồn đã được giải nén sẵn trong /kaggle/input
input_apps = glob.glob("/kaggle/input/**/app.py", recursive=True)
found_source = False

if input_apps:
    source_dir = os.path.dirname(input_apps[0])
    print(f"📦 Phát hiện mã nguồn trong Dataset tại: {source_dir}")
    print(f"⏳ Đang đồng bộ vào không gian làm việc {WORK_DIR}...")
    for item in os.listdir(source_dir):
        s_item = os.path.join(source_dir, item)
        d_item = os.path.join(WORK_DIR, item)
        if os.path.isdir(s_item):
            if os.path.exists(d_item):
                shutil.rmtree(d_item)
            shutil.copytree(s_item, d_item)
        else:
            shutil.copy2(s_item, d_item)
    print("   ✅ Đã đồng bộ mã nguồn thành công!")
    found_source = True
else:
    # 2. Quét tìm tệp ZIP mã nguồn trong /kaggle/input hoặc /kaggle/working
    zip_candidates = glob.glob("/kaggle/input/**/aruco*.zip", recursive=True) + \\
                     glob.glob("/kaggle/input/**/*.zip", recursive=True) + \\
                     glob.glob("/kaggle/working/**/aruco*.zip", recursive=True)
    found_zip = None
    for z in zip_candidates:
        if os.path.exists(z) and os.path.getsize(z) > 10000 and "cloudflared" not in z.lower():
            found_zip = z
            break

    if found_zip:
        print(f"📦 Tìm thấy tệp nén: {found_zip} ({os.path.getsize(found_zip)/(1024*1024):.1f} MB)")
        print(f"⏳ Đang giải nén vào {WORK_DIR}...")
        with zipfile.ZipFile(found_zip, "r") as zf:
            zf.extractall(WORK_DIR)
        print("   ✅ Đã giải nén mã nguồn thành công!")
        found_source = True
    else:
        print("=" * 80)
        print("💡 CHƯA TÌM THẤY TỆP MÃ NGUỒN TRONG INPUT DATASET")
        print("=" * 80)
        print("👉 BẠN CHỈ CẦN LÀM THEO 3 BƯỚC ĐƠN GIẢN:\\n")
        print("   1. Ở thanh menu bên phải Kaggle, bấm nút '+ Add Input'.\\n")
        print("   2. Chọn 'Upload' -> 'Dataset' ➔ Kéo thả 'aruco_face_3d_depth_kaggle_gpu.zip' vào.\\n")
        print("   3. Đặt tên dataset bất kỳ rồi bấm 'Create'. Sau đó chạy lại ô này là xong 100%!\\n")
        print("=" * 80)

# 3. Chuẩn hóa cấu trúc thư mục phẳng nếu bị lồng thư mục con
for sub in ["aruco_face_3d_depth", "aruco_face_3d_gpu", "aruco_depth"]:
    sub_path = os.path.join(WORK_DIR, sub)
    if os.path.exists(os.path.join(sub_path, "app.py")):
        print(f"🔄 Chuẩn hóa phẳng cấu trúc từ thư mục con '{sub}/'...")
        for item in os.listdir(sub_path):
            dest = os.path.join(WORK_DIR, item)
            if os.path.exists(dest):
                if os.path.isdir(dest):
                    shutil.rmtree(dest)
                else:
                    os.remove(dest)
            shutil.move(os.path.join(sub_path, item), dest)
        try:
            os.rmdir(sub_path)
        except Exception:
            pass

# 4. Tự động tải Mediapipe Landmarker task nếu chưa có
task_path = os.path.join(WORK_DIR, "face_landmarker.task")
if not os.path.exists(task_path) or os.path.getsize(task_path) < 1000:
    print("⏳ Đang tải mô hình Face Landmarker chuẩn MediaPipe...")
    !wget -q -nc https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task -O {task_path}
    print("   ✅ Đã tải xong face_landmarker.task!")

# 5. Kiểm tra tính toàn vẹn các module cốt lõi
print("\\n🔍 Kiểm tra các tệp cốt lõi:")
for req_f in ["app.py", "app_3d.py", "face_landmarker.task", "run_depth_pipeline_v2.py"]:
    fp = os.path.join(WORK_DIR, req_f)
    status = "✓ SẴN SÀNG" if os.path.exists(fp) else "✗ THIẾU"
    print(f"   • {req_f:30s}: {status}")

for pipeline_f in ["pipeline/module4f_marker_anchored_fusion.py", "pipeline/module4e_lidar_fusion.py", "pipeline/gpu_accelerator.py"]:
    fp = os.path.join(WORK_DIR, pipeline_f)
    status = "✓ SẴN SÀNG" if os.path.exists(fp) else "ℹ️ (Dùng mặc định)"
    print(f"   • {pipeline_f:45s}: {status}")

print("\\n💎 MÃ NGUỒN ĐÃ SẴN SÀNG TẠI:", WORK_DIR)
print("👉 Hãy bấm chạy [BƯỚC 4] để mở Giao diện Web 3D Studio!")
"""

cell4_code = """# ==============================================================================
# [BƯỚC 4]: KHỞI CHẠY GIAO DIỆN WEB APP 3D STREAMLIT VỚI CLOUDFLARE TUNNEL
# ==============================================================================
import os
import time
import subprocess
import re

WORK_DIR = "/kaggle/working/aruco_depth"
LOG_FILE = "/kaggle/working/streamlit.log"
CLOUDFLARED = "/kaggle/working/cloudflared"

# 1. Dừng triệt để các tiến trình cũ nếu có
!pkill -f "streamlit" 2>/dev/null || true
!pkill -f "cloudflared" 2>/dev/null || true
time.sleep(1)

# 2. Khởi chạy Streamlit ngầm trên cổng 8501
print("🚀 [1/2] Đang khởi chạy máy chủ Streamlit trên GPU Kaggle...")
%cd {WORK_DIR}
log_f = open(LOG_FILE, "w")
proc_app = subprocess.Popen(
    [
        "streamlit", "run", "app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
        "--server.headless", "true",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false"
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    cwd=WORK_DIR
)

time.sleep(3)
print("🌐 [2/2] Đang thiết lập đường hầm Cloudflare Tunnel công khai...")

# 3. Khởi chạy Cloudflare Tunnel
cf_log_path = "/kaggle/working/cloudflared.log"
cf_log = open(cf_log_path, "w")
proc_cf = subprocess.Popen(
    [CLOUDFLARED, "tunnel", "--url", "http://127.0.0.1:8501"],
    stdout=cf_log,
    stderr=subprocess.STDOUT
)

# 4. Quét tìm URL công khai trong log Cloudflare
public_url = None
for i in range(30):
    time.sleep(1)
    if os.path.exists(cf_log_path):
        with open(cf_log_path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
            m = re.findall(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", txt)
            if m:
                public_url = m[-1]
                break

print("=" * 80)
if public_url:
    print("🎉 GIAO DIỆN WEB APP 3D STUDIO ĐÃ SẴN SÀNG TRÊN KAGGLE GPU!")
    print("=" * 80)
    print(f"👉 BẤM VÀO ĐƯỜNG LINK DƯỚI ĐÂY ĐỂ MỞ WEB APP:\\n")
    print(f"   🔗 {public_url}\\n")
    print("=" * 80)
    print("💡 Mẹo: Giữ tab Kaggle này mở để duy trì máy chủ Web tương tác 3D Three.js.")
else:
    print("⚠️ Đang chờ tạo đường hầm... Hãy kiểm tra log tại /kaggle/working/cloudflared.log")
    !tail -n 25 /kaggle/working/cloudflared.log
"""

cell5_code = """# ==============================================================================
# [BƯỚC 5 - TÙY CHỌN]: CHẠY TỰ ĐỘNG BATCH CLI & XUẤT MÔ HÌNH 3D NGAY LẬP TỨC
# Hỗ trợ 2 chế độ: TrueDepth LiDAR ZIP (Stray Scanner) hoặc Video RGB ArUco
# ==============================================================================
import os
import glob
from IPython.display import Image, display, FileLink

WORK_DIR = "/kaggle/working/aruco_depth"
%cd {WORK_DIR}

OUTPUT_DIR = "/kaggle/working/output_3d_kaggle"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Tìm dữ liệu mẫu có sẵn trong gói data/
stray_zip = "data/stray scanner depth camera.zip"
ar_depth_zip = "data/ar uco depth.zip"
video_mp4 = "data/ar uco.mp4"

if os.path.exists(stray_zip):
    print("🚀 [CHẾ ĐỘ A]: Phát hiện dữ liệu LiDAR / Depth Camera Scanner!")
    print(f"   • Tệp đầu vào: {stray_zip}")
    print("   • Đang chạy Pipeline Module 4F (TrueDepth Marker-Anchored Hybrid Fusion)...")
    !python run_depth_pipeline_v2.py -i "{stray_zip}" -o "{OUTPUT_DIR}" --voxel 2.0 --sizes "1:30"
elif os.path.exists(ar_depth_zip):
    print("🚀 [CHẾ ĐỘ A]: Phát hiện dữ liệu LiDAR ArUco Depth ZIP!")
    !python run_depth_pipeline_v2.py -i "{ar_depth_zip}" -o "{OUTPUT_DIR}" --voxel 2.0 --sizes "1:30"
elif os.path.exists(video_mp4):
    print("🚀 [CHẾ ĐỘ B]: Phát hiện Video RGB ArUco!")
    print(f"   • Tệp đầu vào: {video_mp4}")
    print("   • Đang chạy Pipeline phục dựng chuẩn Metric 1:1...")
    !python run_cpu_pipeline.py --video "{video_mp4}" --output "{OUTPUT_DIR}"
else:
    print("ℹ️ Bạn có thể truyền file video hoặc zip bất kỳ của mình vào câu lệnh trên.")

# 2. Hiển thị ảnh kiểm thử lâm sàng (4 góc nhìn) trực tiếp trong Notebook nếu có
rendered_previews = glob.glob(f"{OUTPUT_DIR}/*rendered*.png") + glob.glob(f"{OUTPUT_DIR}/*hybrid*.png")
if rendered_previews:
    print("\\n📸 ẢNH KIỂM THỬ LÂM SÀNG 4 GÓC NHÌN:")
    display(Image(filename=rendered_previews[0], width=800))

# 3. Đóng gói tệp nén kết quả 3D để tải về
ZIP_RESULT = "/kaggle/working/3D_Face_Model_Kaggle_GPU.zip"
!zip -q -j {ZIP_RESULT} {OUTPUT_DIR}/*.obj {OUTPUT_DIR}/*.mtl {OUTPUT_DIR}/*.png {OUTPUT_DIR}/*.json {OUTPUT_DIR}/*.csv 2>/dev/null || true

if os.path.exists(ZIP_RESULT):
    print("\\n🎉 ĐÃ HOÀN TẤT VÀ ĐÓNG GÓI KẾT QUẢ PHỤC DỰNG 3D:")
    print(f"   • Kích thước tệp: {os.path.getsize(ZIP_RESULT)/(1024*1024):.2f} MB")
    print("👉 Bấm vào liên kết bên dưới để tải về máy tính:")
    display(FileLink("/kaggle/working/3D_Face_Model_Kaggle_GPU.zip"))
"""

def make_cell(cell_type, content):
    lines = [line + "\n" for line in content.split("\n")]
    if lines and lines[-1] == "\n":
        lines = lines[:-1]
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines,
        **({"execution_count": None, "outputs": []} if cell_type == "code" else {})
    }

cells = [
    make_cell("markdown", cell0_md),
    make_cell("code", cell1_code),
    make_cell("code", cell2_code),
    make_cell("code", cell3_code),
    make_cell("code", cell4_code),
    make_cell("code", cell5_code),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path_root = r"d:\Desktop\ar uco\Aruco_Face_3D_Depth_Kaggle_GPU.ipynb"
out_path_notebooks = r"d:\Desktop\ar uco\scripts\notebooks\Aruco_Face_3D_Depth_Kaggle_GPU.ipynb"

os.makedirs(os.path.dirname(out_path_notebooks), exist_ok=True)

with open(out_path_root, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

with open(out_path_notebooks, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Successfully generated:")
print(f"  1. {out_path_root}")
print(f"  2. {out_path_notebooks}")
