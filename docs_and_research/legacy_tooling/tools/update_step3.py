import json

with open(r"d:\Desktop\ar uco\Aruco_Face_3D_Kaggle_GPU_Studio.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 3 is Step 3 (index 3)
new_step3_source = [
    "# ==============================================================================\n",
    "# [BƯỚC 3]: ĐỒNG BỘ MÃ NGUỒN VÀO /kaggle/working/aruco_gpu\n",
    "# Hỗ trợ: Kaggle Dataset đã tự động giải nén HOẶC tệp zip thủ công\n",
    "# ==============================================================================\n",
    "import os\n",
    "import glob\n",
    "import shutil\n",
    "import zipfile\n",
    "\n",
    "WORK_DIR = \"/kaggle/working/aruco_gpu\"\n",
    "os.makedirs(WORK_DIR, exist_ok=True)\n",
    "\n",
    "# 1. Trường hợp Kaggle đã tự động giải nén Dataset khi tải lên (như thư mục 'aruco-code')\n",
    "input_apps = glob.glob(\"/kaggle/input/**/app.py\", recursive=True)\n",
    "if input_apps:\n",
    "    src_dir = os.path.dirname(input_apps[0])\n",
    "    print(f\"💎 Phát hiện mã nguồn từ Dataset Kaggle: {src_dir}\")\n",
    "    print(f\"⏳ Đang đồng bộ vào {WORK_DIR}...\")\n",
    "    shutil.copytree(src_dir, WORK_DIR, dirs_exist_ok=True)\n",
    "    print(\"✅ ĐÃ ĐỒNG BỘ MÃ NGUỒN THÀNH CÔNG TỪ DATASET!\")\n",
    "else:\n",
    "    # 2. Tìm tệp zip nếu còn ở dạng nén\n",
    "    zip_candidates = glob.glob(\"/kaggle/input/**/aruco*.zip\", recursive=True) + \\\n",
    "                     glob.glob(\"/kaggle/working/**/aruco*.zip\", recursive=True) + \\\n",
    "                     glob.glob(\"/kaggle/input/**/*.zip\", recursive=True)\n",
    "    found_zip = None\n",
    "    for z in zip_candidates:\n",
    "        if os.path.exists(z) and os.path.getsize(z) > 10000 and \"cloudflared\" not in z.lower():\n",
    "            found_zip = z\n",
    "            break\n",
    "    if found_zip:\n",
    "        print(f\"📦 Tìm thấy tệp zip: {found_zip}\")\n",
    "        print(f\"⏳ Đang giải nén vào {WORK_DIR}...\")\n",
    "        with zipfile.ZipFile(found_zip, \"r\") as zf:\n",
    "            zf.extractall(WORK_DIR)\n",
    "        print(\"✅ ĐÃ GIẢI NÉN THÀNH CÔNG TỆP ZIP!\")\n",
    "    else:\n",
    "        print(\"=\" * 80)\n",
    "        print(\"💡 CHƯA TÌM THẤY TỆP MÃ NGUỒN TRONG /kaggle/input\")\n",
    "        print(\"Các tệp hiện có:\")\n",
    "        !ls -la /kaggle/input/*\n",
    "        print(\"=\" * 80)\n",
    "\n",
    "# 3. Chuẩn hóa nếu thư mục bị lồng cấp\n",
    "if not os.path.exists(os.path.join(WORK_DIR, \"app.py\")):\n",
    "    nested_apps = glob.glob(f\"{WORK_DIR}/**/app.py\", recursive=True)\n",
    "    if nested_apps:\n",
    "        inner_dir = os.path.dirname(nested_apps[0])\n",
    "        for item in os.listdir(inner_dir):\n",
    "            shutil.move(os.path.join(inner_dir, item), os.path.join(WORK_DIR, item))\n",
    "\n",
    "# 4. Xác nhận sẵn sàng\n",
    "if os.path.exists(os.path.join(WORK_DIR, \"app.py\")):\n",
    "    print(\"\\n🎉 THÀNH CÔNG: Tệp app.py đã sẵn sàng tại:\", os.path.join(WORK_DIR, \"app.py\"))\n",
    "    print(\"👉 Hãy bấm chạy [BƯỚC 4] để mở Giao diện Web 3D!\")\n",
    "else:\n",
    "    print(\"❌ Vui lòng kiểm tra lại Dataset tải lên.\")\n"
]

nb["cells"][3]["source"] = new_step3_source

with open(r"d:\Desktop\ar uco\Aruco_Face_3D_Kaggle_GPU_Studio.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

with open(r"d:\Desktop\ar uco\aruco_face_3d_gpu\Aruco_Face_3D_Kaggle_GPU_Studio.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print("UPDATED_STEP_3_SUCCESSFULLY")
