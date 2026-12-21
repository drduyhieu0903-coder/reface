import os, sys, py_compile

sys.stdout.reconfigure(encoding='utf-8')

def remove_local_file_mode(edition, is_english=False):
    p = os.path.join(r'd:\Desktop\ar uco', edition, 'app.py')
    with open(p, 'r', encoding='utf-8') as f:
        content = f.read()

    if is_english:
        old_block_start = 'data_mode = st.selectbox(\n        "Select Input Source:",\n        [\n            "📂 Local Video File (Direct Path - Zero RAM, Best for 4K / Heavy Videos)",\n            "📁 Upload Patient Video / ZIP (Browser)",\n            "🎬 Clinical Sample (ar uco.mp4)",\n        ],\n        index=0,\n    )'
        new_block_header = 'data_mode = st.selectbox(\n        "Select Input Source:",\n        [\n            "📁 Upload Patient Video / ZIP",\n            "🎬 Clinical Sample (ar uco.mp4)",\n        ],\n        index=0,\n    )'
        
        # find elif "Local Video File" in data_mode: up to else:
        elif_marker = 'elif "Local Video File" in data_mode:'
        else_marker = '    else:\n        uploaded_file = st.file_uploader('

        if old_block_start in content:
            content = content.replace(old_block_start, new_block_header)
            print(f"[{edition}] Updated selectbox options.")

        if elif_marker in content and else_marker in content:
            idx_elif = content.find(elif_marker)
            idx_else = content.find(else_marker, idx_elif)
            # Remove from idx_elif up to idx_else
            content = content[:idx_elif] + '    else:\n        uploaded_file = st.file_uploader(' + content[idx_else + len(else_marker):]
            print(f"[{edition}] Removed Local Video File elif block.")

    else:
        old_block_start = 'data_mode = st.selectbox(\n        "Chọn nguồn dữ liệu:",\n        [\n            "📂 Chọn Video từ Ổ cứng (Zero-RAM - Tối ưu cho 4K / Video dung lượng lớn)",\n            "📁 Tải lên Video / ZIP (Qua Trình duyệt)",\n            "🎬 Video Mẫu (ar uco.mp4)",\n        ],\n        index=0,\n    )'
        new_block_header = 'data_mode = st.selectbox(\n        "Chọn nguồn dữ liệu:",\n        [\n            "📁 Tải lên Video / ZIP (Khám Lâm Sàng)",\n            "🎬 Video Mẫu (ar uco.mp4)",\n        ],\n        index=0,\n    )'

        elif_marker = 'elif "Chọn Video từ Ổ cứng" in data_mode:'
        else_marker = '    else:\n        uploaded_file = st.file_uploader('

        if old_block_start in content:
            content = content.replace(old_block_start, new_block_header)
            print(f"[{edition}] Updated selectbox options.")

        if elif_marker in content and else_marker in content:
            idx_elif = content.find(elif_marker)
            idx_else = content.find(else_marker, idx_elif)
            content = content[:idx_elif] + '    else:\n        uploaded_file = st.file_uploader(' + content[idx_else + len(else_marker):]
            print(f"[{edition}] Removed Chọn Video từ Ổ cứng elif block.")

    with open(p, 'w', encoding='utf-8') as f:
        f.write(content)

    py_compile.compile(p, doraise=True)
    print(f"[{edition}] Successfully compiled app.py!\n")

if __name__ == '__main__':
    remove_local_file_mode('aruco_face_3d_en', is_english=True)
    remove_local_file_mode('aruco_face_3d_cpu', is_english=False)
    remove_local_file_mode('aruco_face_3d_gpu', is_english=False)
