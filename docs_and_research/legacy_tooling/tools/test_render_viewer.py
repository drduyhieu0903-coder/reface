import os, sys, base64

sys.stdout.reconfigure(encoding='utf-8')

temp_dir = r"C:\Users\DELL\AppData\Local\Temp\aruco_vsp_oh3lgxyj"
obj_p = os.path.join(temp_dir, "reconstructed_face_1to1.obj")
mtl_p = os.path.join(temp_dir, "reconstructed_face_1to1.mtl")
tex_p = os.path.join(temp_dir, "reconstructed_face_1to1_texture.png")

with open(obj_p, "r", encoding="utf-8") as f:
    obj_text = f.read()

with open(mtl_p, "r", encoding="utf-8") as f:
    mtl_text = f.read()

with open(tex_p, "rb") as f:
    tex_b64 = base64.b64encode(f.read()).decode("utf-8")

print(f"OBJ size: {len(obj_text)}, MTL size: {len(mtl_text)}, Tex b64 size: {len(tex_b64)}")

# Let's import app_3d from each edition and test render_studio_viewer
for ed in ['aruco_face_3d_en', 'aruco_face_3d_cpu', 'aruco_face_3d_gpu']:
    sys.path.insert(0, os.path.join(r"d:\Desktop\ar uco", ed))
    try:
        # We don't want streamlit to crash when calling render_studio_viewer, so let's mock st.components.v1.html
        import streamlit as st
        rendered_html = {}
        def mock_html(html_str, height=None, scrolling=False):
            rendered_html['html'] = html_str
        st.components.v1.html = mock_html
        
        # reload app_3d
        import importlib
        if 'app_3d' in sys.modules:
            del sys.modules['app_3d']
        app_3d = importlib.import_module('app_3d')
        
        app_3d.render_studio_viewer(
            obj_text=obj_text,
            mtl_text=mtl_text,
            scale_factor=1.0,
            height=780,
            texture_b64=tex_b64
        )
        html_out = rendered_html.get('html', '')
        print(f"[{ed}] Generated HTML size: {len(html_out)}")
        
        # Save HTML to a file and test with Node.js or inspect scripts
        test_html_path = f"d:/Desktop/ar uco/test_{ed}.html"
        with open(test_html_path, "w", encoding="utf-8") as f:
            f.write(html_out)
            
    except Exception as e:
        print(f"[{ed}] Error in render_studio_viewer:", e)
    finally:
        sys.path.pop(0)
