import streamlit as st
import streamlit.components.v1 as components
import trimesh
import os
import sys
import zipfile
import tempfile
import base64
import shutil
import json
import urllib.parse
from datetime import datetime

# Ensure package imports resolve from the app root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from landmark_suggester import LandmarkSuggester
from core.calculator import MeasurementCalculator
from core.angle_calculator import AngleCalculator
from streamlit_js_eval import streamlit_js_eval
from pdf_generator import PDFReportGenerator
from core.landmark_connections import get_active_connections, get_connection_groups, LANDMARK_CONNECTIONS, CONNECTION_COLORS
from landmark_tips import LANDMARK_TIPS
from aesthetic_analysis import AestheticAnalyzer
from main_aesthetic_integration import (
    render_aesthetic_controls,
    render_aesthetic_results,
    get_aesthetic_visualization_js
)
from core.config import GMLandmarkConfig

# WebSocket server v2.0 for real-time sync (improved with hot-reload support)
from websocket_server_improved import get_server
from streamlit_websocket_integration import (
    initialize_websocket_for_streamlit,
    auto_sync_landmarks,
    render_websocket_status
)

# Initialize WebSocket server v2.0 (singleton - safe to call on every rerun)
initialize_websocket_for_streamlit()

# Get WebSocket server instance for landmark sync operations
ws_server = get_server()

st.set_page_config(layout="wide", page_title="HIDU Anthropometry", initial_sidebar_state="expanded")


st.markdown("""
<style>
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0px !important;
        pointer-events: none;
    }
    
    [data-testid="stSidebarCollapseButton"], 
    [data-testid="stSidebarExpandButton"] {
        display: block !important;
        visibility: visible !important;
        pointer-events: auto !important;
        position: fixed !important;
        top: 15px !important;
        left: 15px !important;
        z-index: 100000 !important;
        color: #ffffff !important;
        background-color: rgba(255,255,255,0.1) !important;
        border-radius: 50%;
        width: 40px;
        height: 40px;
    }
    
    [data-testid="stSidebarCollapseButton"]:hover, 
    [data-testid="stSidebarExpandButton"]:hover {
        background-color: rgba(255,255,255,0.2) !important;
    }
    
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 0rem;
        margin-top: 0px !important;
    }
    
    .stApp {
        background-color: #0a0e27;
        color: #e8eaf6;
    }
    
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 300 !important;
        letter-spacing: 2px;
    }
    
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a237e 0%, #0d47a1 100%);
    }
    
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] div {
        color: #E3F2FD !important;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #1976d2 0%, #2196f3 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 500;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(33, 150, 243, 0.4);
    }
    
    
    .results-table {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        overflow: hidden;
    }
    
    .results-table th {
        background: linear-gradient(135deg, #1976d2, #2196f3);
        color: white;
        padding: 12px;
        text-align: left;
        font-weight: bold;
    }
    
    .results-table td {
        padding: 10px 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        color: #E3F2FD;
    }
    
    .results-table tr:nth-child(even) {
        background: rgba(255, 255, 255, 0.02);
    }
    
    .results-table tr:hover {
        background: rgba(33, 150, 243, 0.15);
    }
    
    .status-normal {
        color: #4CAF50;
        font-weight: bold;
    }
    
    .status-warning {
        color: #FF9800;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

LANDMARKS_CONFIG = {
    "MID-SAGITTAL (TRỤC DỌC)": {
        "g": "Glabella - Điểm giữa trán",
        "n": "Nasion - Gốc mũi",
        "prn": "Pronasale - Đầu mũi",
        "sn": "Subnasale - Dưới mũi",
        "gn": "Gnathion - Cằm",
    },
    "BILATERAL (ĐỐI XỨNG)": {
        "zy_l": "Zygion L - Gò má trái",
        "zy_r": "Zygion R - Gò má phải",
        "ex_l": "Exocanthion L - Góc mắt ngoài trái",
        "ex_r": "Exocanthion R - Góc mắt ngoài phải",
        "go_l": "Gonion L - Góc hàm trái",
        "go_r": "Gonion R - Góc hàm phải",
    }
}

LANDMARK_COLORS = {
    'g': '#FF0000', 'n': '#FF0000', 'prn': '#FF0000', 'gn': '#FF0000', 'sn': '#FF0000',
    'zy_l': '#800080', 'zy_r': '#800080',
    'ex_l': '#1E90FF', 'ex_r': '#1E90FF',
    'go_l': '#9400D3', 'go_r': '#9400D3',
}

def init_session_state():
    defaults = {
        'scale_factor': 1000.0,  # Adjusted for dynamic camera positioning (no mesh scaling)
        'current_mode': 'landmark',
        'selected_landmark': None,
        'landmarks': {},
        'patient_info': {
            "full_name": "",
            "age": 0,
            "gender": "Nam",
            "ethnicity": "Kinh",
            "patient_id": "",
            "scan_date": datetime.now().strftime("%Y-%m-%d")
        },
        'obj_data': None,
        'mtl_data': None,
        'suggester': LandmarkSuggester(),
        'cached_measurements': {},  # Cache for auto-calculated measurements
        'cached_angles': {},  # Cache for auto-calculated angles
        'last_landmarks_hash': None,  # For change detection
        'show_connections': True,  # Toggle for line connections
        'screenshot_images': None,  # Screenshots for PDF report (front, left, right)
        'aesthetic_analyzer': AestheticAnalyzer(),  # Aesthetic analysis module
        'aesthetic_analysis': {},  # Cached aesthetic analysis results
        'aesthetic_settings': {},  # Aesthetic visualization settings

        # --- [ MỚI ] Multi-specimen project ---
        'project': {
            'name': '',
            'created_at': None,
            'description': '',
            'specimens': [],
            'gm_landmark_mode': 'core',
        },

        # --- [ MỚI ] GM analysis cache ---
        'gm_results': {},
        'gm_auto_run': False,

        # --- [ MỚI ] Multi-specimen mode toggle ---
        'multi_specimen_mode': False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()


def auto_calculate_metrics():
    """
    Automatically recalculate measurements and angles when landmarks change.
    Uses hash-based change detection to avoid unnecessary recalculations.
    """
    # Calculate hash of current landmarks
    if st.session_state.landmarks:
        current_hash = hash(frozenset(
            (k, tuple(v)) for k, v in st.session_state.landmarks.items()
        ))
    else:
        current_hash = None
    
    # Check if landmarks changed
    if current_hash != st.session_state.last_landmarks_hash:
        st.session_state.last_landmarks_hash = current_hash
        
        # Recalculate if we have at least 2 landmarks
        if len(st.session_state.landmarks) >= 2:
            try:
                calc = MeasurementCalculator(st.session_state.scale_factor)
                st.session_state.cached_measurements = calc.calculate_all(st.session_state.landmarks)
            except Exception as e:
                print(f"Error calculating measurements: {e}")
                st.session_state.cached_measurements = {}
            
            try:
                angle_calc = AngleCalculator()
                st.session_state.cached_angles = angle_calc.calculate_all_angles(st.session_state.landmarks)
            except Exception as e:
                print(f"Error calculating angles: {e}")
                st.session_state.cached_angles = {}
        
        return True  # Changed
    
    return False  # No change


@st.cache_data(show_spinner=False)
def process_3d_model(uploaded_file):
    temp_dir = tempfile.mkdtemp()
    extract_path = os.path.join(temp_dir, "extracted")
    os.makedirs(extract_path, exist_ok=True)
    
    try:
        with zipfile.ZipFile(uploaded_file, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    except Exception as e:
        shutil.rmtree(temp_dir)
        return None, None, f"Lỗi giải nén zip: {str(e)}"
    
    obj_file = None
    mtl_file = None
    texture_map = {} 

    # Quét file thông minh hơn (bỏ qua __MACOSX và file bắt đầu bằng ._)
    for root, dirs, files in os.walk(extract_path):
        # Bỏ qua thư mục rác của Mac
        if '__MACOSX' in root:
            continue
            
        for file in files:
            # Bỏ qua file ẩn/file rác
            if file.startswith('._'):
                continue
                
            if file.lower().endswith('.obj'):
                obj_file = os.path.join(root, file)
            elif file.lower().endswith('.mtl'):
                mtl_file = os.path.join(root, file)
            elif file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tga')):
                texture_map[file] = os.path.join(root, file)

    if not obj_file:
        shutil.rmtree(temp_dir)
        return None, None, "Không tìm thấy file .obj hợp lệ trong zip"
    
    # Xử lý OBJ
    try:
        # Load mesh
        mesh = trimesh.load(obj_file, force='mesh')
        
        # Kiểm tra xem mesh có dữ liệu không
        if mesh.is_empty:
             raise Exception("File 3D rỗng hoặc không đọc được")

        mesh.apply_translation(-mesh.centroid)
        obj_str = mesh.export(file_type='obj')
    except Exception as e:
        shutil.rmtree(temp_dir)
        return None, None, f"Lỗi xử lý file OBJ: {str(e)}"
    
    # Xử lý MTL (giữ nguyên logic cũ nhưng thêm check an toàn)
    mtl_content = ""
    if mtl_file:
        try:
            with open(mtl_file, "r", encoding='utf-8', errors='ignore') as f:
                raw_mtl = f.read()
            
            lines = []
            for line in raw_mtl.splitlines():
                clean_line = line.strip()
                if clean_line.startswith("map_Kd") or clean_line.startswith("map_Ka"):
                    parts = clean_line.split()
                    if len(parts) >= 2:
                        tex_name = os.path.basename(parts[1])
                        
                        # Tìm file ảnh (case-insensitive)
                        real_path = texture_map.get(tex_name)
                        if not real_path:
                            for t_name, t_path in texture_map.items():
                                if t_name.lower() == tex_name.lower():
                                    real_path = t_path
                                    break
                        
                        if real_path:
                            try:
                                with open(real_path, "rb") as tf:
                                    b64_img = base64.b64encode(tf.read()).decode()
                                
                                ext = os.path.splitext(real_path)[1].lower()
                                mime = "image/png" if ext == '.png' else "image/jpeg"
                                data_uri = f"data:{mime};base64,{b64_img}"
                                lines.append(f"{parts[0]} {data_uri}")
                            except:
                                lines.append(line)
                        else:
                            lines.append(line)
                    else:
                        lines.append(line)
                else:
                    lines.append(line)
            mtl_content = "\n".join(lines)
        except Exception as e:
            print(f"Error parsing MTL: {e}")
            pass
    
    shutil.rmtree(temp_dir)
    # Trả về "null" (string) nếu không có mtl để tránh lỗi logic ở main
    return obj_str, mtl_content if mtl_content else None, None

def render_viewer(obj_data, mtl_data, scale_factor, landmarks, landmark_colors, suggestion, height=750, show_connections=True, aesthetic_settings=None, aesthetic_analysis=None, model_name="default_model"):
    try:
        from websocket_server_improved import get_server
        ws_server = get_server()
        ws_port = ws_server.port
    except Exception:
        ws_port = 8765

    landmarks_json = json.dumps(landmarks)
    colors_json = json.dumps(landmark_colors)
    obj_json = json.dumps(obj_data)
    mtl_json = json.dumps(mtl_data) if mtl_data else "null"
    suggested_key = suggestion['key'] if suggestion else ''
    
    # Get active connections based on marked landmarks
    active_connections = get_active_connections(landmarks)
    connections_json = json.dumps(active_connections)
    show_connections_js = "true" if show_connections else "false"
    landmark_tips_json = json.dumps(LANDMARK_TIPS)
    
    # Generate aesthetic visualization JavaScript
    if aesthetic_settings and aesthetic_analysis:
        aesthetic_js = get_aesthetic_visualization_js(aesthetic_settings, aesthetic_analysis)
    else:
        aesthetic_js = "// No aesthetic analysis data"
    
    # Build GM keys set for badge indicator
    gm_keys_set = set(GMLandmarkConfig.get_ordered_keys())

    dropdown_html = '<option value="">-- Chọn Landmark --</option>'
    for group_name, lm_dict in LANDMARKS_CONFIG.items():
        dropdown_html += f'<optgroup label="{group_name}">'
        for key, desc in lm_dict.items():
            selected = 'selected' if key == suggested_key else ''
            status = '✅' if key in landmarks else '⭕'
            gm_badge = '⬡ ' if key in gm_keys_set else ''
            dropdown_html += f'<option value="{key}" {selected}>{status} {gm_badge}{key} - {desc}</option>'
        dropdown_html += '</optgroup>'
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            * {{ margin: 0; padding: 0; box-sizing: border-box; }}
            body {{ 
                margin: 0; 
                overflow: hidden; 
                background: #0a0e27; 
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; 
            }}
            #container {{ width: 100vw; height: {height}px; position: relative; }}
            canvas {{ width: 100%; height: 100%; display: block; }}
            
            #toolbar {{
                position: absolute;
                top: 10px;
                left: 10px;
                right: 10px; /* Added right to constrain width */
                background: rgba(0, 0, 0, 0.85);
                padding: 10px; /* Reduced padding */
                border-radius: 12px;
                display: flex;
                flex-wrap: wrap; /* Allow wrapping */
                justify-content: flex-start; /* Align items to start */
                gap: 8px; /* Reduced gap */
                align-items: center;
                z-index: 100;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
                pointer-events: auto; /* Ensure buttons are clickable */
            }}
            
            #landmark-selector {{
                flex-grow: 1; /* Allow selector to take available space */
                min-width: 200px;
                max-width: 400px;
                padding: 8px 12px;
                height: 40px;
            }}
            
            #landmark-selector:hover {{
                transform: translateY(-1px);
                box-shadow: 0 4px 12px rgba(33, 150, 243, 0.6);
                background: #E3F2FD;
            }}
            
            #landmark-selector option {{
                color: #000 !important;
                background: white !important;
                padding: 8px;
            }}
            
            #landmark-selector optgroup {{
                font-weight: bold;
                color: #1976D2 !important;
                background: #F5F5F5 !important;
            }}
            
            .btn {{
                padding: 8px 12px; /* Compact buttons */
                height: 40px;
                white-space: nowrap;
                flex-shrink: 0;
            }}
            
            .btn:hover {{
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-1px);
            }}
            
            .btn.active {{
                background: linear-gradient(135deg, #1976d2, #2196f3);
                border-color: #64b5f6;
                box-shadow: 0 2px 8px rgba(33, 150, 243, 0.4);
            }}
            
            .btn-undo {{
                background: rgba(255, 152, 0, 0.9) !important;
                border-color: #FF9800;
            }}
            
            .btn-undo:hover {{
                background: rgba(255, 152, 0, 1) !important;
            }}
            
            .btn-danger {{
                background: rgba(244, 67, 54, 0.9) !important;
                border-color: #F44336;
            }}
            
            .btn-danger:hover {{
                background: rgba(244, 67, 54, 1) !important;
            }}
            
            #info {{
                position: absolute;
                top: 60%;
                right: 20px;
                transform: translateY(0); /* Below R label */
                background: rgba(0, 0, 0, 0.75);
                color: white;
                padding: 15px 20px;
                border-radius: 12px;
                font-family: 'Segoe UI', sans-serif;
                font-size: 14px;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
                min-width: 200px;
                backdrop-filter: blur(5px);
                pointer-events: auto; /* Enable dragging */
                z-index: 90;
                cursor: move; /* Show drag cursor */
                user-select: none; /* Prevent text selection while dragging */
            }}
            
            .side-label {{
                position: absolute;
                top: 50%;
                transform: translateY(-50%);
                font-size: 48px;
                font-weight: bold;
                opacity: 0.3;
                pointer-events: none;
                z-index: 80;
                font-family: Arial, sans-serif;
            }}
            
            #label-l {{
                right: 40px;
                color: #4444FF;
            }}
            
            #label-r {{
                left: 40px;
                color: #FF4444;
            }}
            
            #info > div {{
                margin: 6px 0;
            }}
            
            #count {{
                color: #64B5F6;
                font-weight: 600;
                font-size: 14px;
            }}
            
            #suggestion {{
                color: #FFD700;
                font-weight: 600;
                margin-top: 10px;
                padding-top: 10px;
                border-top: 1px solid rgba(255, 255, 255, 0.2);
            }}
            
            #pos {{
                color: #90CAF9;
                font-size: 12px;
            }}
            
            /* === LANDMARK TIP BOX === */
            #landmark-tip {{
                margin-top: 15px;
                padding: 12px;
                background: rgba(33, 150, 243, 0.15);
                border-left: 3px solid #2196F3;
                border-radius: 6px;
                font-size: 12px;
                line-height: 1.5;
                backdrop-filter: blur(5px);
            }}
            
            .tip-title {{
                display: block;
                color: #64B5F6;
                font-weight: bold;
                margin-bottom: 6px;
                font-size: 13px;
            }}
            
            .tip-content {{
                display: block;
                color: #E3F2FD;
                margin-bottom: 6px;
            }}
            
            .tip-action {{
                display: block;
                color: #FFD54F;
                font-style: italic;
            }}
            
            /* === TIP BOX TOGGLE BUTTON === */
            .tip-toggle {{
                position: absolute;
                top: 5px;
                right: 5px;
                width: 24px;
                height: 24px;
                background: rgba(33, 150, 243, 0.3);
                border: 1px solid #2196F3;
                border-radius: 4px;
                color: #64B5F6;
                font-size: 16px;
                font-weight: bold;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.2s;
                z-index: 100;
                user-select: none;
            }}
            
            .tip-toggle:hover {{
                background: rgba(33, 150, 243, 0.5);
                transform: scale(1.1);
            }}
            
            .tip-toggle:active {{
                transform: scale(0.95);
            }}
            
            #landmark-tip.collapsed .tip-content,
            #landmark-tip.collapsed .tip-title,
            #landmark-tip.collapsed .tip-action {{
                display: none;
            }}
            
            #landmark-tip.collapsed {{
                padding: 8px 12px;
                min-height: auto;
            }}
            
            /* === TOUCH-FRIENDLY CSS === */
            /* Prevent text selection during touch */
            canvas {{
                -webkit-user-select: none;
                -moz-user-select: none;
                -ms-user-select: none;
                user-select: none;
                -webkit-touch-callout: none;
                touch-action: manipulation;
            }}
            
            /* Disable default touch highlight */
            * {{
                -webkit-tap-highlight-color: transparent;
            }}
            
            /* Mobile/tablet specific styles */
            @media (hover: none) and (pointer: coarse) {{
                .btn {{
                    min-height: 44px !important;
                    min-width: 44px !important;
                    padding: 10px 14px !important;
                    font-size: 14px !important;
                }}
                
                #landmark-selector {{
                    min-height: 44px !important;
                    font-size: 16px !important;
                }}
                
                #info {{
                    font-size: 13px;
                    padding: 12px 16px;
                    right: 10px;
                }}
                
                #toolbar {{
                    padding: 8px;
                    gap: 6px;
                }}
            }}
            
            /* Touch active states */
            .btn:active {{
                transform: scale(0.95);
                opacity: 0.85;
            }}
            
            #landmark-selector:active {{
                transform: scale(0.98);
            }}
        </style>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/OBJLoader.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/MTLLoader.js"></script>
    </head>
    <body>
        <div id="container">
            <div id="toolbar">
                <select id="landmark-selector">
                    {dropdown_html}
                </select>
                <button class="btn active" id="btn-landmark" onclick="setMode('landmark')">📍 Landmark</button>
                <button class="btn" id="btn-view" onclick="setMode('view')">🔄 View</button>
                <button class="btn" id="btn-measure" onclick="setMode('measure')">📏 Measure</button>
                <button class="btn btn-undo" onclick="deleteLast()">↶ Undo</button>
                <button class="btn" id="btn-labels" onclick="toggleLabels()">👁️ Labels</button>
                <button class="btn" id="btn-connections" onclick="toggleConnections()">🔗 Lines</button>
                <button class="btn btn-reload" onclick="reloadAll()" style="background: linear-gradient(135deg, #00BCD4, #009688) !important;">🔃 Reload</button>
                <button class="btn btn-danger" onclick="clearAll()">🗑️ Clear</button>
                <button class="btn btn-success" onclick="exportLandmarks()">💾 Export</button>
            </div>
            <div id="info">
                <div id="count">Landmarks: 0 / 11</div>
                <div id="pos">Position: -</div>
                <div id="suggestion">💡 Gợi ý: {suggested_key}</div>
                <div id="gm-progress" style="color:#4CAF50; font-size:12px; margin-top:4px;">GM core: 0/11</div>
                <div id="qc-status" style="font-size:12px; margin-top:2px; color:#4CAF50;">✅ QC OK</div>
                
                <!-- Landmark Tip Box -->
                <div id="landmark-tip" style="display: none;">
                    <div class="tip-toggle" id="tip-toggle" onclick="toggleTipBox()" title="Thu gọn/Mở rộng">−</div>
                    <span class="tip-title" id="tip-title"></span>
                    <span class="tip-content" id="tip-content"></span>
                    <span class="tip-action" id="tip-action"></span>
                </div>
            </div>
            <!-- Static L/R Labels -->
            <div id="label-r" class="side-label">R</div>
            <div id="label-l" class="side-label">L</div>
        </div>
        <script>
            let scene, camera, renderer, controls, mesh;
            let mode = 'landmark';
            let pythonLandmarks = {landmarks_json}; // Initial landmarks from Python
            let landmarks = pythonLandmarks; // Current working landmarks

            // --- SỬA LỖI MẤT DỮ LIỆU KHI SYNC ---
            // Nếu Python gửi landmarks rỗng (do chưa sync), hãy nạp từ LocalStorage
            // HOẶC nếu Python đã load từ file project thì ghi đè lên localStorage
            const currentModelName = "{model_name}";
            const lastModelName = localStorage.getItem('hidu_model_name');
            if (currentModelName !== "default_model" && currentModelName !== lastModelName) {{
                console.log("New model uploaded. Clearing old localStorage landmarks.");
                localStorage.removeItem('hidu_landmarks');
                localStorage.setItem('hidu_model_name', currentModelName);
            }}

            if (Object.keys(pythonLandmarks).length === 0) {{
                try {{
                    const cached = localStorage.getItem('hidu_landmarks');
                    if (cached) {{
                        console.log("Restoring from LocalStorage:", cached);
                        landmarks = JSON.parse(cached);
                    }}
                }} catch(e) {{
                    console.warn("Restore failed:", e);
                }}
            }} else {{
                // Python đã có landmarks (có thể từ load project) -> đồng bộ xuống localStorage
                try {{
                    const json = JSON.stringify(landmarks);
                    localStorage.setItem('hidu_landmarks', json);
                    console.log("Synced Python landmarks to LocalStorage:", Object.keys(landmarks).length, "points");
                }} catch(e) {{
                    console.warn("Sync to LocalStorage failed:", e);
                }}
            }}

            // === WEBSOCKET CLIENT ===
            class SimpleWSClient {{
                constructor() {{
                    this.ws = null;
                    this.reconnectAttempts = 0;
                    this.maxReconnectAttempts = 5;
                    this.connected = false;
                    this.reconnectTimeout = null;
                }}
                
                connect() {{
                    const wsUrl = `ws://${{window.location.hostname || 'localhost'}}:{ws_port}`;
                    console.log('🔌 Connecting to WebSocket:', wsUrl);
                    
                    try {{
                        this.ws = new WebSocket(wsUrl);
                        
                        this.ws.onopen = () => {{
                            console.log('✅ WebSocket connected');
                            this.connected = true;
                            this.reconnectAttempts = 0;
                            showToast('Đã kết nối real-time', 'success');
                        }};
                        
                        this.ws.onmessage = (event) => {{
                            const data = JSON.parse(event.data);
                            this.handleMessage(data);
                        }};
                        
                        this.ws.onclose = () => {{
                            console.log('⚠️ WebSocket disconnected');
                            this.connected = false;
                            this.reconnect();
                        }};
                        
                        this.ws.onerror = (error) => {{
                            console.error('❌ WebSocket error:', error);
                            this.connected = false;
                        }};
                    }} catch(e) {{
                        console.error('WebSocket connect error:', e);
                        this.connected = false;
                    }}
                }}
                
                sendLandmarks(landmarksData) {{
                    if (this.connected && this.ws && this.ws.readyState === WebSocket.OPEN) {{
                        this.ws.send(JSON.stringify({{
                            type: 'landmarks_update',
                            data: landmarksData,
                            timestamp: Date.now()
                        }}));
                        return true;
                    }}
                    return false;
                }}
                
                handleMessage(data) {{
                    console.log('📨 Received:', data.type);
                    
                    if (data.type === 'ack') {{
                        console.log('✅ Server acknowledged:', data.count, 'landmarks');
                    }}
                    else if (data.type === 'landmarks_updated' && data.source === 'python') {{
                        // Python gửi landmarks mới (ví dụ: load project)
                        console.log('📥 Updating from Python:', Object.keys(data.data).length, 'landmarks');
                        landmarks = data.data;
                        Object.keys(landmarks).forEach(k => addMarker(k, landmarks[k]));
                        updateCount();
                        if (showConnections) drawConnections();
                    }}
                    else if (data.type === 'sync') {{
                        // Initial sync từ server
                        if (data.data && Object.keys(data.data).length > 0) {{
                            console.log('📥 Initial sync:', Object.keys(data.data).length, 'landmarks');
                            landmarks = data.data;
                            Object.keys(landmarks).forEach(k => addMarker(k, landmarks[k]));
                            updateCount();
                            if (showConnections) drawConnections();
                        }}
                    }}
                }}
                
                reconnect() {{
                    if (this.reconnectAttempts < this.maxReconnectAttempts) {{
                        this.reconnectAttempts++;
                        const delay = 1000 * this.reconnectAttempts;
                        console.log(`🔄 Reconnecting in ${{delay}}ms (${{this.reconnectAttempts}}/${{this.maxReconnectAttempts}})`);
                        
                        if (this.reconnectTimeout) clearTimeout(this.reconnectTimeout);
                        this.reconnectTimeout = setTimeout(() => this.connect(), delay);
                    }} else {{
                        console.log('❌ Max reconnect attempts reached');
                    }}
                }}
            }}
            
            // Khởi tạo WebSocket client
            const wsClient = new SimpleWSClient();
            wsClient.connect();
            
            // Toast notification helper
            function showToast(message, type = 'info', duration = 2500) {{
                const existing = document.getElementById('hidu-toast');
                if (existing) existing.remove();
                
                const colors = {{
                    success: '#4CAF50',
                    error: '#F44336',
                    warning: '#FF9800',
                    info: '#2196F3'
                }};
                
                const toast = document.createElement('div');
                toast.id = 'hidu-toast';
                toast.style.cssText = `
                    position: fixed;
                    bottom: 20px;
                    right: 20px;
                    background: ${{colors[type] || colors.info}};
                    color: white;
                    padding: 12px 24px;
                    border-radius: 8px;
                    z-index: 99999;
                    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                    font-size: 14px;
                    animation: toastSlide 0.3s ease;
                `;
                toast.textContent = message;
                
                // Add animation
                const style = document.createElement('style');
                style.textContent = `
                    @keyframes toastSlide {{
                        from {{ transform: translateX(100%); opacity: 0; }}
                        to {{ transform: translateX(0); opacity: 1; }}
                    }}
                `;
                document.head.appendChild(style);
                
                document.body.appendChild(toast);
                setTimeout(() => toast.remove(), duration);
            }}
            
            // Debounce helper
            let saveTimeout = null;
            
            function debouncedSave() {{
                if (saveTimeout) clearTimeout(saveTimeout);
                saveTimeout = setTimeout(() => {{
                    saveState();
                }}, 300);
            }}

            // Helper lưu trữ - WebSocket first, localStorage fallback
            function saveState() {{
                const json = JSON.stringify(landmarks);
                const count = Object.keys(landmarks).length;
                
                // 1. Gửi qua WebSocket (ưu tiên)
                const wsSent = wsClient.sendLandmarks(landmarks);
                
                if (wsSent) {{
                    console.log(`📤 Sent ${{count}} landmarks via WebSocket`);
                }} else {{
                    console.log('⚠️ WebSocket unavailable, using fallback');
                }}
                
                // 2. Luôn backup vào localStorage
                localStorage.setItem('hidu_landmarks', json);
                
                // 3. Backup vào window objects (cho streamlit_js_eval)
                try {{ 
                    window.parent.__HIDU_LANDMARKS__ = json;
                }} catch(e) {{}}
                
                try {{
                    window.top.__HIDU_LANDMARKS__ = json;
                }} catch(e) {{}}
                
                try {{
                    window.parent.document.body.setAttribute('data-hidu-landmarks', json);
                }} catch(e) {{}}
                
                console.log(`💾 Saved ${{count}} landmarks`);
            }}
            
            // Export landmarks to JSON file
            function exportLandmarks() {{
                if (Object.keys(landmarks).length === 0) {{
                    alert('Chưa có landmarks để export!');
                    return;
                }}
                
                const json = JSON.stringify(landmarks, null, 2);
                const blob = new Blob([json], {{ type: 'application/json' }});
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                
                // Tên file với timestamp
                const now = new Date();
                const timestamp = now.toISOString().replace(/[:.]/g, '-').slice(0, -5);
                a.download = `landmarks_${{timestamp}}.json`;
                
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
                
                console.log(`Exported ${{Object.keys(landmarks).length}} landmarks`);
            }}
            
            // === CAPTURE MULTI-ANGLE SCREENSHOTS ===
            function captureMultiAngleScreenshots() {{
                if (!camera || !renderer || !controls) {{
                    console.warn('Camera/renderer not ready');
                    return null;
                }}
                
                const screenshots = {{}};
                
                // Save current camera state
                const savedPosition = camera.position.clone();
                const savedTarget = controls.target.clone();
                
                // Calculate distance based on model size
                const distance = savedPosition.distanceTo(savedTarget);
                
                // Helper to capture a single view
                function captureView(viewName, posX, posY, posZ) {{
                    camera.position.set(posX, posY, posZ);
                    camera.lookAt(controls.target);
                    controls.update();
                    renderer.render(scene, camera);
                    return renderer.domElement.toDataURL('image/png');
                }}
                
                // Capture Front view (looking from +Y axis, typical medical front view)
                screenshots.front = captureView('front', 
                    controls.target.x, 
                    controls.target.y + distance, 
                    controls.target.z
                );
                
                // Capture Left view (from -X axis, patient's left side)
                screenshots.left = captureView('left', 
                    controls.target.x - distance, 
                    controls.target.y, 
                    controls.target.z
                );
                
                // Capture Right view (from +X axis, patient's right side)
                screenshots.right = captureView('right', 
                    controls.target.x + distance, 
                    controls.target.y, 
                    controls.target.z
                );
                
                // Restore camera position
                camera.position.copy(savedPosition);
                camera.lookAt(controls.target);
                controls.update();
                renderer.render(scene, camera);
                
                // Store in localStorage for Python to retrieve
                const json = JSON.stringify(screenshots);
                try {{
                    localStorage.setItem('hidu_screenshots', json);
                    // Also try parent window localStorage
                    try {{ window.parent.localStorage.setItem('hidu_screenshots', json); }} catch(e) {{}}
                    console.log('📸 Captured 3 screenshots (front, left, right)');
                }} catch(e) {{
                    console.error('Failed to save screenshots:', e);
                }}
                
                return screenshots;
            }}
            
            // Expose to window for external access
            window.captureMultiAngleScreenshots = captureMultiAngleScreenshots;
            
            let colors = {colors_json};
            let markers = {{}};
            let raycaster = new THREE.Raycaster();
            let mouse = new THREE.Vector2();
            let history = [];
            let measurePts = [];
            let measureMarkers = [];
            let labelSprites = {{}};
            let showLabels = true;
            let connectionLines = [];
            let showConnections = {show_connections_js};
            const connections = {connections_json};
            const SCALE = {scale_factor};
            const TOTAL_LANDMARKS = 11;
            const landmarkTips = {landmark_tips_json};
            let currentZoom = 1; // Will be set dynamically based on model size
            
            // === TOUCH HANDLING VARIABLES ===
            let touchStartTime = 0;
            let lastClickTime = 0;
            let lastTouchEnd = 0;
            let longPressTimer = null;
            
            // === DRAGGABLE TIP BOX ===
            let isDragging = false;
            let dragOffsetX = 0;
            let dragOffsetY = 0;
            
            function initDraggable() {{
                const infoBox = document.getElementById('info');
                if (!infoBox) return;
                
                // Load saved position from localStorage
                const savedPos = localStorage.getItem('tipbox_position');
                if (savedPos) {{
                    try {{
                        const pos = JSON.parse(savedPos);
                        infoBox.style.left = pos.x + 'px';
                        infoBox.style.top = pos.y + 'px';
                        infoBox.style.right = 'auto';
                        infoBox.style.transform = 'none';
                    }} catch(e) {{}}
                }}
                
                infoBox.addEventListener('mousedown', function(e) {{
                    isDragging = true;
                    const rect = infoBox.getBoundingClientRect();
                    dragOffsetX = e.clientX - rect.left;
                    dragOffsetY = e.clientY - rect.top;
                    infoBox.style.cursor = 'grabbing';
                }});
                
                document.addEventListener('mousemove', function(e) {{
                    if (!isDragging) return;
                    
                    const newX = e.clientX - dragOffsetX;
                    const newY = e.clientY - dragOffsetY;
                    
                    // Remove right positioning and transform when dragging
                    infoBox.style.left = newX + 'px';
                    infoBox.style.top = newY + 'px';
                    infoBox.style.right = 'auto';
                    infoBox.style.transform = 'none';
                }});
                
                document.addEventListener('mouseup', function() {{
                    if (isDragging) {{
                        isDragging = false;
                        infoBox.style.cursor = 'move';
                        
                        // Save position to localStorage
                        const rect = infoBox.getBoundingClientRect();
                        localStorage.setItem('tipbox_position', JSON.stringify({{
                            x: rect.left,
                            y: rect.top
                        }}));
                    }}
                }});
            }}
            
            // === TOGGLE TIP BOX COLLAPSE ===
            function toggleTipBox() {{
                const tipBox = document.getElementById('landmark-tip');
                const toggleBtn = document.getElementById('tip-toggle');
                
                if (tipBox.classList.contains('collapsed')) {{
                    tipBox.classList.remove('collapsed');
                    toggleBtn.textContent = '−';
                    toggleBtn.title = 'Thu gọn';
                    localStorage.setItem('tipbox_collapsed', 'false');
                }} else {{
                    tipBox.classList.add('collapsed');
                    toggleBtn.textContent = '+';
                    toggleBtn.title = 'Mở rộng';
                    localStorage.setItem('tipbox_collapsed', 'true');
                }}
            }}
            
            // === SHOW TIP FUNCTION ===
            function showTip(key) {{
                const tipBox = document.getElementById('landmark-tip');
                const titleEl = document.getElementById('tip-title');
                const contentEl = document.getElementById('tip-content');
                const actionEl = document.getElementById('tip-action');
                const toggleBtn = document.getElementById('tip-toggle');
                
                if (landmarkTips && landmarkTips[key]) {{
                    const info = landmarkTips[key];
                    titleEl.textContent = info.name || key;
                    contentEl.textContent = info.pos || '';
                    actionEl.textContent = info.tip ? "💡 " + info.tip : '';
                    tipBox.style.display = 'block';
                    
                    // Restore collapsed state from localStorage
                    const isCollapsed = localStorage.getItem('tipbox_collapsed') === 'true';
                    if (isCollapsed) {{
                        tipBox.classList.add('collapsed');
                        toggleBtn.textContent = '+';
                        toggleBtn.title = 'Mở rộng';
                    }} else {{
                        tipBox.classList.remove('collapsed');
                        toggleBtn.textContent = '−';
                        toggleBtn.title = 'Thu gọn';
                    }}
                }} else {{
                    tipBox.style.display = 'none';
                }}
            }}

            function setMode(newMode) {{
                mode = newMode;
                document.querySelectorAll('.btn').forEach(btn => btn.classList.remove('active'));
                document.getElementById('btn-' + newMode).classList.add('active');
                console.log('Mode:', newMode);
            }}
            
            function init() {{
                console.log('🚀 init() called');
                console.log('objData available:', typeof {obj_json});
                console.log('mtlData available:', typeof {mtl_json});
                
                scene = new THREE.Scene();
                scene.background = new THREE.Color(0x0a0e27);
                
                camera = new THREE.PerspectiveCamera(50, window.innerWidth / {height}, 0.1, 1000);
                // Camera position will be set dynamically after model loads
                
                renderer = new THREE.WebGLRenderer({{ antialias: true }});
                renderer.outputEncoding = THREE.sRGBEncoding; // Đã kích hoạt sRGB
                renderer.setSize(window.innerWidth, {height});
                renderer.setPixelRatio(window.devicePixelRatio);
                document.getElementById('container').appendChild(renderer.domElement);
                
                controls = new THREE.OrbitControls(camera, renderer.domElement);
                controls.enableDamping = true;
                controls.dampingFactor = 0.05;
                
                // --- ĐÈN (Vẫn giữ để phòng hờ, nhưng MeshBasicMaterial sẽ bỏ qua chúng) ---
                const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
                scene.add(ambientLight);
                
                const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
                directionalLight.position.set(5, 10, 7.5);
                scene.add(directionalLight);
                
                const hemisphereLight = new THREE.HemisphereLight(0xffffff, 0x444444, 0.4);
                scene.add(hemisphereLight);
                
                console.log('📦 Calling loadModel()...');
                loadModel();
                
                renderer.domElement.addEventListener('click', onClick);
                renderer.domElement.addEventListener('mousemove', onMove);
                document.getElementById('landmark-selector').addEventListener('change', onSelectChange);
                
                // Trigger tip for initial selection
                const initialKey = document.getElementById('landmark-selector').value;
                if(initialKey) showTip(initialKey);
                
                // Initialize draggable tip box
                initDraggable();
                
                // === TOUCH EVENT LISTENERS ===
                // Double-tap prevention on document
                document.addEventListener('touchend', function(e) {{
                    const now = Date.now();
                    if (now - lastTouchEnd <= 300) {{
                        e.preventDefault();
                    }}
                    lastTouchEnd = now;
                }}, {{ passive: false }});
                
                // Touch start - for long press detection
                renderer.domElement.addEventListener('touchstart', function(e) {{
                    touchStartTime = Date.now();
                    longPressTimer = setTimeout(() => {{
                        console.log('Long press detected - can add context menu or mode toggle here');
                    }}, 800);
                }}, {{ passive: false }});
                
                // Touch end - process as click if valid
                renderer.domElement.addEventListener('touchend', function(e) {{
                    if(longPressTimer) {{
                        clearTimeout(longPressTimer);
                        longPressTimer = null;
                    }}
                    
                    const touchDuration = Date.now() - touchStartTime;
                    const now = Date.now();
                    
                    // Prevent double-tap zoom (< 300ms between taps)
                    if (now - lastClickTime < 300) {{
                        e.preventDefault();
                        return;
                    }}
                    lastClickTime = now;
                    
                    // Only process short taps (< 500ms) as clicks
                    if(touchDuration < 500 && mode !== 'view') {{
                        const touch = e.changedTouches[0];
                        const fakeEvent = {{
                            clientX: touch.clientX,
                            clientY: touch.clientY,
                            button: 0
                        }};
                        onClick(fakeEvent);
                    }}
                }}, {{ passive: false }});
                
                // Touch move - update position display
                renderer.domElement.addEventListener('touchmove', function(e) {{
                    if (e.touches && e.touches.length > 0) {{
                        const fakeEvent = {{
                            clientX: e.touches[0].clientX,
                            clientY: e.touches[0].clientY
                        }};
                        onMove(fakeEvent);
                    }}
                }}, {{ passive: true }});
                
                animate();
            }}
            
            function loadModel() {{
                try {{
                    const objData = {obj_json};
                    const mtlData = {mtl_json};
                    
                    console.log('=== DEBUG loadModel ===');
                    console.log('objData type:', typeof objData);
                    console.log('objData length:', objData ? objData.length : 'null');
                    console.log('mtlData type:', typeof mtlData);
                    console.log('mtlData length:', mtlData ? mtlData.length : 'null');
                    
                    if (!objData || objData.length < 10) {{
                        throw new Error('File OBJ không hợp lệ hoặc rỗng. Vui lòng kiểm tra lại file Zip.');
                    }}
                    
                    if (mtlData && mtlData.length > 50) {{
                        const mtlLoader = new THREE.MTLLoader();
                        const materials = mtlLoader.parse(mtlData, '');
                        materials.preload();
                        
                        // --- ĐÂY LÀ ĐOẠN JS ĐÃ SỬA LẠI ĐÚNG CÚ PHÁP ---
                        for (const key in materials.materials) {{
                            const oldMat = materials.materials[key];
                            
                            // ⚠️ REVERT VỀ BASIC MATERIAL ĐỂ TRÁNH SẦN SÙI (GRAINY)
                            // MeshStandardMaterial sẽ bị bóng đổ lên bề mặt lưới scan không phẳng -> sần sùi
                            const newMat = new THREE.MeshBasicMaterial({{
                                map: oldMat.map,
                                color: 0xffffff,
                                side: THREE.DoubleSide
                            }});

                            if (newMat.map) {{
                                newMat.map.encoding = THREE.sRGBEncoding;
                            }}
                            
                            materials.materials[key] = newMat;
                        }}
                        // ----------------------------------------------

                        const objLoader = new THREE.OBJLoader();
                        objLoader.setMaterials(materials);
                        mesh = objLoader.parse(objData);
                    }} else {{
                        console.log('Loading OBJ without MTL (fallback mode)');
                        mesh = new THREE.OBJLoader().parse(objData);
                        mesh.traverse(child => {{
                            if (child instanceof THREE.Mesh) {{
                                // Fallback material nếu không có texture
                                child.material = new THREE.MeshPhongMaterial({{
                                    color: 0xdddddd,
                                    shininess: 30,
                                    side: THREE.DoubleSide,
                                    flatShading: false
                                }});
                            }}
                        }});
                    }}
                    
                    console.log('Mesh loaded, adding to scene...');
                    scene.add(mesh);
                    
                    // === DYNAMIC CAMERA POSITIONING (FIXED) ===
                    const box = new THREE.Box3().setFromObject(mesh);
                    const center = box.getCenter(new THREE.Vector3());
                    mesh.position.sub(center); // Center the model
                    
                    const size = box.getSize(new THREE.Vector3());
                    const maxDim = Math.max(size.x, size.y, size.z);
                    console.log('Model dimensions:', size);
                    console.log('Max dimension:', maxDim);
                    
                    if (maxDim > 0) {{
                        // Dynamically update camera near/far planes to prevent clipping
                        camera.near = Math.max(0.01, maxDim * 0.001);
                        camera.far = Math.max(1000, maxDim * 10.0);
                        camera.updateProjectionMatrix();
                        
                        // Set camera distance based on model size for proper scale
                        currentZoom = maxDim * 2.0;
                        camera.position.set(-0.15, 0, currentZoom); // Slight left shift maintained
                        camera.lookAt(0, 0, 0);
                        controls.target.set(0, 0, 0);
                        console.log('Camera positioned at z:', currentZoom, 'with far plane:', camera.far);
                    }} else {{
                        console.warn("Model size too small, using default camera position");
                        currentZoom = 2;
                        camera.position.set(-0.15, 0, 2);
                    }}
                    
                    Object.keys(landmarks).forEach(k => addMarker(k, landmarks[k]));
                    
                    updateCount();
                    
                    // Vẽ đường nối giữa các landmarks
                    
                    // Vẽ đường nối giữa các landmarks
                    if (showConnections) {{
                        drawConnections();
                    }}
                    
                    // Cập nhật Aesthetic visualizations (E-Line, S-Line, Planes)
                    if (typeof updateAestheticVisualizations === 'function') {{
                        updateAestheticVisualizations();
                    }}
                    
                    console.log('✅ Model loaded successfully!');
                }} catch (e) {{
                    console.error("LoadModel Error:", e);
                    alert("Lỗi tải file 3D: " + e.message);
                }}
            }}
            
            // === ĐỊNH NGHĨA CÁC ĐƯỜNG NỐI (embedded từ landmark_connections.py) ===
            const CONNECTION_RULES = {{
                widths: [
                    ["tr_l", "tr_r", "#FFFF00"],   // Cranial Base Width
                    ["en_l", "en_r", "#FFFF00"],   // Intercanthal Width
                    ["ex_l", "ex_r", "#FFFF00"],   // Outercanthal Width  
                    ["al_l", "al_r", "#FFFF00"],   // Nasal Width
                    ["sbal_l", "sbal_r", "#FFFF00"], // Subnasal Width
                    ["cph_l", "cph_r", "#FFFF00"], // Philtrum Width
                    ["ch_l", "ch_r", "#FFFF00"],   // Labial Fissure Width
                    ["go_l", "go_r", "#FFFF00"],   // Mandibular Width
                    ["zy_l", "zy_r", "#FFFF00"],   // Maximum Facial Width
                    ["ft_l", "ft_r", "#FFFF00"],   // Minimum Frontal Width
                ],
                heights: [
                    ["n", "gn", "#FF1744"],        // Morphological Facial Height
                    ["n", "sn", "#FF1744"],        // Upper Facial Height
                    ["sn", "gn", "#FF1744"],       // Lower Facial Height
                    ["n", "gn", "#FF1744"],       // Morphological Facial Height
                    ["sn", "ls", "#FF1744"],       // Philtrum Length
                    ["sn", "sto", "#FF1744"],      // Upper Lip Height
                    ["sto", "sl", "#FF1744"],      // Lower Lip Height
                    ["ls", "sto", "#FF1744"],      // Upper Vermilion Height
                    ["sto", "li", "#FF1744"],      // Lower Vermilion Height
                    ["li", "sl", "#FF1744"],       // Cutaneous Lower Lip Height
                ],
                depths: [
                    ["n", "tr_l", "#00E5FF"],      // Upper Facial Depth Left
                    ["n", "tr_r", "#00E5FF"],      // Upper Facial Depth Right
                    ["sn", "tr_l", "#00E5FF"],     // Middle Facial Depth Left
                    ["sn", "tr_r", "#00E5FF"],     // Middle Facial Depth Right
                    ["gn", "tr_l", "#00E5FF"],     // Lower Facial Depth Left
                    ["gn", "tr_r", "#00E5FF"],     // Lower Facial Depth Right
                ],
                protrusion_eye: [
                    ["sn", "gn", "#2979FF"],      // Lower Facial Height
                    ["en_l", "ex_l", "#2979FF"],   // Palpebral Fissure Left
                    ["en_r", "ex_r", "#2979FF"],   // Palpebral Fissure Right
                ],
                midline: [
                    ["g", "n", "#FF5722"],         // Glabella → Nasion
                    ["n", "gn", "#FF5722"],       // Nasion → Gnathion  
                    ["gn", "sn", "#FF5722"],      // Gnathion → Subnasale
                    ["sn", "ls", "#FF5722"],       // Subnasale → LS
                    ["ls", "sto", "#FF5722"],      // LS → Stomion
                    ["sto", "li", "#FF5722"],      // Stomion → LI
                    ["li", "sl", "#FF5722"],       // LI → Sublabiale
                    ["sl", "gn", "#FF5722"],       // Sublabiale → Gnathion
                ],
                facial_frame: [
                    ["ft_l", "zy_l", "#7C4DFF"],   // Trán → Gò má trái
                    ["ft_r", "zy_r", "#7C4DFF"],   // Trán → Gò má phải
                    ["zy_l", "go_l", "#7C4DFF"],   // Gò má → Hàm trái
                    ["zy_r", "go_r", "#7C4DFF"],   // Gò má → Hàm phải
                    ["go_l", "gn", "#7C4DFF"],     // Hàm trái → Cằm
                    ["go_r", "gn", "#7C4DFF"],     // Hàm phải → Cằm
                    ["go_l", "tr_l", "#7C4DFF"],   // Hàm → Tai trái
                    ["go_r", "tr_r", "#7C4DFF"],   // Hàm → Tai phải
                ]
            }};
            
            // === FUNCTION VẼ ĐƯỜNG NỐI GIỮA CÁC LANDMARKS ===
            function drawConnections() {{
                // Xóa các đường nối cũ
                connectionLines.forEach(line => {{
                    scene.remove(line);
                    if (line.geometry) line.geometry.dispose();
                    if (line.material) line.material.dispose();
                }});
                connectionLines = [];
                
                // Duyệt qua tất cả các nhóm connection
                Object.keys(CONNECTION_RULES).forEach(groupName => {{
                    const rules = CONNECTION_RULES[groupName];
                    
                    rules.forEach(rule => {{
                        const p1 = rule[0];
                        const p2 = rule[1];
                        const color = rule[2];
                        
                        // Chỉ vẽ nếu CẢ HAI điểm đều đã được chấm
                        if (landmarks[p1] && landmarks[p2]) {{
                            const coords1 = landmarks[p1];
                            const coords2 = landmarks[p2];
                            
                            const points = [
                                new THREE.Vector3(coords1[0], coords1[1], coords1[2]),
                                new THREE.Vector3(coords2[0], coords2[1], coords2[2])
                            ];
                            
                            const geometry = new THREE.BufferGeometry().setFromPoints(points);
                            const material = new THREE.LineBasicMaterial({{
                                color: new THREE.Color(color),
                                linewidth: 2,
                                opacity: 0.9,
                                transparent: true
                            }});
                            
                            const line = new THREE.Line(geometry, material);
                            line.userData.isConnection = true;
                            line.userData.group = groupName;
                            line.userData.p1 = p1;
                            line.userData.p2 = p2;
                            scene.add(line);
                            connectionLines.push(line);
                        }}
                    }});
                }});
                
                console.log(`🔗 Drew ${{connectionLines.length}} connections`);
            }}
            
            // ========================================================================
            // AESTHETIC ANALYSIS VISUALIZATION - Auto-generated code
            // ========================================================================
            {aesthetic_js}
            
            // Toggle đường nối
            function toggleConnections() {{
                showConnections = !showConnections;
                const btn = document.getElementById('btn-connections');
                if (btn) {{
                    btn.style.opacity = showConnections ? '1' : '0.5';
                    btn.innerHTML = showConnections ? '🔗 Lines' : '⛓️ Lines';
                }}
                
                // Nếu bật lên mà chưa có lines nào thì vẽ mới
                if (showConnections && connectionLines.length === 0) {{
                    drawConnections();
                }} else {{
                    connectionLines.forEach(line => {{
                        line.visible = showConnections;
                    }});
                }}
            }}
            
            function onClick(e) {{
                if (mode === 'view') return;
                
                const rect = renderer.domElement.getBoundingClientRect();
                mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
                
                raycaster.setFromCamera(mouse, camera);
                const hits = raycaster.intersectObject(mesh, true);
                
                if (hits.length > 0) {{
                    const p = hits[0].point;
                    if (mode === 'landmark') {{
                        handleLandmark(p);
                    }} else if (mode === 'measure') {{
                        handleMeasure(p);
                    }}
                }}
            }}
            
            function handleLandmark(p) {{
                const selector = document.getElementById('landmark-selector');
                const key = selector.value;
                
                if (!key) {{
                    alert('Vui lòng chọn landmark từ dropdown!');
                    return;
                }}
                
                history.push({{
                    key: key,
                    old: landmarks[key] ? [...landmarks[key]] : null
                }});
                
                landmarks[key] = [p.x, p.y, p.z];
                addMarker(key, landmarks[key]);
                updateCount();
                saveState();
                
                // Cập nhật đường nối khi landmark thay đổi
                if (showConnections) {{
                    drawConnections();
                }}
                
                // Cập nhật Aesthetic visualizations (E-Line, S-Line, Planes)
                if (typeof updateAestheticVisualizations === 'function') {{
                    updateAestheticVisualizations();
                }}
                
                // Cập nhật text nút ĐỒNG BỘ
                const btnText = document.getElementById('sync-btn-text');
                if(btnText) {{
                    btnText.innerText = `🔄 ĐỒNG BỘ (${{Object.keys(landmarks).length}})`;
                }}
                
                autoSelectNext(key);
            }}
            
            function addLabel(text, x, y, z, colorStr) {{
                const canvas = document.createElement('canvas');
                const ctx = canvas.getContext('2d');
                canvas.width = 256;
                canvas.height = 256;
                
                ctx.font = "Bold 160px Arial";
                ctx.fillStyle = colorStr;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(text, 128, 128);
                
                ctx.lineWidth = 4;
                ctx.strokeStyle = 'rgba(0, 0, 0, 0.5)';
                ctx.strokeText(text, 128, 128);
                
                const texture = new THREE.CanvasTexture(canvas);
                const spriteMaterial = new THREE.SpriteMaterial({{ 
                    map: texture,
                    transparent: true,
                    opacity: 0.9,
                    depthTest: false
                }});
                
                const sprite = new THREE.Sprite(spriteMaterial);
                sprite.position.set(x, y, z);
                sprite.scale.set(0.4, 0.4, 0.4);
                scene.add(sprite);
            }}
            
            function autoSelectNext(currentKey) {{
                console.log('🎯 Auto-select after:', currentKey);
                
                const workflow = [
                    ['g', 'n', 'prn', 'sn', 'gn'],
                    ['zy_l', 'zy_r'],
                    ['ex_l', 'ex_r'],
                    ['go_l', 'go_r']
                ];
                
                const pairs = [
                    ['zy_l', 'zy_r'], ['ex_l', 'ex_r'], ['go_l', 'go_r']
                ];
                
                // Priority 1: Symmetric pairs
                for (let [left, right] of pairs) {{
                    if (currentKey === left && !landmarks[right]) {{
                        selectLandmark(right);
                        return true;
                    }}
                    if (currentKey === right && !landmarks[left]) {{
                        selectLandmark(left);
                        return true;
                    }}
                }}
                
                // Priority 2: Continue workflow
                for (let step of workflow) {{
                    const idx = step.indexOf(currentKey);
                    if (idx !== -1) {{
                        for (let i = idx + 1; i < step.length; i++) {{
                            if (!landmarks[step[i]]) {{
                                selectLandmark(step[i]);
                                return true;
                            }}
                        }}
                    }}
                }}
                
                // Priority 3: Next step
                for (let step of workflow) {{
                    for (let key of step) {{
                        if (!landmarks[key]) {{
                            selectLandmark(key);
                            return true;
                        }}
                    }}
                }}
                
                console.log('🎉 All done!');
                return false;
            }}
            
            function selectLandmark(key) {{
                const selector = document.getElementById('landmark-selector');
                selector.value = key;
                document.getElementById('suggestion').innerHTML = `💡 Gợi ý: <span style="color:#4CAF50">${{key}}</span>`;
                showTip(key);
            }}
            
            function onSelectChange(e) {{
                const key = e.target.value;
                if (key) {{
                    document.getElementById('suggestion').innerHTML = `💡 Gợi ý: <span style="color:#4CAF50">${{key}}</span>`;
                    showTip(key);
                }}
            }}
            
            function handleMeasure(p) {{
                measurePts.push(p);
                
                // Dynamic marker size based on zoom (same as 3d.py)
                const markerSize = currentZoom * 0.0008;
                const marker = new THREE.Mesh(
                    new THREE.SphereGeometry(markerSize, 16, 16),
                    new THREE.MeshBasicMaterial({{ color: measurePts.length === 1 ? 0xFF0000 : 0x00FF00 }})
                );
                marker.position.copy(p);
                scene.add(marker);
                measureMarkers.push(marker);
                
                if (measurePts.length === 2) {{
                    const dist = measurePts[0].distanceTo(measurePts[1]) * SCALE;
                    alert(`Khoảng cách: ${{dist.toFixed(2)}} mm`);
                    
                    const line = new THREE.Line(
                        new THREE.BufferGeometry().setFromPoints(measurePts),
                        new THREE.LineBasicMaterial({{ color: 0xFFFF00, linewidth: 2 }})
                    );
                    scene.add(line);
                    measureMarkers.push(line);
                    
                    setTimeout(() => {{
                        measureMarkers.forEach(m => scene.remove(m));
                        measureMarkers = [];
                        measurePts = [];
                    }}, 5000);
                }}
            }}
            
            function addMarker(k, coords) {{
                if (markers[k]) {{
                    scene.remove(markers[k]);
                }}
                
                // Dynamic marker size based on zoom (same as 3d.py)
                const markerSize = currentZoom * 0.0008;
                const geo = new THREE.SphereGeometry(markerSize, 16, 16);
                const mat = new THREE.MeshBasicMaterial({{ color: colors[k] || '#FFFFFF' }});
                const sphere = new THREE.Mesh(geo, mat);
                sphere.position.set(coords[0], coords[1], coords[2]);
                scene.add(sphere);
                markers[k] = sphere;
                
                // Add label
                if (labelSprites[k]) {{
                    scene.remove(labelSprites[k]);
                }}
                const label = createLandmarkLabel(k, coords[0], coords[1] + 0.005, coords[2]);
                label.visible = showLabels;
                scene.add(label);
                labelSprites[k] = label;
            }}
            
            function createLandmarkLabel(text, x, y, z) {{
                const canvas = document.createElement('canvas');
                const ctx = canvas.getContext('2d');
                canvas.width = 128; // Smaller than L/R labels
                canvas.height = 64;
                
                ctx.font = "Bold 40px Arial";
                ctx.fillStyle = "#FFFFFF";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                // Add background for readability
                ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
                ctx.roundRect(14, 12, 100, 40, 10);
                ctx.fill();
                
                ctx.fillStyle = "#FFFFFF";
                ctx.fillText(text, 64, 32);
                
                const texture = new THREE.CanvasTexture(canvas);
                const spriteMaterial = new THREE.SpriteMaterial({{ 
                    map: texture,
                    transparent: true,
                    depthTest: false
                }});
                
                // Dynamic label size based on zoom (same as 3d.py) - increased 30%
                const labelScale = currentZoom * 0.05;
                const sprite = new THREE.Sprite(spriteMaterial);
                sprite.position.set(x, y, z);
                sprite.scale.set(labelScale, labelScale * 0.5, labelScale);
                return sprite;
            }}
            
            function toggleLabels() {{
                showLabels = !showLabels;
                const btn = document.getElementById('btn-labels');
                btn.style.opacity = showLabels ? '1' : '0.5';
                btn.innerHTML = showLabels ? '👁️ Labels' : '🙈 Labels';
                
                Object.values(labelSprites).forEach(s => s.visible = showLabels);
            }}
            
            function deleteLast() {{
                if (history.length === 0) {{
                    alert('Không có gì để xóa!');
                    return;
                }}
                
                const last = history.pop();
                
                // 1. Khôi phục tọa độ và marker
                if (last.old) {{
                    landmarks[last.key] = last.old;
                    addMarker(last.key, last.old);
                }} else {{
                    delete landmarks[last.key];
                    if (markers[last.key]) {{
                        scene.remove(markers[last.key]);
                        delete markers[last.key];
                    }}
                    if (labelSprites[last.key]) {{
                        scene.remove(labelSprites[last.key]);
                        delete labelSprites[last.key];
                    }}
                }}
                
                // 2. ✅ FIX: Khôi phục dropdown selector về điểm mốc vừa undo
                const selector = document.getElementById('landmark-selector');
                selector.value = last.key;
                
                // 3. ✅ FIX: Cập nhật gợi ý hiển thị
                document.getElementById('suggestion').innerHTML = 
                    `💡 Gợi ý: <span style="color:#FF9800">${{last.key}}</span> (đã undo)`;
                
                // 4. Cập nhật đường nối
                if (showConnections) {{
                    drawConnections();
                }}
                
                // 5. Cập nhật count và lưu state
                updateCount();
                saveState();
                
                showToast(`↶ Đã undo: ${{last.key}}`, 'warning', 2000);
            }}
            
            function clearAll() {{
                if (!confirm('Xóa tất cả landmarks?')) return;
                
                Object.keys(markers).forEach(k => scene.remove(markers[k]));
                Object.keys(labelSprites).forEach(k => scene.remove(labelSprites[k]));
                markers = {{}};
                labelSprites = {{}};
                landmarks = {{}};
                history = [];
                
                // Clear connections
                connectionLines.forEach(line => {{
                    scene.remove(line);
                    if (line.geometry) line.geometry.dispose();
                    if (line.material) line.material.dispose();
                }});
                connectionLines = [];
                
                updateCount();
                saveState(); // Sync to WebSocket + localStorage
                showToast('Đã xóa tất cả landmarks', 'warning');
            }}
            
            // === RELOAD ALL: Reset toàn bộ landmarks và metrics ===
            function reloadAll() {{
                if (!confirm('Reload toàn bộ? Điều này sẽ xóa tất cả landmarks và reset metrics.')) return;
                
                // 1. Xóa tất cả markers hiện tại
                Object.keys(markers).forEach(k => scene.remove(markers[k]));
                Object.keys(labelSprites).forEach(k => scene.remove(labelSprites[k]));
                markers = {{}};
                labelSprites = {{}};
                
                // 2. Xóa connections
                connectionLines.forEach(line => {{
                    scene.remove(line);
                    if (line.geometry) line.geometry.dispose();
                    if (line.material) line.material.dispose();
                }});
                connectionLines = [];
                
                // 3. Reset landmarks object
                landmarks = {{}};
                history = [];
                
                // 4. Clear all storage
                localStorage.removeItem('hidu_landmarks');
                sessionStorage.removeItem('hidu_landmarks');
                
                try {{
                    window.parent.__HIDU_LANDMARKS__ = null;
                    window.top.__HIDU_LANDMARKS__ = null;
                }} catch(e) {{}}
                
                // 5. Notify WebSocket server to clear
                if (wsClient.connected && wsClient.ws && wsClient.ws.readyState === WebSocket.OPEN) {{
                    wsClient.ws.send(JSON.stringify({{
                        type: 'landmarks_update',
                        data: {{}},
                        timestamp: Date.now(),
                        action: 'reload'
                    }}));
                }}
                
                // 6. Update UI
                updateCount();
                
                // 7. Reset dropdown selection
                document.getElementById('landmark-selector').selectedIndex = 0;
                document.getElementById('suggestion').innerHTML = '💡 Gợi ý: <span style="color:#FFD700">n</span>';
                
                showToast('🔃 Đã reload - Metrics đã reset!', 'success', 3000);
                console.log('🔃 Full reload completed');
            }}
            
            function updateCount() {{
                const count = Object.keys(landmarks).length;
                const percent = ((count / TOTAL_LANDMARKS) * 100).toFixed(0);
                document.getElementById('count').innerHTML = 
                    `Landmarks: <span style="color:#4CAF50">${{count}}</span> / ${{TOTAL_LANDMARKS}} (${{percent}}%)`;

                // Update GM progress
                updateGMProgress();
                // Update QC status
                updateQCStatus();
            }}

            // === GM PROGRESS TRACKING ===
            const GM_PRIORITY = ['g', 'n', 'prn', 'sn', 'gn',
                                 'zy_l', 'zy_r',
                                 'ex_l', 'ex_r',
                                 'go_l', 'go_r'];

            function updateGMProgress() {{
                const gm_done = GM_PRIORITY.filter(k => landmarks[k]).length;
                const el = document.getElementById('gm-progress');
                if (el) {{
                    el.textContent = `GM core: ${{gm_done}}/${{GM_PRIORITY.length}}`;
                    el.style.color = gm_done >= GM_PRIORITY.length ? '#4CAF50' :
                                     gm_done >= 4 ? '#FFD700' : '#90CAF9';
                }}
            }}

            // === QC STATUS INDICATOR ===
            function updateQCStatus() {{
                const bilateral_pairs = [['zy_l','zy_r'],['ex_l','ex_r'],['go_l','go_r']];
                let qc_issues = [];

                bilateral_pairs.forEach(([l, r]) => {{
                    if (landmarks[l] && landmarks[r]) {{
                        const lx = Math.abs(landmarks[l][0]);
                        const rx = Math.abs(landmarks[r][0]);
                        const ratio = Math.abs(lx - rx) / ((lx + rx) / 2);
                        if (ratio > 0.3) {{
                            qc_issues.push(`${{l}}/${{r}}: ${{(ratio*100).toFixed(0)}}%`);
                        }}
                    }}
                }});

                const qcEl = document.getElementById('qc-status');
                if (qcEl) {{
                    if (qc_issues.length === 0) {{
                        qcEl.innerHTML = '✅ QC OK';
                        qcEl.style.color = '#4CAF50';
                    }} else {{
                        qcEl.innerHTML = `⚠ QC: ${{qc_issues[0]}}`;
                        qcEl.style.color = '#FF9800';
                    }}
                }}
            }}
            
            function onMove(e) {{
                // Support both mouse and touch events
                const clientX = e.clientX || (e.touches && e.touches[0] && e.touches[0].clientX);
                const clientY = e.clientY || (e.touches && e.touches[0] && e.touches[0].clientY);
                
                if (!clientX || !clientY) return;
                
                const rect = renderer.domElement.getBoundingClientRect();
                mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1;
                mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1;
                
                raycaster.setFromCamera(mouse, camera);
                const hits = raycaster.intersectObject(mesh, true);
                
                if (hits.length > 0) {{
                    const p = hits[0].point;
                    document.getElementById('pos').textContent = 
                        `Position: (${{p.x.toFixed(3)}}, ${{p.y.toFixed(3)}}, ${{p.z.toFixed(3)}})`;
                }}
            }}
            
            function animate() {{
                requestAnimationFrame(animate);
                controls.update();
                renderer.render(scene, camera);
            }}
            
            init();
        </script>
    </body>
    </html>
    """
    
    components.html(html, height=height)
def calculate_measurements(landmarks, scale_factor):
    calc = MeasurementCalculator(scale_factor)
    return calc.get_metrics_by_group(landmarks)

def calculate_angles(landmarks):
    calc = AngleCalculator()
    return calc.calculate_all_angles(landmarks)

with st.sidebar:
    st.title("🏥 HIDU Anthropometry")
    st.caption("Hệ thống Nhân trắc học Khuôn mặt")
    
    tab1, tab2, tab3 = st.tabs(["👤 Bệnh Nhân", "💾 Dự Án", "🔬 Nhóm Mẫu"])
    
    with tab1:
        st.subheader("Thông Tin")
        
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.patient_info["full_name"] = st.text_input(
                "Họ tên", 
                value=st.session_state.patient_info["full_name"]
            )
            st.session_state.patient_info["age"] = st.number_input(
                "Tuổi", 
                0, 150, 
                st.session_state.patient_info["age"]
            )
        
        with col2:
            st.session_state.patient_info["gender"] = st.selectbox(
                "Giới tính", 
                ["Nam", "Nữ", "Khác"],
                index=["Nam", "Nữ", "Khác"].index(st.session_state.patient_info["gender"])
            )
            st.session_state.patient_info["ethnicity"] = st.text_input(
                "Dân tộc", 
                value=st.session_state.patient_info["ethnicity"]
            )
        
        st.session_state.patient_info["patient_id"] = st.text_input(
            "Mã BN", 
            value=st.session_state.patient_info["patient_id"]
        )
        
        st.divider()
        uploaded_file = st.file_uploader("📂 File 3D (.zip)", type="zip")
        
        st.divider()
        st.subheader("🔧 Hiệu chuẩn")
        st.caption("Đo một khoảng cách trên mô hình 3D và nhập giá trị thực tế")
        col1, col2 = st.columns(2)
        with col1:
            v_dist = st.number_input("Virtual (3D)", format="%.6f", value= 0.1, 
                                     help="Khoảng cách đo được trong viewer 3D")
        with col2:
            r_dist = st.number_input("Real (mm)", value=20.0,
                                     help="Khoảng cách thực tế bằng mm")
        
        if st.button("⚡ Apply", use_container_width=True):
            if v_dist > 0:
                # Scaniverse thường xuất file ở đơn vị mét
                # Nếu virtual value < 1, có thể đang ở mét → cần nhân 1000
                raw_scale = r_dist / v_dist
                
                # Auto-detect: Nếu scale factor quá lớn (>500), có thể đã ở mm
                # Nếu virtual < 1, có thể đang ở mét
                if v_dist < 1.0:
                    st.info("💡 Phát hiện đơn vị có thể là mét")
                    
                st.session_state.scale_factor = raw_scale
                st.success(f"✅ Scale factor: {st.session_state.scale_factor:.4f}")
                st.caption(f"Công thức: {r_dist} mm / {v_dist} = {raw_scale:.4f}")
            else:
                st.error("Virtual phải > 0")

        
        
        # === REALTIME MEASUREMENT PROGRESS ===
        st.divider()
        with st.expander("📊 Trạng thái đo đạc", expanded=False):
            from core.config import MetricsConfig
            
            landmarks_set = set(st.session_state.landmarks.keys())
            total_metrics = len(MetricsConfig.METRICS)
            ready_count = 0
            
            # Group metrics by type
            metric_groups = {}
            for key, (name, metric_type, points) in MetricsConfig.METRICS.items():
                if metric_type not in metric_groups:
                    metric_groups[metric_type] = []
                
                has_all = all(p in landmarks_set for p in points)
                if has_all:
                    ready_count += 1
                
                missing = [p for p in points if p not in landmarks_set]
                metric_groups[metric_type].append({
                    "key": key,
                    "name": name,
                    "ready": has_all,
                    "missing": missing
                })
            
            # Show progress bar
            progress_pct = (ready_count / total_metrics * 100) if total_metrics > 0 else 0
            st.progress(ready_count / total_metrics if total_metrics > 0 else 0)
            st.caption(f"**{ready_count}/{total_metrics}** metrics sẵn sàng ({progress_pct:.0f}%)")
            
            # Show by group
            for group_name, metrics in metric_groups.items():
                ready_in_group = sum(1 for m in metrics if m["ready"])
                st.markdown(f"**{group_name}** ({ready_in_group}/{len(metrics)})")
                
                for m in metrics:
                    if m["ready"]:
                        st.markdown(f"  ✅ {m['name']}")
                    else:
                        missing_str = ", ".join(m["missing"])
                        st.markdown(f"  ⭕ {m['name']} - *thiếu: {missing_str}*")
    
    # === AESTHETIC CONTROLS (collapsible) ===
    with st.sidebar:
        aesthetic_settings = render_aesthetic_controls()
        st.session_state.aesthetic_settings = aesthetic_settings
        render_websocket_status()

    # === SIDEBAR TAB 3: NHÓM MẪu ===
    with tab3:
        from gm.gm_tab import render_sample_manager_sidebar
        render_sample_manager_sidebar()
    
    with tab2:
        if st.button("💾 Lưu Dự Án", use_container_width=True):
            data = {
                "version": "2.1",
                "created_at": datetime.now().isoformat(),
                "patient_info": st.session_state.patient_info,
                "scale_factor": st.session_state.scale_factor,
                "landmarks": st.session_state.landmarks
            }
            json_str = json.dumps(data, indent=2, ensure_ascii=False)
            pid = st.session_state.patient_info.get('patient_id', 'unknown')
            fname = f"hidu_{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            st.download_button(
                "⬇️ Tải về", 
                json_str, 
                file_name=fname, 
                mime="application/json", 
                use_container_width=True
            )
        
        st.divider()
        uploaded_proj = st.file_uploader("📁 Tải Dự Án / Landmarks", type="json", help="Chấp nhận cả file project (hidu_*.json) và landmarks (landmarks_*.json)")
        if uploaded_proj:
            try:
                data = json.load(uploaded_proj)
                
                # Auto-detect file type
                if "version" in data or "patient_info" in data:
                    # Full project file
                    st.session_state.patient_info = data.get("patient_info", st.session_state.patient_info)
                    loaded_landmarks = data.get("landmarks", {})
                    st.session_state.scale_factor = data.get("scale_factor", 1.0)
                    
                    landmark_count = len(loaded_landmarks)
                    patient_name = st.session_state.patient_info.get('full_name', 'Unknown')
                    st.success(f"✅ Đã tải dự án: {patient_name} ({landmark_count} điểm mốc)")
                else:
                    # Direct landmarks file (from Export button)
                    loaded_landmarks = data
                    landmark_count = len(loaded_landmarks)
                    st.success(f"✅ Đã import {landmark_count} landmarks!")
                    
                    # Auto-celebrate if 10+
                    if landmark_count >= 10:
                        if not st.session_state.get('celebration_shown', False):
                            st.balloons()
                            st.session_state.celebration_shown = True
                        st.success("🎉 Hoàn thành! Tải PDF bên dưới.")
                
                # Apply landmarks and trigger recalculation
                st.session_state.landmarks = loaded_landmarks
                st.session_state.last_landmarks_hash = None  # Force recalculation
                auto_calculate_metrics()
                st.rerun()
                
            except json.JSONDecodeError:
                st.error("❌ File không phải là JSON hợp lệ!")
            except Exception as e:
                st.error(f"❌ Lỗi: {e}")

if uploaded_file:
    if (st.session_state.obj_data is None or 
        uploaded_file.name != st.session_state.get('last_file_name', '')):
        
        with st.spinner("🔄 Đang tải mô hình 3D..."):
            obj, mtl, err = process_3d_model(uploaded_file)
        
        if err:
            st.error(err)
        else:
            st.session_state.obj_data = obj
            st.session_state.mtl_data = mtl
            st.session_state.last_file_name = uploaded_file.name
            
            # CLEAR landmarks and states for new model
            st.session_state.landmarks = {}
            st.session_state.last_landmarks_hash = None
            st.session_state.celebration_shown = False
            
            try:
                from websocket_server_improved import get_server
                get_server().clear_landmarks()
            except Exception:
                pass
            
            # Debug info
            st.success(f"✅ Đã load file: {uploaded_file.name}")
            with st.expander("🐛 Debug Info", expanded=False):
                st.write(f"**OBJ Data:** {'✅ OK' if obj and len(obj) > 100 else '❌ NULL/EMPTY'}")
                if obj:
                    st.write(f"  - Dung lượng: {len(obj):,} bytes")
                st.write(f"**MTL Data:** {'✅ OK' if mtl and len(mtl) > 10 else '⚠️ None (sẽ dùng màu mặc định)'}")
                if mtl:
                    st.write(f"  - Dung lượng: {len(mtl):,} bytes")
    
    suggestion = st.session_state.suggester.get_next_suggestion(st.session_state.landmarks)

    if st.session_state.obj_data:
        render_viewer(
            st.session_state.obj_data,
            st.session_state.mtl_data,
            st.session_state.scale_factor,
            st.session_state.landmarks,
            LANDMARK_COLORS,
            suggestion,
            height=750,
            aesthetic_settings=st.session_state.get('aesthetic_settings', {}),
            aesthetic_analysis=st.session_state.get('aesthetic_analysis', {}),
            model_name=uploaded_file.name if uploaded_file else "default_model"
        )
        
        st.divider()
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        # SECTION: Nút Hoàn Thành & Xuất PDF
        with col1:
            # Nút "HOÀN THÀNH" lớn, màu xanh Primary
            if st.button("✅ HOÀN THÀNH & XUẤT PDF", use_container_width=True, type="primary"):
                synced = False
                new_landmarks = {}
                
                # === ƯU TIÊN 1: Lấy từ WebSocket Server (real-time) ===
                ws_landmarks = ws_server.get_landmarks()
                if ws_landmarks:
                    new_landmarks = ws_landmarks
                    synced = True
                    st.toast("📡 Đồng bộ từ WebSocket", icon="✅")
                
                # === ƯU TIÊN 2: Fallback - lấy từ localStorage via JS ===
                if not synced:
                    try:
                        js_cmd = "localStorage.getItem('hidu_landmarks') || window.parent.__HIDU_LANDMARKS__ || null"
                        data_from_js = streamlit_js_eval(
                            js_expressions=js_cmd,
                            want_output=True,
                            key=f"sync_{datetime.now().timestamp()}"
                        )
                        
                        if data_from_js and data_from_js != "null":
                            new_landmarks = json.loads(data_from_js)
                            synced = True
                            st.toast("💾 Đồng bộ từ localStorage", icon="✅")
                    except Exception as e:
                        st.warning(f"⚠️ Lỗi đọc localStorage: {e}")
                
                # === XỬ LÝ KẾT QUẢ ===
                if synced and new_landmarks:
                    st.session_state.landmarks = new_landmarks
                    st.session_state.last_landmarks_hash = None  # Force recalc
                    
                    # Cập nhật WebSocket server (đồng bộ 2 chiều)
                    ws_server.set_landmarks(new_landmarks)
                    
                    auto_calculate_metrics()
                    count = len(new_landmarks)
                    
                    # Hiệu ứng + Thông báo
                    if count >= 11:
                        if not st.session_state.get('celebration_shown', False):
                            st.balloons()
                            st.session_state.celebration_shown = True
                        st.success(f"🎉 Hoàn thành {count}/11 điểm! PDF sẵn sàng.")
                    else:
                        st.info(f"📊 Đã đồng bộ {count} điểm. Tiếp tục hoặc tải PDF.")
                    
                    st.rerun()
                else:
                    if len(st.session_state.landmarks) > 0:
                        st.info(f"ℹ️ Sử dụng {len(st.session_state.landmarks)} điểm hiện có.")
                    else:
                        st.warning("⚠️ Chưa có landmarks. Hãy chấm điểm trước.")
        
        with col2:
            total_lm = sum(len(g) for g in LANDMARKS_CONFIG.values())
            marked = len(st.session_state.landmarks)
            st.metric("Đã chấm", f"{marked}/{total_lm}")
        
        with col3:
            progress = (marked / total_lm * 100) if total_lm > 0 else 0
            st.metric("Hoàn thành", f"{progress:.0f}%")
        
        # === NÚT CHỤP ẢNH 3 GÓC ===
        col_capture, col_spacer2 = st.columns([1, 3])
        with col_capture:
            if st.button("📸 Chụp 3 góc cho PDF", use_container_width=True):
                try:
                    # Synchronous JS to capture screenshots from iframe
                    js_capture = """
                    (function() {
                        try {
                            // Find the viewer iframe
                            const iframes = document.querySelectorAll('iframe');
                            for (let iframe of iframes) {
                                try {
                                    const iframeWindow = iframe.contentWindow;
                                    if (iframeWindow && iframeWindow.captureMultiAngleScreenshots) {
                                        iframeWindow.captureMultiAngleScreenshots();
                                        // Wait a bit and get the result
                                        const result = iframeWindow.localStorage.getItem('hidu_screenshots');
                                        if (result) {
                                            // Also save to parent localStorage
                                            localStorage.setItem('hidu_screenshots', result);
                                            return result;
                                        }
                                    }
                                } catch(e) {}
                            }
                            // Fallback: try direct localStorage
                            return localStorage.getItem('hidu_screenshots');
                        } catch(e) {
                            return null;
                        }
                    })()
                    """
                    screenshots_json = streamlit_js_eval(
                        js_expressions=js_capture,
                        want_output=True,
                        key=f"capture_{datetime.now().timestamp()}"
                    )
                    if screenshots_json and screenshots_json != "null":
                        st.session_state.screenshot_images = json.loads(screenshots_json)
                        st.success("📸 Đã chụp 3 ảnh: Front, Left, Right!")
                    else:
                        st.warning("⚠️ Chưa chụp được. Bấm một điểm trên model rồi thử lại.")
                except Exception as e:
                    st.error(f"Lỗi: {e}")
        
        # === AUTO-CALCULATE METRICS ===
        # This runs on every page load and detects landmark changes
        metrics_changed = auto_calculate_metrics()
        
        # === AESTHETIC ANALYSIS ===
        if len(st.session_state.landmarks) >= 5:
            try:
                st.session_state.aesthetic_analysis = st.session_state.aesthetic_analyzer.analyze_profile(
                    st.session_state.landmarks,
                    st.session_state.scale_factor
                )
            except Exception as e:
                print(f"Error in aesthetic analysis: {e}")
                st.session_state.aesthetic_analysis = {}
        
        # Chỉ hiển thị kết quả khi đã có dữ liệu landmarks trong Python
        if len(st.session_state.landmarks) >= 2:
            st.divider()
            
            # === ĐẶC BIỆT: HIỆU ỨNG VÀ AUTO-PDF KHI ĐỦ 11 ĐIỂM ===
            landmark_count = len(st.session_state.landmarks)
            if landmark_count >= 11:
                # Hiệu ứng celebration (chỉ hiện 1 lần)
                if not st.session_state.get('celebration_shown', False):
                    st.balloons()
                    st.session_state.celebration_shown = True
                
                st.success(f"🎉 **HOÀN THÀNH!** Đã chấm đủ {landmark_count}/11 điểm mốc!")
                
                # Auto-generate PDF và hiển thị nổi bật
                calc_engine = MeasurementCalculator(st.session_state.scale_factor)
                flat_measurements = calc_engine.calculate_all(st.session_state.landmarks)
                angles_results = calculate_angles(st.session_state.landmarks)
                
                pdf_gen = PDFReportGenerator()
                try:
                    pdf_bytes = pdf_gen.generate_full_report(
                        patient_info=st.session_state.patient_info,
                        landmarks=st.session_state.landmarks,
                        distances=flat_measurements,
                        angles=angles_results,
                        scale_factor=st.session_state.scale_factor,
                        screenshots=st.session_state.get('screenshot_images')
                    )
                    
                    st.download_button(
                        label="📥 TẢI BÁO CÁO PDF NGAY",
                        data=pdf_bytes,
                        file_name=f"HIDU_Report_{st.session_state.patient_info['patient_id']}_{datetime.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        type="primary"
                    )
                except Exception as e:
                    st.error(f"Lỗi tạo PDF: {e}")
                
                st.divider()
            
            st.subheader("📊 KẾT QUẢ & BÁO CÁO")
            
            # Sử dụng cached values (đã được auto-calculate)
            grouped_results = calculate_measurements(st.session_state.landmarks, st.session_state.scale_factor)
            angles_results = calculate_angles(st.session_state.landmarks)
            
            # --- NÚT XUẤT PDF (cho trường hợp chưa đủ 11 điểm) ---
            if landmark_count < 11:
                col_pdf, col_spacer = st.columns([1, 3])
                with col_pdf:
                    calc_engine = MeasurementCalculator(st.session_state.scale_factor)
                    flat_measurements = calc_engine.calculate_all(st.session_state.landmarks)
                    
                    pdf_gen = PDFReportGenerator()
                    try:
                        pdf_bytes = pdf_gen.generate_full_report(
                            patient_info=st.session_state.patient_info,
                            landmarks=st.session_state.landmarks,
                            distances=flat_measurements,
                            angles=angles_results,
                            scale_factor=st.session_state.scale_factor,
                            screenshots=st.session_state.get('screenshot_images')
                        )
                        
                        st.download_button(
                            label="📄 Tải Báo Cáo PDF",
                            data=pdf_bytes,
                            file_name=f"HIDU_Report_{st.session_state.patient_info['patient_id']}.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Lỗi tạo PDF: {e}")
            
            # Hiển thị Tabs kết quả
            from gm.gm_tab import render_gm_tab
            tab1, tab2, tab3, tab4 = st.tabs(["📏 Khoảng Cách", "📐 Góc Độ", "✨ Thẩm Mỹ", "🔬 GM Analysis"])
            
            with tab1:
                if grouped_results:
                    for cat, metrics in grouped_results.items():
                        if metrics:
                            st.markdown(f"### {cat}")
                            # Sửa lại style table một chút cho dễ nhìn
                            html = "<table class='results-table' style='width:100%'><thead><tr>"
                            html += "<th style='text-align:left'>Tên chỉ số</th><th style='text-align:right'>Giá trị (mm)</th></tr></thead><tbody>"
                            for name, data in metrics.items():
                                html += f"<tr><td>{data['name']}</td>"
                                html += f"<td style='text-align:right; font-weight:bold; color:#4CAF50'>{data['value']:.2f}</td></tr>"
                            html += "</tbody></table>"
                            st.markdown(html, unsafe_allow_html=True)
                else:
                    st.info("Chưa đủ landmarks để tính toán")
            
            with tab2:
                if angles_results:
                    st.markdown("### Các góc nhân trắc học")
                    html = "<table class='results-table' style='width:100%'><thead><tr>"
                    html += "<th style='text-align:left'>Góc</th><th style='text-align:right'>Giá trị</th><th style='text-align:center'>Khoảng chuẩn</th><th style='text-align:center'>Trạng thái</th>"
                    html += "</tr></thead><tbody>"
                    for name, data in angles_results.items():
                        status_class = "#4CAF50" if data['status'] == "Normal" else "#FF9800"
                        status_icon = "✅" if data['status'] == "Normal" else "⚠️"
                        html += f"<tr><td>{data['name']}</td>"
                        html += f"<td style='text-align:right; font-weight:bold'>{data['value']:.1f}°</td>"
                        html += f"<td style='text-align:center'>{data['normal_range'][0]}-{data['normal_range'][1]}°</td>"
                        html += f"<td style='text-align:center; color:{status_class}'>{status_icon} {data['status']}</td></tr>"
                    html += "</tbody></table>"
                    st.markdown(html, unsafe_allow_html=True)
                else:
                    st.info("Chưa đủ landmarks để tính góc")
            
            with tab3:
                if st.session_state.aesthetic_analysis:
                    render_aesthetic_results(st.session_state.aesthetic_analysis)
                else:
                    st.info("💡 Cần ít nhất 5 landmarks để phân tích thẩm mỹ (g, n, sn, gn, zy_l)")

            def _render_gm11_tm_table(tm_results: dict, angle_results: dict):
                """Render bảng TM kết hợp khoảng cách + góc + chỉ số."""
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Khoảng cách (mm)**")
                    html = "<table style='width:100%;font-size:12px'>"
                    html += "<tr><th>Tên</th><th>Giá trị</th><th>Chuẩn</th><th>KQ</th></tr>"
                    for k, v in tm_results.items():
                        if v["type"] in ("Length", "Height", "Width", "Depth", "Protrusion"):
                            color = "#4CAF50" if v["status"] == "Normal" else "#FF9800"
                            html += (f"<tr><td>{v['name']}</td>"
                                     f"<td>{v['value']:.1f} {v['unit']}</td>"
                                     f"<td>{v['normal_range'][0]}–{v['normal_range'][1]}</td>"
                                     f"<td style='color:{color}'>{v['status']}</td></tr>")
                    html += "</table>"
                    st.markdown(html, unsafe_allow_html=True)

                with col2:
                    st.markdown("**Góc độ và chỉ số tỷ lệ**")
                    html = "<table style='width:100%;font-size:12px'>"
                    html += "<tr><th>Tên</th><th>Giá trị</th><th>Chuẩn</th><th>KQ</th></tr>"

                    for k, v in angle_results.items():
                        color = "#4CAF50" if v["status"] == "Normal" else "#FF9800"
                        html += (f"<tr><td>{v['name']}</td>"
                                 f"<td>{v['value']:.1f}°</td>"
                                 f"<td>{v['normal_range'][0]}–{v['normal_range'][1]}°</td>"
                                 f"<td style='color:{color}'>{v['status']}</td></tr>")

                    for k, v in tm_results.items():
                        if v["type"] == "Index":
                            color = "#4CAF50" if v["status"] == "Normal" else "#FF9800"
                            html += (f"<tr><td>{v['name']}</td>"
                                     f"<td>{v['value']:.1f}{v['unit']}</td>"
                                     f"<td>{v['normal_range'][0]}–{v['normal_range'][1]}</td>"
                                     f"<td style='color:{color}'>{v['status']}</td></tr>")

                    html += "</table>"
                    st.markdown(html, unsafe_allow_html=True)

                # Asymmetry table
                if any(v["type"] == "Asymmetry" for v in tm_results.values()):
                    st.markdown("**Đối xứng L/R (TM)**")
                    asym_vals = {k: v for k, v in tm_results.items() if v["type"] == "Asymmetry"}
                    for k, v in asym_vals.items():
                        color = "#4CAF50" if v["status"] == "Normal" else "#FF9800"
                        st.caption(
                            f"{v['name']}: **{v['value']:.1f}%** "
                            f"(chuẩn <5%) — "
                            f"<span style='color:{color}'>{v['status']}</span>",
                            unsafe_allow_html=True
                        )

            with tab4:
                from core.config import GM11_LANDMARK_KEYS
                
                gm11_available = [k for k in GM11_LANDMARK_KEYS if k in st.session_state.landmarks]
                gm11_missing   = [k for k in GM11_LANDMARK_KEYS if k not in st.session_state.landmarks]
                
                # Progress bar
                st.progress(len(gm11_available) / len(GM11_LANDMARK_KEYS))
                st.caption(f"GM11 landmarks: {len(gm11_available)}/11 — "
                           f"Thiếu: {', '.join(gm11_missing) if gm11_missing else 'Không'}")
                
                if len(gm11_available) >= 4:
                    # ---- TM section ----
                    st.markdown("### TM — Phân tích truyền thống (11 điểm)")
                    calc = MeasurementCalculator(st.session_state.scale_factor)
                    tm11 = calc.calculate_gm11(st.session_state.landmarks)
                    
                    angle_calc = AngleCalculator()
                    ang11 = angle_calc.calculate_gm11_angles(st.session_state.landmarks)
                    
                    # Render bảng TM
                    _render_gm11_tm_table(tm11, ang11)
                    
                    st.divider()
                    
                    # ---- GM section ----
                    st.markdown("### GM — Phân tích hình học (cần ≥2 specimens)")
                    render_gm_tab(
                        landmarks=st.session_state.landmarks,
                        project=st.session_state.project,
                        scale_factor=st.session_state.scale_factor
                    )
                else:
                    st.info(
                        f"Cần ít nhất 4 trong 11 GM landmarks. "
                        f"Hiện có: {len(gm11_available)}/11."
                    )

        auto_sync_landmarks()
else:
    st.info("👆 Upload file .zip từ Scaniverse để bắt đầu")
    st.markdown("""
    ### Hướng dẫn sử dụng:
    1. Upload file .zip từ Scaniverse
    2. Chọn landmark từ dropdown
    3. Click vào mô hình 3D tại vị trí tương ứng
    4. Hệ thống tự động chuyển sang landmark tiếp theo
    5. Nhấn "🔄 Đồng Bộ" để cập nhật gợi ý
    6. Xem kết quả trong tab "Khoảng Cách" và "Góc Độ"
    """)