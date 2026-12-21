import json
import base64
import numpy as np
import streamlit.components.v1 as components


def render_cleft_3d_studio(
    obj_text: str = "",
    mtl_text: str = "",
    texture_b64: str = "",
    landmarks_dict: dict = None,
    cleft_side: str = "right",
    scale_factor: float = 1.0,
    height: int = 700,
    is_en: bool = False,
):
    """
    Renders an interactive Three.js WebGL 3D Studio showing the patient's realistic skin
    texture, 18 Farkas 3D anatomical landmark spheres, connecting clinical measurement vectors,
    and real-time Drag & Drop interaction with dynamic VSP metric recalculation.
    """
    if landmarks_dict is None:
        landmarks_dict = {}

    try:
        from utils.motion import safe_json_dumps
        landmarks_json = safe_json_dumps(landmarks_dict)
    except Exception:
        def _def_json(o):
            if hasattr(o, "tolist"): return o.tolist()
            if hasattr(o, "item"): return o.item()
            return str(o)
        landmarks_json = json.dumps(landmarks_dict, default=_def_json)
    cleft_side_clean = cleft_side.lower()

    lang = {
        "title": "3D PATIENT CLEFT LANDMARKS & LIVE VSP METROLOGY" if is_en else "STUDIO 3D MỐC KHE HỞ & LẬP KẾ HOẠCH PHẪU THUẬT VSP",
        "badge": "1:1 PHYSICAL METRIC SCALE" if is_en else "ĐỊNH CHUẨN ĐO LƯỜNG 1:1 MM",
        "tip_default": "💡 Click & drag any landmark sphere to adjust its position on the patient's skin." if is_en else "💡 Bấm và kéo thả hạt mốc giải phẫu trực tiếp trên bề mặt da bệnh nhân.",
        "reset_btn": "🔄 Reset Landmarks" if is_en else "🔄 Khôi Phục Mốc Gốc",
        "labels_btn": "🏷️ Labels" if is_en else "🏷️ Nhãn Tên",
        "vectors_btn": "📏 Vectors" if is_en else "📏 Đường Đo",
        "light_btn": "💡 Medical Light" if is_en else "💡 Ánh Sáng Y Khoa",
        "copy_btn": "📋 Copy JSON" if is_en else "📋 Sao Chép JSON",
        "metric_cw": "Cleft Width (s-cph):" if is_en else "Độ rộng khe hở (s-cph):",
        "metric_dh": "Philtrum Deficit (Δh):" if is_en else "Độ hụt nhân trung (Δh):",
        "metric_coldev": "Columella Deviation:" if is_en else "Độ lệch trụ mũi (θ):",
        "metric_alarratio": "Alar Width Ratio:" if is_en else "Tỷ lệ cánh mũi:",
        "metric_cupid": "Cupid's Bow Cant:" if is_en else "Độ nghiêng cung Cupid:",
        "metric_severity": "Defect Severity:" if is_en else "Mức độ khuyết hổng:",
        "front_btn": "FRONT" if is_en else "CHÍNH DIỆN",
        "left_btn": "LEFT" if is_en else "NGHIÊNG T",
        "right_btn": "RIGHT" if is_en else "NGHIÊNG P",
        "top_btn": "TOP" if is_en else "TRÊN",
        "reset_cam_btn": "CENTER" if is_en else "TRỌNG TÂM",
    }

    # Robust Base64 encoding for OBJ text prevents template-literal syntax and newline escaping errors
    obj_b64 = base64.b64encode(obj_text.encode("utf-8")).decode("ascii") if obj_text else ""

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>3D Cleft Landmark Studio</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            user-select: none;
        }}
        body {{
            background: #0f172a;
            color: #f8fafc;
            overflow: hidden;
            width: 100vw;
            height: {height}px;
            position: relative;
        }}
        #webgl-canvas {{
            width: 100%;
            height: 100%;
            display: block;
        }}
        
        .studio-header {{
            position: absolute;
            top: 10px;
            left: 12px;
            right: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(15, 23, 42, 0.75);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 8px 14px;
            z-index: 20;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        }}
        .studio-title {{
            font-size: 13px;
            font-weight: 700;
            color: #e2e8f0;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .studio-badge {{
            background: rgba(16, 185, 129, 0.2);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.4);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.5px;
        }}

        .live-hud {{
            position: absolute;
            top: 60px;
            right: 12px;
            width: 255px;
            background: rgba(15, 23, 42, 0.82);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-radius: 10px;
            padding: 12px;
            z-index: 20;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
            font-size: 12px;
        }}
        .hud-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
            padding-bottom: 6px;
            margin-bottom: 8px;
            font-weight: 700;
            color: #93c5fd;
            font-size: 11.5px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .hud-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
            color: #cbd5e1;
        }}
        .hud-val {{
            font-weight: 700;
            color: #ffffff;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        .hud-severity {{
            margin-top: 8px;
            padding: 4px 8px;
            border-radius: 6px;
            text-align: center;
            font-weight: 700;
            font-size: 11.5px;
            background: rgba(239, 68, 68, 0.2);
            border: 1px solid rgba(239, 68, 68, 0.4);
            color: #fca5a5;
        }}

        .bottom-toolbar {{
            position: absolute;
            bottom: 12px;
            left: 12px;
            display: flex;
            gap: 8px;
            z-index: 20;
            background: rgba(15, 23, 42, 0.8);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            padding: 6px 8px;
        }}
        .tool-btn {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #e2e8f0;
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            gap: 4px;
        }}
        .tool-btn:hover {{
            background: rgba(59, 130, 246, 0.35);
            border-color: #60a5fa;
            color: #ffffff;
        }}
        .tool-btn.active {{
            background: #2563eb;
            border-color: #3b82f6;
            color: #ffffff;
        }}

        .cam-nav {{
            position: absolute;
            bottom: 12px;
            right: 12px;
            display: flex;
            gap: 4px;
            z-index: 20;
            background: rgba(15, 23, 42, 0.8);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            padding: 4px 6px;
        }}
        .cam-btn {{
            background: transparent;
            border: 1px solid transparent;
            color: #94a3b8;
            font-size: 10px;
            font-weight: 700;
            padding: 4px 8px;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.15s;
        }}
        .cam-btn:hover {{
            background: rgba(255, 255, 255, 0.1);
            color: #f8fafc;
        }}

        .hud-tip {{
            position: absolute;
            bottom: 54px;
            left: 12px;
            background: rgba(15, 23, 42, 0.8);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 6px;
            padding: 4px 10px;
            font-size: 11px;
            color: #94a3b8;
            z-index: 20;
            pointer-events: none;
        }}
        .toast-notify {{
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            background: rgba(16, 185, 129, 0.9);
            color: white;
            padding: 10px 20px;
            border-radius: 8px;
            font-weight: 700;
            font-size: 13px;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5);
            display: none;
            z-index: 100;
        }}
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/OBJLoader.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
    <div class="studio-header">
        <div class="studio-title">
            <span>🧑‍⚕️</span>
            <span>{lang['title']}</span>
        </div>
        <div class="studio-badge">{lang['badge']}</div>
    </div>

    <div class="live-hud" id="live-hud">
        <div class="hud-header">
            <span>📐 Live VSP Metrics</span>
            <span style="color: #34d399; font-size: 10px;">● REALTIME</span>
        </div>
        <div class="hud-row">
            <span>{lang['metric_cw']}</span>
            <span class="hud-val" id="hud-cw">-- mm</span>
        </div>
        <div class="hud-row">
            <span>{lang['metric_dh']}</span>
            <span class="hud-val" id="hud-dh">-- mm</span>
        </div>
        <div class="hud-row">
            <span>{lang['metric_coldev']}</span>
            <span class="hud-val" id="hud-coldev">--°</span>
        </div>
        <div class="hud-row">
            <span>{lang['metric_alarratio']}</span>
            <span class="hud-val" id="hud-alarratio">--</span>
        </div>
        <div class="hud-row">
            <span>{lang['metric_cupid']}</span>
            <span class="hud-val" id="hud-cupid">--°</span>
        </div>
        <div class="hud-severity" id="hud-severity">
            {lang['metric_severity']} Calculating...
        </div>
    </div>

    <div class="hud-tip" id="hud-tip">{lang['tip_default']}</div>
    <div class="toast-notify" id="toast-notify">Updated!</div>

    <div class="bottom-toolbar">
        <button class="tool-btn" onclick="resetLandmarks()">{lang['reset_btn']}</button>
        <button class="tool-btn active" id="btn-toggle-labels" onclick="toggleLabels()">{lang['labels_btn']}</button>
        <button class="tool-btn active" id="btn-toggle-vectors" onclick="toggleVectors()">{lang['vectors_btn']}</button>
        <button class="tool-btn" id="btn-cycle-light" onclick="cycleLighting()">{lang['light_btn']}</button>
        <button class="tool-btn" onclick="copyLandmarksJSON()">{lang['copy_btn']}</button>
    </div>

    <div class="cam-nav">
        <button class="cam-btn" onclick="setCameraView('front')">{lang['front_btn']}</button>
        <button class="cam-btn" onclick="setCameraView('left')">{lang['left_btn']}</button>
        <button class="cam-btn" onclick="setCameraView('right')">{lang['right_btn']}</button>
        <button class="cam-btn" onclick="setCameraView('top')">{lang['top_btn']}</button>
        <button class="cam-btn" onclick="setCameraView('center')">{lang['reset_cam_btn']}</button>
    </div>

    <canvas id="webgl-canvas"></canvas>

    <script>
        function safeDecodeB64(b64) {{
            if (!b64) return "";
            try {{
                const binStr = atob(b64);
                const len = binStr.length;
                const bytes = new Uint8Array(len);
                for (let i = 0; i < len; i++) bytes[i] = binStr.charCodeAt(i);
                return new TextDecoder().decode(bytes);
            }} catch(e) {{
                try {{ return atob(b64); }} catch(e2) {{ return ""; }}
            }}
        }}

        const initialLandmarks = {landmarks_json};
        let currentLandmarks = JSON.parse(JSON.stringify(initialLandmarks));
        const cleftSide = "{cleft_side_clean}";
        const rawObjText = safeDecodeB64("{obj_b64}");
        const textureBase64 = "{texture_b64}";

        let scene, camera, renderer, controls;
        let ambientLight, headLight, dirLight1, dirLight2;
        let faceMesh = null;
        let faceMeshObjects = [];
        let landmarkMeshes = [];
        let landmarkSprites = [];
        let measurementLines = {{}};
        let centerPoint = new THREE.Vector3(0, 0, 0);
        let optimalDist = 200;

        let activeLandmark = null;
        let isDragging = false;
        const raycaster = new THREE.Raycaster();
        const mouse = new THREE.Vector2();
        let showLabels = true;
        let showVectors = true;

        init();
        animate();

        function init() {{
            const container = document.body;
            const width = container.clientWidth || window.innerWidth;
            const height = container.clientHeight || window.innerHeight;

            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x0a0f1d);

            camera = new THREE.PerspectiveCamera(45, width / height, 1, 3000);
            camera.position.set(0, 0, 240);

            const canvas = document.getElementById('webgl-canvas');
            renderer = new THREE.WebGLRenderer({{ canvas: canvas, antialias: true, alpha: true, preserveDrawingBuffer: true, powerPreference: "high-performance" }});
            renderer.setSize(width, height);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
            renderer.outputEncoding = THREE.sRGBEncoding;
            renderer.toneMapping = THREE.NoToneMapping;

            if (typeof THREE.OrbitControls !== 'undefined') {{
                controls = new THREE.OrbitControls(camera, renderer.domElement);
                controls.enableDamping = true;
                controls.dampingFactor = 0.08;
                controls.rotateSpeed = 0.8;
                controls.zoomSpeed = 1.0;
                controls.panSpeed = 0.8;
            }} else {{
                controls = {{ target: new THREE.Vector3(0,0,0), update: function(){{}}, enabled: true }};
            }}

            // Balanced Soft Medical Lighting Rig (Identical to 3D Texturing Studio)
            ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
            scene.add(ambientLight);

            // Headlight attached directly to camera: illuminates viewed side softly without specular glare
            headLight = new THREE.DirectionalLight(0xffffff, 0.45);
            headLight.position.set(0, 0, 1);
            camera.add(headLight);
            scene.add(camera);

            dirLight1 = new THREE.DirectionalLight(0xffffff, 0.30);
            dirLight1.position.set(100, 150, 200);
            scene.add(dirLight1);

            dirLight2 = new THREE.DirectionalLight(0xf1f5f9, 0.20);
            dirLight2.position.set(-100, -50, 150);
            scene.add(dirLight2);

            loadFaceModel();

            window.addEventListener('resize', onWindowResize);
            setupPointerEvents();
        }}

        function computeSmoothNormals(geometry) {{
            if (!geometry || !geometry.attributes.position) return;
            if (geometry.index !== null) {{
                geometry.computeVertexNormals();
                return;
            }}
            const pos = geometry.attributes.position;
            const posCount = pos.count;
            const normals = new Float32Array(posCount * 3);

            let minX = Infinity, minY = Infinity, minZ = Infinity;
            let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
            for (let i = 0; i < posCount; i++) {{
                const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                if (x < minX) minX = x; if (x > maxX) maxX = x;
                if (y < minY) minY = y; if (y > maxY) maxY = y;
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
            }}
            const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;
            const prec = span > 10 ? 2 : 5;

            const posMap = new Map();
            for (let i = 0; i < posCount; i += 3) {{
                const ax = pos.getX(i), ay = pos.getY(i), az = pos.getZ(i);
                const bx = pos.getX(i+1), by = pos.getY(i+1), bz = pos.getZ(i+1);
                const cx = pos.getX(i+2), cy = pos.getY(i+2), cz = pos.getZ(i+2);

                const abx = bx - ax, aby = by - ay, abz = bz - az;
                const acx = cx - ax, acy = cy - ay, acz = cz - az;
                const nx = aby * acz - abz * acy;
                const ny = abz * acx - abx * acz;
                const nz = abx * acy - aby * acx;

                for (let k = 0; k < 3; k++) {{
                    const vi = i + k;
                    const key = pos.getX(vi).toFixed(prec) + '_' + pos.getY(vi).toFixed(prec) + '_' + pos.getZ(vi).toFixed(prec);
                    let arr = posMap.get(key);
                    if (!arr) {{
                        arr = [];
                        posMap.set(key, arr);
                    }}
                    arr.push(vi, nx, ny, nz);
                }}
            }}

            posMap.forEach((arr) => {{
                let sumX = 0, sumY = 0, sumZ = 0;
                for (let j = 0; j < arr.length; j += 4) {{
                    sumX += arr[j + 1];
                    sumY += arr[j + 2];
                    sumZ += arr[j + 3];
                }}
                const len = Math.hypot(sumX, sumY, sumZ) || 1.0;
                const avgX = sumX / len, avgY = sumY / len, avgZ = sumZ / len;
                for (let j = 0; j < arr.length; j += 4) {{
                    const idx = arr[j] * 3;
                    normals[idx] = avgX;
                    normals[idx + 1] = avgY;
                    normals[idx + 2] = avgZ;
                }}
            }});

            geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
            geometry.attributes.normal.needsUpdate = true;
        }}

        function parseOBJInline(text) {{
            if (!text || text.length === 0) return null;
            const lines = text.split(String.fromCharCode(10));
            const rawVertices = [];
            const rawColors = [];
            const rawNormals = [];
            const rawUVs = [];
            const faceV = [];
            const faceVT = [];
            const faceVN = [];
            
            for (let i = 0; i < lines.length; i++) {{
                const line = lines[i].trim();
                if (!line || line.startsWith('#')) continue;

                if (line.startsWith('v ')) {{
                    const parts = line.split(/[ 	]+/);
                    rawVertices.push([parseFloat(parts[1]) || 0, parseFloat(parts[2]) || 0, parseFloat(parts[3]) || 0]);
                    if (parts.length >= 7) {{
                        rawColors.push([parseFloat(parts[4]) || 0.85, parseFloat(parts[5]) || 0.75, parseFloat(parts[6]) || 0.65]);
                    }}
                }} else if (line.startsWith('vn ')) {{
                    const parts = line.split(/[ 	]+/);
                    rawNormals.push([parseFloat(parts[1]) || 0, parseFloat(parts[2]) || 0, parseFloat(parts[3]) || 0]);
                }} else if (line.startsWith('vt ')) {{
                    const parts = line.split(/[ 	]+/);
                    rawUVs.push([parseFloat(parts[1]) || 0.5, parseFloat(parts[2]) || 0.5]);
                }} else if (line.startsWith('f ')) {{
                    const parts = line.split(/[ 	]+/).slice(1);
                    if (parts.length >= 3) {{
                        for (let j = 1; j < parts.length - 1; j++) {{
                            const triParts = [parts[0], parts[j], parts[j + 1]];
                            for (let k = 0; k < 3; k++) {{
                                const tp = triParts[k];
                                const segs = tp.split('/');
                                const vIdx = parseInt(segs[0], 10) - 1;
                                const vtIdx = segs.length > 1 && segs[1] ? (parseInt(segs[1], 10) - 1) : -1;
                                const vnIdx = segs.length > 2 && segs[2] ? (parseInt(segs[2], 10) - 1) : -1;
                                faceV.push(vIdx);
                                faceVT.push(vtIdx);
                                faceVN.push(vnIdx);
                            }}
                        }}
                    }}
                }}
            }}

            if (faceV.length === 0) return null;

            // Precompute smooth vertex normals across rawVertices topology if no VN provided in OBJ
            const hasOBJNormals = rawNormals.length > 0;
            let smoothVNormals = null;
            if (!hasOBJNormals && rawVertices.length > 0) {{
                smoothVNormals = new Float32Array(rawVertices.length * 3);
                for (let i = 0; i < faceV.length; i += 3) {{
                    const i0 = faceV[i], i1 = faceV[i + 1], i2 = faceV[i + 2];
                    if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= rawVertices.length || i1 >= rawVertices.length || i2 >= rawVertices.length) continue;
                    const A = rawVertices[i0], B = rawVertices[i1], C = rawVertices[i2];
                    const abx = B[0] - A[0], aby = B[1] - A[1], abz = B[2] - A[2];
                    const acx = C[0] - A[0], acy = C[1] - A[1], acz = C[2] - A[2];
                    const nx = aby * acz - abz * acy;
                    const ny = abz * acx - abx * acz;
                    const nz = abx * acy - aby * acx;
                    for (const vIdx of [i0, i1, i2]) {{
                        const off = vIdx * 3;
                        smoothVNormals[off] += nx;
                        smoothVNormals[off + 1] += ny;
                        smoothVNormals[off + 2] += nz;
                    }}
                }}
                for (let v = 0; v < rawVertices.length; v++) {{
                    const off = v * 3;
                    const nx = smoothVNormals[off], ny = smoothVNormals[off + 1], nz = smoothVNormals[off + 2];
                    const len = Math.hypot(nx, ny, nz) || 1.0;
                    smoothVNormals[off] = nx / len;
                    smoothVNormals[off + 1] = ny / len;
                    smoothVNormals[off + 2] = nz / len;
                }}
            }}

            const positions = [];
            const colors = [];
            const uvs = [];
            const normals = [];
            const hasColors = rawColors.length === rawVertices.length;

            for (let i = 0; i < faceV.length; i++) {{
                const vIdx = faceV[i];
                if (vIdx < 0 || vIdx >= rawVertices.length) continue;

                const v = rawVertices[vIdx];
                positions.push(v[0], v[1], v[2]);

                if (hasColors) {{
                    const c = rawColors[vIdx];
                    colors.push(c[0], c[1], c[2]);
                }}

                const vtIdx = faceVT[i];
                if (vtIdx >= 0 && vtIdx < rawUVs.length) {{
                    uvs.push(rawUVs[vtIdx][0], rawUVs[vtIdx][1]);
                }} else {{
                    uvs.push(0.5, 0.5);
                }}

                const vnIdx = faceVN[i];
                if (vnIdx >= 0 && vnIdx < rawNormals.length) {{
                    normals.push(rawNormals[vnIdx][0], rawNormals[vnIdx][1], rawNormals[vnIdx][2]);
                }} else if (smoothVNormals) {{
                    const off = vIdx * 3;
                    normals.push(smoothVNormals[off], smoothVNormals[off + 1], smoothVNormals[off + 2]);
                }} else {{
                    normals.push(0, 0, 1);
                }}
            }}

            const geom = new THREE.BufferGeometry();
            geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
            if (normals.length === positions.length) {{
                geom.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
            }}
            if (uvs.length === (positions.length / 3) * 2 && rawUVs.length > 0) {{
                geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
            }}
            if (colors.length === positions.length) {{
                geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
            }}

            if (!geom.attributes.normal) {{
                computeSmoothNormals(geom);
            }}
            return geom;
        }}

        function loadFaceModel() {{
            if (!rawObjText || rawObjText.length < 50) {{
                createFallbackFace();
                buildLandmarksAndVectors();
                return;
            }}

            try {{
                let obj = null;

                let faceMaterial;
                let loadedTexture = null;
                if (textureBase64 && textureBase64.length > 100) {{
                    let mime = "image/png";
                    if (textureBase64.startsWith("/9j/") || textureBase64.includes("data:image/jpeg") || textureBase64.includes("data:image/jpg")) {{
                        mime = "image/jpeg";
                    }}
                    const dataUri = textureBase64.startsWith("data:") ? textureBase64 : ("data:" + mime + ";base64," + textureBase64);
                    const texLoader = new THREE.TextureLoader();
                    loadedTexture = texLoader.load(dataUri, function(tex) {{
                        tex.encoding = THREE.sRGBEncoding;
                        tex.wrapS = THREE.ClampToEdgeWrapping;
                        tex.wrapT = THREE.ClampToEdgeWrapping;
                        tex.generateMipmaps = true;
                        tex.minFilter = THREE.LinearMipmapLinearFilter;
                        tex.magFilter = THREE.LinearFilter;
                        tex.needsUpdate = true;
                        if (faceMesh) {{
                            faceMesh.traverse(function(child) {{
                                if (child.isMesh && child.material) {{
                                    child.material.map = tex;
                                    child.material.color.setHex(0xffffff);
                                    child.material.vertexColors = false;
                                    child.material.shininess = 0;
                                    child.material.specular.setHex(0x000000);
                                    child.material.flatShading = false;
                                    child.material.needsUpdate = true;
                                }}
                            }});
                        }}
                        if (renderer && scene && camera) renderer.render(scene, camera);
                    }});
                    loadedTexture.encoding = THREE.sRGBEncoding;
                    loadedTexture.wrapS = THREE.ClampToEdgeWrapping;
                    loadedTexture.wrapT = THREE.ClampToEdgeWrapping;
                    loadedTexture.generateMipmaps = true;
                    loadedTexture.minFilter = THREE.LinearMipmapLinearFilter;
                    loadedTexture.magFilter = THREE.LinearFilter;

                    faceMaterial = new THREE.MeshPhongMaterial({{
                        map: loadedTexture,
                        color: 0xffffff,
                        shininess: 0,
                        specular: 0x000000,
                        side: THREE.DoubleSide,
                        flatShading: false
                    }});
                }} else {{
                    faceMaterial = new THREE.MeshPhongMaterial({{
                        vertexColors: true,
                        color: 0xffffff,
                        shininess: 0,
                        specular: 0x000000,
                        side: THREE.DoubleSide,
                        flatShading: false
                    }});
                }}

                // 1. Native Inline Parser first to preserve 100% photorealistic skin vertex colors (v x y z r g b) and UVs (vt u v)
                const geom = parseOBJInline(rawObjText);
                if (geom) {{
                    const meshObj = new THREE.Mesh(geom, faceMaterial);
                    obj = new THREE.Group();
                    obj.add(meshObj);
                }} else if (typeof THREE.OBJLoader !== 'undefined') {{
                    try {{
                        const loader = new THREE.OBJLoader();
                        obj = loader.parse(rawObjText);
                    }} catch (e) {{
                        console.warn("OBJLoader parse note:", e);
                        obj = null;
                    }}
                }}

                if (!obj || !obj.children || obj.children.length === 0) {{
                    createFallbackFace();
                    buildLandmarksAndVectors();
                    return;
                }}

                faceMeshObjects = [];
                obj.traverse((child) => {{
                    if (child.isMesh) {{
                        child.material = faceMaterial;
                        if (child.geometry) {{
                            if (!child.geometry.attributes.normal || child.geometry.attributes.normal.count === 0) {{
                                computeSmoothNormals(child.geometry);
                            }}
                        }}
                        faceMeshObjects.push(child);
                    }}
                }});

                faceMesh = obj;
                scene.add(faceMesh);

                // Compute bounding box and dynamically frame camera
                const bbox = new THREE.Box3().setFromObject(obj);
                centerPoint = bbox.getCenter(new THREE.Vector3());
                const size = bbox.getSize(new THREE.Vector3());
                const maxDim = Math.max(size.x, size.y, size.z, 80);
                optimalDist = Math.max(maxDim * 1.5, 170);

                controls.target.copy(centerPoint);
                camera.position.set(centerPoint.x, centerPoint.y, centerPoint.z + optimalDist);
                camera.near = 1;
                camera.far = Math.max(3000, optimalDist * 10);
                camera.updateProjectionMatrix();
                controls.update();

                buildLandmarksAndVectors();
            }} catch (err) {{
                console.error("OBJ parse error:", err);
                createFallbackFace();
                buildLandmarksAndVectors();
            }}
        }}

        function createFallbackFace() {{
            const geom = new THREE.SphereGeometry(65, 48, 48);
            geom.scale(0.95, 1.25, 0.85);
            const mat = new THREE.MeshPhongMaterial({{
                color: 0xdec0b0,
                shininess: 0,
                specular: 0x000000,
                side: THREE.DoubleSide,
                flatShading: false
            }});
            const mesh = new THREE.Mesh(geom, mat);
            
            let avgZ = 0, avgY = 0, avgX = 0, count = 0;
            for (const k in currentLandmarks) {{
                const p = currentLandmarks[k];
                if (p && p.length >= 3) {{
                    avgX += p[0]; avgY += p[1]; avgZ += p[2]; count++;
                }}
            }}
            if (count > 0) {{
                mesh.position.set(avgX/count, avgY/count, (avgZ/count) - 35);
                centerPoint.set(avgX/count, avgY/count, avgZ/count);
            }} else {{
                centerPoint.set(0, 0, 0);
            }}

            scene.add(mesh);
            faceMesh = mesh;
            faceMeshObjects = [mesh];
            optimalDist = 200;
            controls.target.copy(centerPoint);
            camera.position.set(centerPoint.x, centerPoint.y, centerPoint.z + optimalDist);
            controls.update();
        }}

        function getLandmarkColor(key) {{
            const isRight = (cleftSide === "right" || cleftSide === "phải");
            const cleftKeys = isRight ? ["Cph_R", "cphi_R", "cphs_R", "Al_R", "Sbal_R", "c_R"] : ["Cph_L", "cphi_L", "cphs_L", "Al_L", "Sbal_L", "c_L"];
            const healthyKeys = isRight ? ["Cph_L", "cphi_L", "cphs_L", "Al_L", "Sbal_L", "c_L"] : ["Cph_R", "cphi_R", "cphs_R", "Al_R", "Sbal_R", "c_R"];

            if (cleftKeys.includes(key)) return 0xef4444;
            if (healthyKeys.includes(key)) return 0x2563eb;
            if (["Sn", "Prn", "Cm", "N"].includes(key)) return 0x10b981;
            if (["Ls", "Sto", "Li"].includes(key)) return 0xf59e0b;
            return 0x64748b;
        }}

        function makeTextSprite(message, colorHex) {{
            const canvas = document.createElement('canvas');
            canvas.width = 256;
            canvas.height = 128;
            const ctx = canvas.getContext('2d');

            ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
            if (ctx.roundRect) {{
                ctx.roundRect(8, 16, 240, 96, 18);
            }} else {{
                ctx.rect(8, 16, 240, 96);
            }}
            ctx.fill();

            ctx.strokeStyle = colorHex || '#60a5fa';
            ctx.lineWidth = 6;
            ctx.stroke();

            ctx.font = 'bold 50px sans-serif';
            ctx.fillStyle = '#ffffff';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(message, 128, 64);

            const texture = new THREE.CanvasTexture(canvas);
            const spriteMat = new THREE.SpriteMaterial({{ map: texture, depthTest: false }});
            const sprite = new THREE.Sprite(spriteMat);
            sprite.scale.set(12, 6, 1);
            return sprite;
        }}

        function buildLandmarksAndVectors() {{
            landmarkMeshes.forEach(m => scene.remove(m));
            landmarkMeshes = [];
            landmarkSprites = [];

            for (const key in currentLandmarks) {{
                const pt = currentLandmarks[key];
                if (!pt || pt.length < 3) continue;

                const color = getLandmarkColor(key);
                const geom = new THREE.SphereGeometry(2.0, 20, 20);
                const mat = new THREE.MeshStandardMaterial({{
                    color: color,
                    emissive: color,
                    emissiveIntensity: 0.35,
                    roughness: 0.25,
                    metalness: 0.1
                }});
                const sphere = new THREE.Mesh(geom, mat);
                sphere.position.set(pt[0], pt[1], pt[2]);
                sphere.name = key;

                const colorHexStr = '#' + color.toString(16).padStart(6, '0');
                const sprite = makeTextSprite(key, colorHexStr);
                sprite.position.set(0, 3.5, 0);
                sprite.visible = showLabels;
                sphere.add(sprite);
                landmarkSprites.push(sprite);

                scene.add(sphere);
                landmarkMeshes.push(sphere);
            }}

            initMeasurementVectors();
            updateLiveMetrics();
        }}

        function initMeasurementVectors() {{
            for (const k in measurementLines) {{
                scene.remove(measurementLines[k]);
            }}
            measurementLines = {{}};

            function addLine(name, color) {{
                const geom = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
                const mat = new THREE.LineBasicMaterial({{ color: color, linewidth: 2, depthTest: false }});
                const line = new THREE.Line(geom, mat);
                line.renderOrder = 999;
                scene.add(line);
                measurementLines[name] = line;
            }}

            addLine("cupid", 0xfde047);
            addLine("columella", 0x06b6d4);
            addLine("philtrum_c", 0xef4444);
            addLine("philtrum_nc", 0x3b82f6);
            addLine("alar", 0xc084fc);
            addLine("midline", 0x86efac);

            updateVectorPositions();
        }}

        function updateVectorPositions() {{
            function updateLinePoints(lineName, p1, p2) {{
                const line = measurementLines[lineName];
                if (!line) return;
                if (p1 && p2 && showVectors) {{
                    line.visible = true;
                    const positions = new Float32Array([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]]);
                    line.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                    line.geometry.attributes.position.needsUpdate = true;
                }} else {{
                    line.visible = false;
                }}
            }}

            const pts = currentLandmarks;
            const isRight = (cleftSide === "right" || cleftSide === "phải");
            const pt_cphi_r = pts.cphi_R || pts.Cph_R;
            const pt_cphi_l = pts.cphi_L || pts.Cph_L;
            const cph_c = isRight ? pt_cphi_r : pt_cphi_l;
            const cph_nc = isRight ? pt_cphi_l : pt_cphi_r;

            if (pt_cphi_r && pt_cphi_l) updateLinePoints("cupid", pt_cphi_r, pt_cphi_l);
            if (pts.Sn && pts.Cm) updateLinePoints("columella", pts.Sn, pts.Cm);
            if (pts.Sn && cph_c) updateLinePoints("philtrum_c", pts.Sn, cph_c);
            if (pts.Sn && cph_nc) updateLinePoints("philtrum_nc", pts.Sn, cph_nc);
            if (pts.Al_R && pts.Al_L) updateLinePoints("alar", pts.Al_R, pts.Al_L);
            if (pts.N && pts.Sn) updateLinePoints("midline", pts.N, pts.Sn);
        }}

        function updateLiveMetrics() {{
            const pts = currentLandmarks;
            const pt_cphi_r = pts.cphi_R || pts.Cph_R;
            const pt_cphi_l = pts.cphi_L || pts.Cph_L;
            if (!pts || !pts.Sn || !pt_cphi_r || !pt_cphi_l) return;

            const dist = (p1, p2) => Math.hypot(p1[0]-p2[0], p1[1]-p2[1], p1[2]-p2[2]);
            const isRight = (cleftSide === "right" || cleftSide === "phải");
            const cph_c = isRight ? pt_cphi_r : pt_cphi_l;
            const cph_nc = isRight ? pt_cphi_l : pt_cphi_r;

            const cw = dist(pt_cphi_r, pt_cphi_l);
            const h_c = dist(pts.Sn, cph_c);
            const h_nc = dist(pts.Sn, cph_nc);
            const delta_h = Math.abs(h_nc - h_c);

            let col_dev = 0;
            if (pts.Cm && pts.N) {{
                const v_col = [pts.Cm[0]-pts.Sn[0], pts.Cm[1]-pts.Sn[1]];
                const v_mid = [pts.Sn[0]-pts.N[0], pts.Sn[1]-pts.N[1]];
                const n1 = Math.hypot(v_col[0], v_col[1]);
                const n2 = Math.hypot(v_mid[0], v_mid[1]);
                if (n1 > 0.001 && n2 > 0.001) {{
                    const cosT = Math.max(-1, Math.min(1, (v_col[0]*v_mid[0] + v_col[1]*v_mid[1]) / (n1*n2)));
                    col_dev = Math.acos(cosT) * (180 / Math.PI);
                }}
            }}

            let alar_ratio = 1.0;
            if (pts.Al_R && pts.Al_L) {{
                const al_c = isRight ? pts.Al_R : pts.Al_L;
                const al_nc = isRight ? pts.Al_L : pts.Al_R;
                alar_ratio = dist(pts.Sn, al_c) / Math.max(0.1, dist(pts.Sn, al_nc));
            }}

            let cupid_tilt = 0;
            if (pts.En_R && pts.En_L) {{
                const v_bow = [pts.Cph_L[0]-pts.Cph_R[0], pts.Cph_L[1]-pts.Cph_R[1]];
                const v_eyes = [pts.En_L[0]-pts.En_R[0], pts.En_L[1]-pts.En_R[1]];
                const nb = Math.hypot(v_bow[0], v_bow[1]);
                const ne = Math.hypot(v_eyes[0], v_eyes[1]);
                if (nb > 0.001 && ne > 0.001) {{
                    const cosB = Math.max(-1, Math.min(1, (v_bow[0]*v_eyes[0] + v_bow[1]*v_eyes[1]) / (nb*ne)));
                    cupid_tilt = Math.acos(cosB) * (180 / Math.PI);
                }}
            }}

            const elCw = document.getElementById('hud-cw');
            if (elCw) elCw.innerText = cw.toFixed(2) + ' mm';
            const elDh = document.getElementById('hud-dh');
            if (elDh) elDh.innerText = delta_h.toFixed(2) + ' mm';
            const elCol = document.getElementById('hud-coldev');
            if (elCol) elCol.innerText = col_dev.toFixed(1) + '°';
            const elAl = document.getElementById('hud-alarratio');
            if (elAl) elAl.innerText = alar_ratio.toFixed(2);
            const elCup = document.getElementById('hud-cupid');
            if (elCup) elCup.innerText = cupid_tilt.toFixed(1) + '°';

            let sevText = "Mild";
            let sevColor = "#10b981";
            let sevBg = "rgba(16, 185, 129, 0.2)";
            let sevBorder = "rgba(16, 185, 129, 0.4)";

            if (cw > 10.0 || delta_h > 4.0 || col_dev > 18.0) {{
                sevText = "Severe (Complete Defect)";
                sevColor = "#fca5a5";
                sevBg = "rgba(239, 68, 68, 0.25)";
                sevBorder = "rgba(239, 68, 68, 0.5)";
            }} else if (cw > 6.0 || delta_h > 2.0 || col_dev > 10.0) {{
                sevText = "Moderate";
                sevColor = "#fde047";
                sevBg = "rgba(245, 158, 11, 0.25)";
                sevBorder = "rgba(245, 158, 11, 0.5)";
            }}

            const sevEl = document.getElementById('hud-severity');
            if (sevEl) {{
                sevEl.innerText = "{lang['metric_severity']} " + sevText;
                sevEl.style.color = sevColor;
                sevEl.style.background = sevBg;
                sevEl.style.borderColor = sevBorder;
            }}
        }}

        function setupPointerEvents() {{
            const canvas = renderer.domElement;

            function updatePointerCoord(e) {{
                const rect = canvas.getBoundingClientRect();
                mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
            }}

            canvas.addEventListener('pointerdown', (e) => {{
                updatePointerCoord(e);
                raycaster.setFromCamera(mouse, camera);

                const hits = raycaster.intersectObjects(landmarkMeshes, false);
                if (hits.length > 0) {{
                    activeLandmark = hits[0].object;
                    isDragging = true;
                    if (controls.enabled !== undefined) controls.enabled = false;
                    canvas.style.cursor = 'grabbing';
                    activeLandmark.material.emissiveIntensity = 0.8;
                    document.getElementById('hud-tip').innerText = '📍 Dragging: ' + activeLandmark.name + ' (Surface Snapping ON)';
                }}
            }});

            canvas.addEventListener('pointermove', (e) => {{
                updatePointerCoord(e);
                raycaster.setFromCamera(mouse, camera);

                if (isDragging && activeLandmark) {{
                    const faceHits = raycaster.intersectObjects(faceMeshObjects, true);
                    if (faceHits.length > 0) {{
                        const hit = faceHits[0];
                        const newPos = hit.point.clone();
                        if (hit.face && hit.face.normal) {{
                            const n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
                            newPos.addScaledVector(n, 0.8);
                        }}
                        activeLandmark.position.copy(newPos);
                        currentLandmarks[activeLandmark.name] = [newPos.x, newPos.y, newPos.z];

                        updateVectorPositions();
                        updateLiveMetrics();
                    }}
                }} else {{
                    const hits = raycaster.intersectObjects(landmarkMeshes, false);
                    if (hits.length > 0) {{
                        canvas.style.cursor = 'grab';
                        document.getElementById('hud-tip').innerText = '🎯 Hovering: ' + hits[0].object.name + ' (Click & Drag to reposition)';
                    }} else {{
                        canvas.style.cursor = 'default';
                        document.getElementById('hud-tip').innerText = "{lang['tip_default']}";
                    }}
                }}
            }});

            const stopDrag = () => {{
                if (isDragging) {{
                    isDragging = false;
                    if (controls.enabled !== undefined) controls.enabled = true;
                    canvas.style.cursor = 'default';
                    if (activeLandmark) {{
                        activeLandmark.material.emissiveIntensity = 0.35;
                        showToast("✓ " + activeLandmark.name + " Repositioned & Metrics Updated");
                    }}
                    activeLandmark = null;
                }}
            }};

            canvas.addEventListener('pointerup', stopDrag);
            canvas.addEventListener('pointerleave', stopDrag);
        }}

        function resetLandmarks() {{
            currentLandmarks = JSON.parse(JSON.stringify(initialLandmarks));
            landmarkMeshes.forEach(mesh => {{
                if (currentLandmarks[mesh.name]) {{
                    const pt = currentLandmarks[mesh.name];
                    mesh.position.set(pt[0], pt[1], pt[2]);
                }}
            }});
            updateVectorPositions();
            updateLiveMetrics();
            showToast("🔄 Restored Initial AI Landmark Coordinates");
        }}

        function toggleLabels() {{
            showLabels = !showLabels;
            landmarkSprites.forEach(s => s.visible = showLabels);
            const btn = document.getElementById('btn-toggle-labels');
            if (btn) btn.classList.toggle('active', showLabels);
        }}

        function toggleVectors() {{
            showVectors = !showVectors;
            for (const k in measurementLines) {{
                measurementLines[k].visible = showVectors;
            }}
            const btn = document.getElementById('btn-toggle-vectors');
            if (btn) btn.classList.toggle('active', showVectors);
        }}

        let lightMode = 0;
        function cycleLighting() {{
            lightMode = (lightMode + 1) % 3;
            const btn = document.getElementById('btn-cycle-light');
            if (!ambientLight || !headLight || !dirLight1 || !dirLight2) return;
            if (lightMode === 0) {{
                ambientLight.intensity = 0.85;
                headLight.intensity = 0.45;
                dirLight1.intensity = 0.30;
                dirLight2.intensity = 0.20;
                if (btn) btn.innerText = "{'💡 Medical 6500K' if is_en else '💡 Chuẩn Y Khoa'}";
                showToast("{'💡 Lighting: Medical Daylight 6500K' if is_en else '💡 Ánh Sáng: Chuẩn Y Khoa 6500K'}");
            }} else if (lightMode === 1) {{
                ambientLight.intensity = 1.10;
                headLight.intensity = 0.35;
                dirLight1.intensity = 0.20;
                dirLight2.intensity = 0.15;
                if (btn) btn.innerText = "{'💡 Soft Glow' if is_en else '💡 Da Mềm Mại'}";
                showToast("{'💡 Lighting: Soft Skin Tone' if is_en else '💡 Ánh Sáng: Dịu Nhẹ Mềm Da'}");
            }} else {{
                ambientLight.intensity = 0.70;
                headLight.intensity = 0.60;
                dirLight1.intensity = 0.45;
                dirLight2.intensity = 0.30;
                if (btn) btn.innerText = "{'💡 High Clarity' if is_en else '💡 Sắc Nét Cao'}";
                showToast("{'💡 Lighting: High Contrast Clarity' if is_en else '💡 Ánh Sáng: Tương Phản Rõ Nét'}");
            }}
            if (renderer && scene && camera) renderer.render(scene, camera);
        }}

        function copyLandmarksJSON() {{
            const jsonStr = JSON.stringify(currentLandmarks, null, 2);
            if (navigator.clipboard && navigator.clipboard.writeText) {{
                navigator.clipboard.writeText(jsonStr).then(() => {{
                    showToast("📋 18 Landmark Coordinates Copied to Clipboard!");
                }}).catch(() => {{
                    showToast("📋 " + Object.keys(currentLandmarks).length + " Landmarks Exported");
                }});
            }} else {{
                showToast("📋 " + Object.keys(currentLandmarks).length + " Landmarks Exported");
            }}
        }}

        function showToast(msg) {{
            const t = document.getElementById('toast-notify');
            if (t) {{
                t.innerText = msg;
                t.style.display = 'block';
                setTimeout(() => {{ t.style.display = 'none'; }}, 2200);
            }}
        }}

        function setCameraView(view) {{
            const dist = optimalDist;
            switch(view) {{
                case 'front':
                    camera.position.set(centerPoint.x, centerPoint.y, centerPoint.z + dist);
                    break;
                case 'left':
                    camera.position.set(centerPoint.x - dist, centerPoint.y, centerPoint.z + 30);
                    break;
                case 'right':
                    camera.position.set(centerPoint.x + dist, centerPoint.y, centerPoint.z + 30);
                    break;
                case 'top':
                    camera.position.set(centerPoint.x, centerPoint.y + dist, centerPoint.z + 30);
                    break;
                case 'center':
                    camera.position.set(centerPoint.x, centerPoint.y, centerPoint.z + dist);
                    break;
            }}
            if (controls.target) controls.target.copy(centerPoint);
            controls.update();
        }}

        function onWindowResize() {{
            const container = document.body;
            const w = container.clientWidth || window.innerWidth;
            const h = container.clientHeight || window.innerHeight;
            camera.aspect = w / h;
            camera.updateProjectionMatrix();
            renderer.setSize(w, h);
        }}

        function animate() {{
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }}
    </script>
</body>
</html>
"""
    components.html(html_content, height=height + 10)
