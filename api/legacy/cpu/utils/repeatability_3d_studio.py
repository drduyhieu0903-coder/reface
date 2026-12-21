"""
Trình Kết Xuất 3D WebGL Three.js Bản Đồ Nhiệt Sai Số Quét Lại (3D Repeatability Deviation Studio)
Hiển thị mô hình 3D sọ mặt với màu sắc bản đồ nhiệt phản ánh độ sai lệch hình học (mm)
giữa các lần quét khác nhau, thanh đo màu sắc Colorbar y khoa, và bộ công cụ trực tác 360°.
"""

import base64
import streamlit.components.v1 as components


def render_repeatability_3d_studio(
    heatmap_obj_text: str = "",
    rmse_mm: float = 0.0,
    mad_mm: float = 0.0,
    pct_under_05mm: float = 0.0,
    tier_name: str = "HẠNG A+",
    tier_color: str = "#10b981",
    height: int = 700,
    is_en: bool = False,
):
    """
    Renders an interactive Three.js WebGL 3D Studio showing the 3D surface deviation heatmap,
    clinical precision colorbar legend, and camera navigation tools.
    """
    lang = {
        "title": "SCAN REPEATABILITY & 3D DEVIATION HEATMAP STUDIO" if is_en else "STUDIO BẢN ĐỒ NHIỆT SAI SỐ ĐỘ LẶP LẠI QUÉT 3D",
        "badge": "1:1 METRIC COMPARISON" if is_en else "ĐỐI CHIẾU HÌNH HỌC 1:1 MM",
        "front_btn": "FRONT" if is_en else "CHÍNH DIỆN",
        "left_btn": "LEFT" if is_en else "NGHIÊNG T",
        "right_btn": "RIGHT" if is_en else "NGHIÊNG P",
        "top_btn": "TOP" if is_en else "TRÊN",
        "reset_cam_btn": "CENTER" if is_en else "TRỌNG TÂM",
        "mode_heat": "🔥 Heatmap" if is_en else "🔥 Bản Đồ Nhiệt",
        "mode_cad": "⚪ Monochromatic" if is_en else "⚪ Đơn Sắc CAD",
        "mode_wire": "🕸️ Wireframe" if is_en else "🕸️ Khung Dây",
        "tip": "💡 Rotate with left mouse, zoom with scroll wheel, pan with right click." if is_en else "💡 Giữ chuột trái để xoay 360°, con lăn để phóng to/thu nhỏ, chuột phải để tịnh tiến.",
    }

    obj_b64 = base64.b64encode(heatmap_obj_text.encode("utf-8")).decode("ascii") if heatmap_obj_text else ""

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Repeatability 3D Deviation Studio</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            user-select: none;
        }}
        body {{
            background: #090d16;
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
            background: rgba(15, 23, 42, 0.85);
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
            background: {tier_color}22;
            color: {tier_color};
            border: 1px solid {tier_color}66;
            border-radius: 6px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
        }}

        /* COLORBAR LEGEND */
        .colorbar-container {{
            position: absolute;
            top: 65px;
            right: 14px;
            background: rgba(15, 23, 42, 0.88);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 10px;
            padding: 12px 14px;
            z-index: 20;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
            display: flex;
            flex-direction: column;
            align-items: center;
            width: 140px;
            font-size: 11px;
        }}
        .colorbar-title {{
            font-weight: 700;
            color: #94a3b8;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-size: 10.5px;
            text-align: center;
        }}
        .colorbar-box {{
            display: flex;
            align-items: center;
            gap: 8px;
            height: 180px;
        }}
        .colorbar-gradient {{
            width: 18px;
            height: 100%;
            border-radius: 4px;
            background: linear-gradient(180deg, #ea580c 0%, #eab308 25%, #22c55e 50%, #06b6d4 75%, #2563eb 100%);
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        }}
        .colorbar-ticks {{
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            color: #e2e8f0;
            font-family: ui-monospace, SFMono-Regular, monospace;
            font-weight: 600;
            font-size: 10px;
        }}
        .colorbar-stats {{
            margin-top: 10px;
            padding-top: 8px;
            border-top: 1px solid rgba(255, 255, 255, 0.12);
            width: 100%;
            display: flex;
            flex-direction: column;
            gap: 4px;
            font-size: 10.5px;
        }}
        .stat-row {{
            display: flex;
            justify-content: space-between;
            color: #cbd5e1;
        }}
        .stat-val {{
            font-weight: 700;
            color: #38bdf8;
            font-family: ui-monospace, SFMono-Regular, monospace;
        }}

        .bottom-toolbar {{
            position: absolute;
            bottom: 12px;
            left: 12px;
            display: flex;
            gap: 8px;
            z-index: 20;
            background: rgba(15, 23, 42, 0.85);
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
            background: rgba(15, 23, 42, 0.85);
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
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/OBJLoader.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
    <div class="studio-header">
        <div class="studio-title">
            <span>🔬</span>
            <span>{lang['title']}</span>
        </div>
        <div class="studio-badge">{tier_name}</div>
    </div>

    <!-- COLORBAR LEGEND -->
    <div class="colorbar-container">
        <div class="colorbar-title">Deviation (mm)</div>
        <div class="colorbar-box">
            <div class="colorbar-gradient"></div>
            <div class="colorbar-ticks">
                <span>+1.5 mm</span>
                <span>+0.5 mm</span>
                <span>0.0 mm</span>
                <span>-0.5 mm</span>
                <span>-1.5 mm</span>
            </div>
        </div>
        <div class="colorbar-stats">
            <div class="stat-row">
                <span>RMSE:</span>
                <span class="stat-val">{rmse_mm:.3f} mm</span>
            </div>
            <div class="stat-row">
                <span>MAD:</span>
                <span class="stat-val">{mad_mm:.3f} mm</span>
            </div>
            <div class="stat-row">
                <span>≤0.5mm:</span>
                <span class="stat-val" style="color:#4ade80;">{pct_under_05mm:.1f}%</span>
            </div>
        </div>
    </div>

    <div class="hud-tip">{lang['tip']}</div>

    <div class="bottom-toolbar">
        <button class="tool-btn active" id="btn-mode-heat" onclick="setRenderMode('heat')">{lang['mode_heat']}</button>
        <button class="tool-btn" id="btn-mode-cad" onclick="setRenderMode('cad')">{lang['mode_cad']}</button>
        <button class="tool-btn" id="btn-mode-wire" onclick="setRenderMode('wire')">{lang['mode_wire']}</button>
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

        const rawObjText = safeDecodeB64("{obj_b64}");
        let scene, camera, renderer, controls;
        let faceMesh = null;
        let centerPoint = new THREE.Vector3(0, 0, 0);
        let optimalDist = 200;
        let heatMaterial, cadMaterial, wireMaterial;
        let currentMode = 'heat';

        init();
        animate();

        function init() {{
            const container = document.body;
            const width = container.clientWidth || window.innerWidth;
            const height = container.clientHeight || window.innerHeight;

            scene = new THREE.Scene();
            scene.background = new THREE.Color(0x090d16);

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

            // Balanced Soft Medical Lighting Rig
            const ambient = new THREE.AmbientLight(0xffffff, 0.85);
            scene.add(ambient);

            const headLight = new THREE.DirectionalLight(0xffffff, 0.45);
            headLight.position.set(0, 0, 1);
            camera.add(headLight);
            scene.add(camera);

            const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.30);
            dirLight1.position.set(100, 150, 200);
            scene.add(dirLight1);

            const dirLight2 = new THREE.DirectionalLight(0xf1f5f9, 0.20);
            dirLight2.position.set(-100, -50, 150);
            scene.add(dirLight2);

            loadFaceModel();

            window.addEventListener('resize', onWindowResize);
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
            const faceV = [];
            const faceVN = [];

            for (let i = 0; i < lines.length; i++) {{
                const line = lines[i].trim();
                if (!line || line.startsWith('#')) continue;

                if (line.startsWith('v ')) {{
                    const parts = line.split(/[ 	]+/);
                    rawVertices.push([parseFloat(parts[1]) || 0, parseFloat(parts[2]) || 0, parseFloat(parts[3]) || 0]);
                    if (parts.length >= 7) {{
                        rawColors.push([parseFloat(parts[4]) || 0.2, parseFloat(parts[5]) || 0.8, parseFloat(parts[6]) || 0.3]);
                    }}
                }} else if (line.startsWith('vn ')) {{
                    const parts = line.split(/[ 	]+/);
                    rawNormals.push([parseFloat(parts[1]) || 0, parseFloat(parts[2]) || 0, parseFloat(parts[3]) || 0]);
                }} else if (line.startsWith('f ')) {{
                    const parts = line.split(/[ 	]+/).slice(1);
                    if (parts.length >= 3) {{
                        for (let j = 1; j < parts.length - 1; j++) {{
                            const triParts = [parts[0], parts[j], parts[j + 1]];
                            for (let k = 0; k < 3; k++) {{
                                const tp = triParts[k];
                                const segs = tp.split('/');
                                const vIdx = parseInt(segs[0], 10) - 1;
                                const vnIdx = segs.length > 2 && segs[2] ? (parseInt(segs[2], 10) - 1) : -1;
                                faceV.push(vIdx);
                                faceVN.push(vnIdx);
                            }}
                        }}
                    }}
                }}
            }}

            if (faceV.length === 0) return null;

            // Precompute smooth vertex normals across rawVertices topology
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
                return;
            }}

            try {{
                heatMaterial = new THREE.MeshPhongMaterial({{
                    vertexColors: true,
                    color: 0xffffff,
                    shininess: 0,
                    specular: 0x000000,
                    side: THREE.DoubleSide,
                    flatShading: false
                }});

                cadMaterial = new THREE.MeshPhongMaterial({{
                    color: 0x94a3b8,
                    shininess: 10,
                    specular: 0x222222,
                    side: THREE.DoubleSide,
                    flatShading: false
                }});

                wireMaterial = new THREE.MeshBasicMaterial({{
                    color: 0x38bdf8,
                    wireframe: true,
                    side: THREE.DoubleSide
                }});

                const geom = parseOBJInline(rawObjText);
                if (geom) {{
                    const meshObj = new THREE.Mesh(geom, heatMaterial);
                    meshObj.name = "faceMesh";
                    scene.add(meshObj);
                    faceMesh = meshObj;

                    const bbox = new THREE.Box3().setFromObject(meshObj);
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
                }} else {{
                    createFallbackFace();
                }}
            }} catch (err) {{
                console.error("OBJ load note:", err);
                createFallbackFace();
            }}
        }}

        function createFallbackFace() {{
            const geom = new THREE.SphereGeometry(65, 48, 48);
            geom.scale(0.95, 1.25, 0.85);
            const mat = new THREE.MeshPhongMaterial({{
                color: 0x22c55e,
                shininess: 0,
                specular: 0x000000,
                side: THREE.DoubleSide,
                flatShading: false
            }});
            const mesh = new THREE.Mesh(geom, mat);
            scene.add(mesh);
            faceMesh = mesh;
            optimalDist = 200;
            controls.target.copy(centerPoint);
            camera.position.set(centerPoint.x, centerPoint.y, centerPoint.z + optimalDist);
            controls.update();
        }}

        function setRenderMode(mode) {{
            currentMode = mode;
            document.getElementById('btn-mode-heat').classList.toggle('active', mode === 'heat');
            document.getElementById('btn-mode-cad').classList.toggle('active', mode === 'cad');
            document.getElementById('btn-mode-wire').classList.toggle('active', mode === 'wire');

            if (!faceMesh) return;
            if (mode === 'heat') {{
                faceMesh.material = heatMaterial;
            }} else if (mode === 'cad') {{
                faceMesh.material = cadMaterial;
            }} else if (mode === 'wire') {{
                faceMesh.material = wireMaterial;
            }}
            if (renderer && scene && camera) renderer.render(scene, camera);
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
