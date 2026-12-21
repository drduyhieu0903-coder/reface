"""
Three.js based 3D viewers rendered via streamlit.components.v1.html.

1. render_landmark_picker  -> wizard for selecting the 5 anatomical landmarks
2. render_heatmap_viewer    -> signed-distance heatmap with live opacity threshold
"""

from __future__ import annotations

import json
from string import Template

import streamlit as st

LANDMARK_COLORS = {
    "Glabella": "#FF5252",
    "Pronasale": "#FFD600",
    "Subnasale": "#00E676",
    "Pogonion": "#40C4FF",
    "Left Exocanthion": "#E040FB",
    "Right Exocanthion": "#FF6E40",
}

LANDMARK_HINTS = {
    "Glabella": "Điểm nhô cao nhất giữa hai chân mày",
    "Pronasale": "Chóp mũi (điểm nhô ra trước nhất)",
    "Subnasale": "Điểm dưới chân mũi, tiếp giáp môi trên",
    "Pogonion": "Điểm nhô ra trước nhất của cằm",
    "Left Exocanthion": "Bờ ngoài góc mắt TRÁI (theo bệnh nhân)",
    "Right Exocanthion": "Bờ ngoài góc mắt PHẢI (theo bệnh nhân)",
}


_COMMON_CSS = """
* { margin:0; padding:0; box-sizing:border-box; }
body {
    overflow:hidden;
    background:#060c14;
    font-family:'Inter','Segoe UI',sans-serif;
    user-select:none; touch-action:none;
}
canvas { width:100%; height:100%; display:block; outline:none; touch-action:none; }

.side-indicator {
    position:absolute; top:50%; transform:translateY(-50%);
    font-family:'Space Grotesk',sans-serif; font-size:34px; font-weight:800;
    pointer-events:none; z-index:150; opacity:0.65; text-align:center;
    letter-spacing:-0.03em;
}
.side-indicator.left-side  { left:16px; color:#ef4444; text-shadow:0 0 14px rgba(239,68,68,0.5); }
.side-indicator.right-side { right:16px; color:#10b981; text-shadow:0 0 14px rgba(16,185,129,0.5); }

.nav-panel {
    position:absolute; top:12px; right:12px;
    background:rgba(6,12,20,0.82); backdrop-filter:blur(12px);
    border-radius:8px; padding:5px; border:1px solid rgba(255,255,255,0.07);
    box-shadow:0 4px 24px rgba(0,0,0,0.5); display:flex; gap:4px; z-index:200;
}
.nav-btn {
    background:transparent; color:rgba(255,255,255,0.4);
    border:1px solid rgba(255,255,255,0.07); border-radius:5px;
    font-family:'Space Grotesk',sans-serif; font-size:10px; font-weight:600;
    padding:5px 10px; cursor:pointer; letter-spacing:0.06em; text-transform:uppercase;
    transition:all 0.15s ease;
}
.nav-btn:hover {
    background:rgba(0,194,255,0.1); border-color:rgba(0,194,255,0.3); color:#00c2ff;
}

.info-hud {
    position:absolute; bottom:14px; left:50%; transform:translateX(-50%);
    background:rgba(0,0,0,0.75); backdrop-filter:blur(10px);
    padding:5px 18px; border-radius:20px;
    font-family:'JetBrains Mono',monospace; font-size:10px;
    color:rgba(255,255,255,0.4); pointer-events:none;
    border:1px solid rgba(255,255,255,0.07); text-align:center; max-width:85%;
    white-space:nowrap; letter-spacing:0.02em;
}
.info-hud b { color:#00c2ff; font-weight:600; }

.marker-label {
    position:absolute; color:#fff; font-family:'JetBrains Mono',monospace;
    font-size:10px; font-weight:500; padding:2px 7px; border-radius:4px;
    pointer-events:none; white-space:nowrap;
    border:1px solid rgba(255,255,255,0.2); backdrop-filter:blur(4px);
}

.legend-box {
    position:absolute; top:108px; left:12px;
    background:rgba(6,12,20,0.82); backdrop-filter:blur(12px);
    border-radius:8px; padding:10px 12px;
    color:#cbd5e1; font-family:'Inter',sans-serif; font-size:10px;
    border:1px solid rgba(255,255,255,0.07); box-shadow:0 4px 24px rgba(0,0,0,0.4);
    min-width:148px;
}
.legend-col { display:flex; flex-direction:column; gap:4px; }
.legend-label { display:flex; align-items:center; gap:7px; color:#64748b; font-size:10px; }
.legend-color { width:10px; height:10px; border-radius:2px; flex-shrink:0; }

/* POINT MEASUREMENT TOOL */
.measure-label {
    position:absolute; color:#fff; background:rgba(239,68,68,0.9);
    padding:1px 5px; border-radius:3px; font-family:'JetBrains Mono',monospace;
    font-size:10px; font-weight:600; pointer-events:none;
    transform:translate(-50%,-50%); z-index:500;
}
.measure-distance {
    position:absolute; background:#00c2ff; color:#060c14;
    padding:3px 9px; border-radius:10px; font-family:'JetBrains Mono',monospace;
    font-size:13px; font-weight:700; pointer-events:none;
    transform:translate(-50%,-50%); box-shadow:0 3px 12px rgba(0,194,255,0.4); z-index:500;
}
#point-tooltip {
    position:absolute; display:none; background:rgba(6,12,20,0.95);
    border:1px solid rgba(0,194,255,0.3); border-radius:8px; padding:9px 12px;
    color:#f1f5f9; font-family:'JetBrains Mono',monospace; font-size:11px;
    pointer-events:none; z-index:1000; box-shadow:0 4px 20px rgba(0,0,0,0.7);
    backdrop-filter:blur(10px); min-width:130px;
}
#point-tooltip .deviation-value { font-size:20px; font-weight:600; text-shadow:0 0 8px currentColor; }
#point-tooltip .deviation-label { font-family:'Inter',sans-serif; font-size:9px; text-transform:uppercase; letter-spacing:0.1em; opacity:0.6; margin-bottom:1px; }
#point-tooltip .coords { font-family:'Inter',sans-serif; font-size:9px; opacity:0.4; margin-top:4px; }
#cursor-ring {
    position:absolute; width:36px; height:36px;
    border:1.5px solid rgba(0,194,255,0.55); border-radius:50%;
    pointer-events:none; z-index:999; display:none; transform:translate(-50%,-50%);
    box-shadow:0 0 12px rgba(0,194,255,0.25); transition:border-color 0.1s;
}
#cursor-cross { position:absolute; width:12px; height:12px; pointer-events:none; z-index:999; display:none; }
#cursor-cross::before,#cursor-cross::after { content:''; position:absolute; background:rgba(0,194,255,0.7); }
#cursor-cross::before { width:1px; height:12px; left:50%; top:0; transform:translateX(-50%); }
#cursor-cross::after  { width:12px; height:1px; left:0; top:50%; transform:translateY(-50%); }
"""

_THREE_SCRIPTS = """
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@300;400;500&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/OBJLoader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/MTLLoader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/tween.js/18.6.4/tween.umd.js"></script>
"""

_VIEW_TWEEN_JS = """
function setView(v, d) {
    const views = {
        'front':    {p:{x:0,y:0,z:d},   u:{x:0,y:1,z:0}},
        'left':     {p:{x:-d,y:0,z:0},  u:{x:0,y:1,z:0}},
        'right':    {p:{x:d,y:0,z:0},   u:{x:0,y:1,z:0}},
        'top':      {p:{x:0,y:d,z:0},   u:{x:0,y:0,z:-1}},
        'bottom':   {p:{x:0,y:-d,z:0},  u:{x:0,y:0,z:1}},
        '45right':  {p:{x:d*0.75,y:0,z:d*0.75}, u:{x:0,y:1,z:0}},
    };
    const t = views[v]; if(!t) return;
    new TWEEN.Tween(controls.target).to({x:0,y:0,z:0}, 500).easing(TWEEN.Easing.Cubic.InOut).start();
    new TWEEN.Tween(camera.position).to(t.p, 700).easing(TWEEN.Easing.Cubic.InOut)
        .onUpdate(() => { camera.up.copy(t.u); }).start();
}
function animateLoop() {
    requestAnimationFrame(animateLoop);
    TWEEN.update();
    controls.update();
    renderer.render(scene, camera);
}
"""


# --------------------------------------------------------------------------- #
# 1. Landmark Picker
# --------------------------------------------------------------------------- #

_LANDMARK_PICKER_TEMPLATE = """
<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>$common_css
.wizard-panel {
    position:absolute; top:12px; left:12px;
    background:rgba(6,12,20,0.88); backdrop-filter:blur(14px);
    border-radius:9px; padding:14px 16px; border:1px solid rgba(255,255,255,0.08);
    box-shadow:0 4px 24px rgba(0,0,0,0.6); color:#cbd5e1; max-width:250px; z-index:200;
    font-family:'Inter', sans-serif;
}
.wizard-title { font-family:'Space Grotesk',sans-serif; font-size:9px; font-weight:700; letter-spacing:0.12em; color:#334155; text-transform:uppercase; margin-bottom:8px; }
.wizard-name { font-family:'Space Grotesk',sans-serif; font-size:16px; font-weight:700; color:#00c2ff; margin-bottom:3px; letter-spacing:-0.01em; }
.wizard-hint { font-family:'Inter',sans-serif; font-size:11px; color:#475569; line-height:1.5; }
.wizard-list { margin-top:10px; font-size:11px; border-top:1px solid rgba(255,255,255,0.06); padding-top:8px; display:flex; flex-direction:column; gap:2px; }
.wizard-item { display:flex; align-items:center; gap:8px; padding:3px 0; opacity:.35; transition:opacity 0.15s ease; cursor:pointer; font-family:'Inter',sans-serif; }
.wizard-item:hover { opacity:0.75; }
.wizard-item.done { opacity:0.85; color:#10b981; }
.wizard-item.active { opacity:1; color:#00c2ff; font-weight:600; }
.wizard-dot { width:7px; height:7px; border-radius:50%; flex-shrink:0; border:1.5px solid rgba(255,255,255,.2); transition:all 0.2s ease; }
.wizard-item.done .wizard-dot { background:#10b981; border-color:#10b981; box-shadow:0 0 5px #10b981; }
.wizard-item.active .wizard-dot { background:#00c2ff; border-color:#00c2ff; box-shadow:0 0 5px #00c2ff; }
</style>
$three_scripts
</head>
<body>
<div id="label-R" style="position: absolute; color: #ff3333; font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 700; pointer-events: none; text-shadow: 0 0 10px rgba(255, 51, 51, 0.6); z-index: 150;">R</div>
<div id="label-L" style="position: absolute; color: #33ff33; font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 700; pointer-events: none; text-shadow: 0 0 10px rgba(51, 255, 51, 0.6); z-index: 150;">L</div>
<div class="wizard-panel">
    <div class="wizard-title">WIZARD CHỌN ĐIỂM MỐC</div>
    <div class="wizard-name" id="wname"></div>
    <div class="wizard-hint" id="whint"></div>
    <div class="wizard-list" id="wlist"></div>
</div>
<div class="nav-panel">
    <div class="nav-btn" id="btn-measure" onclick="toggleMeasureMode()" style="border-color:#ff3333; color:#ff3333;">📏 ĐO ĐIỂM (TẮT)</div>
    <div class="nav-btn" onclick="setView('front', currentZoom*0.8)">FRONT</div>
    <div class="nav-btn" onclick="setView('left', currentZoom*0.8)">LEFT</div>
    <div class="nav-btn" onclick="setView('right', currentZoom*0.8)">RIGHT</div>
    <div class="nav-btn" onclick="setView('top', currentZoom*0.8)">TOP</div>
    <div class="nav-btn" onclick="setView('bottom', currentZoom*0.8)">BOTTOM</div>
</div>
<div class="info-hud" id="hud">Nhấp vào điểm mốc để chọn hoặc kéo thả điểm mốc để tinh chỉnh</div>
<script>
// Helper to convert base64 to Float32Array
function b64ToFloat32(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
}
// Helper to convert base64 to Uint32Array
function b64ToUint32(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Uint32Array(bytes.buffer);
}

let camera, controls, scene, renderer, raycaster, mouse, posR, posL;
let currentZoom = 200;
let maxDim = 200;
let targetObject = null;
const markers = {};
const labels = {};
const COLORS = $colors_json;
const HINTS = $hints_json;
const NAMES = $names_json;
const EXISTING = {};
let CURRENT = 'Glabella';
let draggedLandmark = null;
let isDragging = false;
let startX, startY;

let isMeasureMode = false;
let measurePoints = [];
let measureLine = null;
let measureLabels = [];

function toggleMeasureMode() {
    isMeasureMode = !isMeasureMode;
    const btn = document.getElementById('btn-measure');
    if (isMeasureMode) {
        btn.innerHTML = '📏 ĐO ĐIỂM (BẬT)';
        btn.style.background = 'rgba(255, 51, 51, 0.3)';
        btn.style.color = '#fff';
        document.getElementById('hud').innerHTML = '<b>[CHẾ ĐỘ ĐO]</b> Nhấp 2 điểm trên mô hình để đo khoảng cách.';
        clearMeasure();
    } else {
        btn.innerHTML = '📏 ĐO ĐIỂM (TẮT)';
        btn.style.background = '';
        btn.style.color = '#ff3333';
        document.getElementById('hud').innerHTML = 'Nhấp vào điểm mốc để chọn hoặc kéo thả điểm mốc để tinh chỉnh';
        clearMeasure();
    }
}

function clearMeasure() {
    for (let p of measurePoints) scene.remove(p);
    if (measureLine) scene.remove(measureLine);
    for (let l of measureLabels) if (l.parentElement) l.parentElement.removeChild(l);
    measurePoints = [];
    measureLine = null;
    measureLabels = [];
}

function triggerParentSync() {
    try {
        const parentDoc = window.parent.document;
        const buttons = parentDoc.querySelectorAll('button');
        for (let btn of buttons) {
            if (btn.textContent.includes('Đồng bộ điểm mốc')) {
                btn.click();
                break;
            }
        }
    } catch(e) {
        console.warn("Parent sync failed", e);
    }
}

function selectLandmark(name) {
    CURRENT = name;
    updateWizardList();
    updateActiveLandmarkUI();
    try {
        window.parent.localStorage.setItem('fa_active_landmark', name);
        triggerParentSync();
    } catch(e){}
}

function updateWizardList() {
    let html = '';
    for (const name of NAMES) {
        const done = !!markers[name] || (EXISTING[name] != null);
        const active = (name === CURRENT);
        html += '<div class="wizard-item'+(done?' done':'')+(active?' active':'')+'" onclick="selectLandmark(&#39;'+name+'&#39;)">' +
                '<div class="wizard-dot" style="background:'+(done?COLORS[name]:'transparent')+'"></div>' +
                name + (done?' ✓':'') + '</div>';
    }
    document.getElementById('wlist').innerHTML = html;
}

function updateActiveLandmarkUI() {
    const wnameEl = document.getElementById('wname');
    const whintEl = document.getElementById('whint');
    if (!wnameEl || !whintEl) return;
    
    let allDone = true;
    for (const name of NAMES) {
        if (!markers[name] && !EXISTING[name]) {
            allDone = false;
            break;
        }
    }
    
    if (allDone) {
        wnameEl.innerText = "✅ Đã chọn đủ 6 điểm";
        whintEl.innerText = "Nhấn “Tính toán” ở thanh bên để chạy thuật toán.";
    } else {
        wnameEl.innerText = CURRENT;
        whintEl.innerText = HINTS[CURRENT] || "";
    }
}

function init() {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f19);
    camera = new THREE.PerspectiveCamera(45, window.innerWidth/window.innerHeight, 0.1, 5000);
    renderer = new THREE.WebGLRenderer({antialias:true});
    renderer.setSize(window.innerWidth, $height);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.outputEncoding = THREE.sRGBEncoding;
    document.body.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = 0.08;

    raycaster = new THREE.Raycaster();
    mouse = new THREE.Vector2();

    // Add lighting for MeshStandardMaterial
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambientLight);
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.55);
    dirLight1.position.set(200, 300, 400);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.35);
    dirLight2.position.set(-200, 100, -200);
    scene.add(dirLight2);

    const mtlLoader = new THREE.MTLLoader();
    const materials = mtlLoader.parse(atob("$mtl_b64"));
    materials.preload();
    
    // Load texture directly from base64 if provided
    const texLoader = new THREE.TextureLoader();
    const tex = "$texture_uri" ? texLoader.load("$texture_uri") : null;
    if (tex) tex.encoding = THREE.sRGBEncoding;

    for (const key in materials.materials) {
        const mat = materials.materials[key];
        const standardMat = new THREE.MeshStandardMaterial({
            map: tex || mat.map,
            color: (tex || mat.map) ? 0xffffff : 0xe8beac,
            roughness: 0.7,
            side: THREE.DoubleSide
        });
        materials.materials[key] = standardMat;
    }

    // Visual object from OBJLoader with Photorealistic Patient Skin Tone
    const objLoader = new THREE.OBJLoader();
    objLoader.setMaterials(materials);
    const object = objLoader.parse(atob("$obj_b64"));
    object.traverse((child) => {
        if (child.isMesh) {
            const hasCols = child.geometry && child.geometry.attributes && child.geometry.attributes.color && child.geometry.attributes.color.count > 0;
            if (tex) {
                child.material.map = tex;
                child.material.color.setHex(0xffffff);
                child.material.vertexColors = false;
            } else if (hasCols) {
                child.material.vertexColors = true;
                child.material.color.setHex(0xffffff);
            } else {
                child.material.color.setHex(0xe8beac);
                child.material.vertexColors = false;
            }
            child.material.roughness = 0.65;
            child.material.needsUpdate = true;
        }
    });
    
    // Áp dụng scale và translation để khớp với Python mesh
    const scaleFactor = parseFloat("$scale_factor");
    object.scale.set(scaleFactor, scaleFactor, scaleFactor);
    object.position.set(parseFloat("$trans_x"), parseFloat("$trans_y"), parseFloat("$trans_z"));
    object.updateMatrixWorld(true);

    // Guaranteed intersectable mesh from raw buffers
    const positions = b64ToFloat32("$vertices_b64");
    const indices = b64ToUint32("$faces_b64");
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    if (indices.length > 0) geom.setIndex(new THREE.BufferAttribute(indices, 1));
    geom.computeVertexNormals();
    geom.computeBoundingBox();
    geom.computeBoundingSphere();
    const invMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false });
    const raycastMesh = new THREE.Mesh(geom, invMat);
    scene.add(raycastMesh);

    const box = new THREE.Box3().setFromObject(object);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    maxDim = Math.max(size.x, size.y, size.z);
    
    // Position L & R label indicators in 3D
    const offset = size.x * 0.55;
    posR = new THREE.Vector3(center.x - offset, center.y, center.z);
    posL = new THREE.Vector3(center.x + offset, center.y, center.z);

    currentZoom = maxDim > 0 ? maxDim * 1.6 : 200;
    camera.position.set(0, 0, currentZoom);
    controls.target.copy(center);

    scene.add(object);
    targetObject = raycastMesh;

    // Xóa hoặc khôi phục markers từ localStorage
    const shouldClear = "$clear_storage" === "true";
    if (shouldClear) {
        try {
            window.parent.localStorage.removeItem('fa_landmarks_picked');
            window.parent.localStorage.setItem('fa_active_landmark', NAMES[0]);
        } catch(e) {}
    } else {
        try {
            const stored = window.parent.localStorage.getItem('fa_landmarks_picked');
            if (stored && stored !== 'null' && stored !== '') {
                const parsed = JSON.parse(stored);
                for (const name in parsed) {
                    if (parsed[name]) {
                        EXISTING[name] = parsed[name];
                        addOrUpdateMarker(name, parsed[name]);
                    }
                }
            }
        } catch(e) {
            console.warn("Failed to load existing markers from localStorage", e);
        }
    }
    
    // Load current landmark active selection from localStorage
    try {
        const active = window.parent.localStorage.getItem('fa_active_landmark');
        if (active && NAMES.includes(active)) {
            CURRENT = active;
        }
    } catch(e) {}

    updateWizardList();
    updateActiveLandmarkUI();

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth/window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, $height);
    });

    animateLoop();
}

function updateLRLabels() {
    const labelR = document.getElementById('label-R');
    const labelL = document.getElementById('label-L');
    if (!labelR || !labelL || !posR || !posL) return;
    
    const rect = renderer.domElement.getBoundingClientRect();
    
    const vR = posR.clone().project(camera);
    const xR = (vR.x + 1) / 2 * rect.width + rect.left;
    const yR = -(vR.y - 1) / 2 * rect.height + rect.top;
    
    const vL = posL.clone().project(camera);
    const xL = (vL.x + 1) / 2 * rect.width + rect.left;
    const yL = -(vL.y - 1) / 2 * rect.height + rect.top;
    
    // check if behind camera
    const tempR = posR.clone().applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
    if (tempR.z > 1) {
        labelR.style.display = 'none';
    } else {
        labelR.style.display = 'block';
        labelR.style.left = (xR - 10) + 'px';
        labelR.style.top = (yR - 16) + 'px';
    }
    
    const tempL = posL.clone().applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
    if (tempL.z > 1) {
        labelL.style.display = 'none';
    } else {
        labelL.style.display = 'block';
        labelL.style.left = (xL - 10) + 'px';
        labelL.style.top = (yL - 16) + 'px';
    }
}

function onPointerDown(event) {
    if (event.button !== 0) return;
    startX = event.clientX;
    startY = event.clientY;
    
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    
    // Check if clicked on an existing marker first
    const markerObjects = Object.values(markers);
    const hits = raycaster.intersectObjects(markerObjects, true);

    if (hits.length > 0) {
        let clickedObj = hits[0].object;
        let foundName = null;
        for (const name in markers) {
            const group = markers[name];
            if (group === clickedObj || clickedObj.parent === group) {
                foundName = name;
                break;
            }
        }
        if (foundName) {
            selectLandmark(foundName);
            draggedLandmark = foundName;
            isDragging = true;
            controls.enabled = false;
            return;
        }
    }
}

function onPointerMove(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    if (isDragging && draggedLandmark) {
        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObject(targetObject, true);
        if (hits.length > 0) {
            const p = hits[0].point;
            updateMarkerPosition(draggedLandmark, [p.x, p.y, p.z]);
            document.getElementById('hud').innerHTML =
                'Đang kéo <b>'+draggedLandmark+'</b>: ('+p.x.toFixed(1)+', '+p.y.toFixed(1)+', '+p.z.toFixed(1)+') mm';
        }
        return;
    }

    // Change cursor to pointer when hovering over markers
    raycaster.setFromCamera(mouse, camera);
    const markerObjects = Object.values(markers);
    const hits = raycaster.intersectObjects(markerObjects, true);
    if (hits.length > 0) {
        renderer.domElement.style.cursor = 'pointer';
        controls.enabled = false;
    } else {
        renderer.domElement.style.cursor = 'default';
        if (!isDragging) controls.enabled = true;
    }
}

function onPointerUp(event) {
    const diffX = Math.abs(event.clientX - startX);
    const diffY = Math.abs(event.clientY - startY);
    const isClick = (diffX < 4 && diffY < 4);

    if (isDragging && draggedLandmark) {
        const pos = markers[draggedLandmark].position;
        syncToParent(draggedLandmark, [pos.x, pos.y, pos.z]);
        document.getElementById('hud').innerHTML =
            '<b>'+draggedLandmark+'</b> đã cập nhật vị trí: ('+pos.x.toFixed(1)+', '+pos.y.toFixed(1)+', '+pos.z.toFixed(1)+') mm.';
        isDragging = false;
        draggedLandmark = null;
    } else if (isClick) {
        // Place landmark — raycast trực tiếp lên da
        raycaster.setFromCamera(mouse, camera);
        const faceHits = raycaster.intersectObject(targetObject, true);
        if (faceHits.length > 0) {
            const hit = faceHits[0];
            let p = hit.point.clone();
            
            if (isMeasureMode) {
                if (measurePoints.length === 2) {
                    clearMeasure();
                }
                const markerSize = maxDim * 0.007;
                const geo = new THREE.SphereGeometry(markerSize, 16, 16);
                const mat = new THREE.MeshBasicMaterial({ color: 0xff3333 });
                const sphere = new THREE.Mesh(geo, mat);
                sphere.position.copy(p);
                scene.add(sphere);
                measurePoints.push(sphere);
                
                const label = document.createElement('div');
                label.className = 'measure-label';
                label.innerHTML = measurePoints.length;
                document.body.appendChild(label);
                measureLabels.push(label);
                
                if (measurePoints.length === 2) {
                    const p1 = measurePoints[0].position;
                    const p2 = measurePoints[1].position;
                    const dist = p1.distanceTo(p2);
                    
                    const lineMat = new THREE.LineBasicMaterial({ color: 0x00f2fe, linewidth: 2, depthTest: false });
                    const lineGeo = new THREE.BufferGeometry().setFromPoints([p1, p2]);
                    measureLine = new THREE.Line(lineGeo, lineMat);
                    scene.add(measureLine);
                    
                    const dLabel = document.createElement('div');
                    dLabel.className = 'measure-distance';
                    dLabel.innerHTML = dist.toFixed(2) + ' mm';
                    document.body.appendChild(dLabel);
                    measureLabels.push(dLabel);
                    
                    document.getElementById('hud').innerHTML = 'Khoảng cách đo được: <b style="color:#00f2fe;font-size:16px;">' + dist.toFixed(2) + ' mm</b>. Nhấp điểm mới để đo lại.';
                }
            } else if (CURRENT) {
                addOrUpdateMarker(CURRENT, [p.x, p.y, p.z]);
                syncToParent(CURRENT, [p.x, p.y, p.z]);
                document.getElementById('hud').innerHTML =
                    '<b>'+CURRENT+'</b> đã ghi nhận: ('+p.x.toFixed(1)+', '+p.y.toFixed(1)+', '+p.z.toFixed(1)+') mm.';
            }
        }
    }
    controls.enabled = true;
}

function updateMarkerPosition(name, point) {
    if (markers[name]) {
        markers[name].position.set(point[0], point[1], point[2]);
    }
}

function addOrUpdateMarker(name, point) {
    if (markers[name]) {
        scene.remove(markers[name]);
        if (labels[name]) labels[name].remove();
    }
    const color = parseInt(COLORS[name].replace('#','0x'));
    
    // Marker style
    const markerSize = maxDim * 0.010;  // 1.0% of face dimension
    const geo = new THREE.SphereGeometry(markerSize, 16, 16);
    const mat = new THREE.MeshBasicMaterial({ color: color });
    const sphere = new THREE.Mesh(geo, mat);
    sphere.position.set(point[0], point[1], point[2]);
    scene.add(sphere);
    markers[name] = sphere;

    const label = document.createElement('div');
    label.className = 'marker-label';
    label.style.background = 'rgba(13, 25, 41, 0.8)';
    label.style.borderColor = COLORS[name];
    label.style.boxShadow = '0 0 8px ' + COLORS[name];
    label.innerHTML = '<span style="color:' + COLORS[name] + '; font-weight:bold; margin-right:4px;">●</span>' + name;
    document.body.appendChild(label);
    labels[name] = label;

    (function update() {
        if (!label.parentElement) return;
        const v = sphere.position.clone().project(camera);
        const rect = renderer.domElement.getBoundingClientRect();
        const x = (v.x+1)/2*rect.width + rect.left;
        const y = -(v.y-1)/2*rect.height + rect.top;
        label.style.left = (x+12)+'px';
        label.style.top = (y-12)+'px';
        
        // hide marker labels if they go behind camera
        const tempV = sphere.position.clone().applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
        if (tempV.z > 1) {
            label.style.display = 'none';
        } else {
            label.style.display = 'block';
        }
        
        requestAnimationFrame(update);
    })();
    updateWizardList();
}

// FIX #6: Removed setInterval(250ms) polling — sync only via button click
function syncToParent(name, point) {
    try {
        let all = {};
        try { all = JSON.parse(window.parent.localStorage.getItem('fa_landmarks_picked') || '{}'); } catch(e) {}
        all[name] = point;
        window.parent.localStorage.setItem('fa_landmarks_picked', JSON.stringify(all));
        triggerParentSync();
    } catch(e) { console.warn('sync failed', e); }
}

function updateMeasureLabels() {
    for (let i = 0; i < measureLabels.length; i++) {
        const label = measureLabels[i];
        if (!label.parentElement) continue;
        let p;
        if (i < 2) {
            p = measurePoints[i].position.clone();
        } else {
            p = measurePoints[0].position.clone().lerp(measurePoints[1].position, 0.5);
        }
        const v = p.project(camera);
        const rect = renderer.domElement.getBoundingClientRect();
        const x = (v.x+1)/2*rect.width + rect.left;
        const y = -(v.y-1)/2*rect.height + rect.top;
        label.style.left = x + 'px';
        label.style.top = y + 'px';
        
        const tempV = p.applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
        label.style.display = tempV.z > 1 ? 'none' : 'block';
    }
}

$view_tween_js

function animateLoop() {
    requestAnimationFrame(animateLoop);
    TWEEN.update();
    controls.update();
    updateLRLabels();
    updateMeasureLabels();
    renderer.render(scene, camera);
}

init();
</script>
</body></html>
"""


def render_landmark_picker(
    vertices_b64: str,
    faces_b64: str,
    obj_b64: str,
    mtl_b64: str,
    landmarks: dict,
    current_landmark: str | None,
    landmark_names: list[str],
    scale_factor: float = 1.0,
    translation: list[float] = [0.0, 0.0, 0.0],
    texture_uri: str | None = None,
    height: int = 620,
):
    # Nếu không có landmark nào → xóa localStorage khi init viewer
    has_any = any(v is not None for v in landmarks.values())
    html = Template(_LANDMARK_PICKER_TEMPLATE).safe_substitute(
        common_css=_COMMON_CSS,
        three_scripts=_THREE_SCRIPTS,
        view_tween_js=_VIEW_TWEEN_JS,
        vertices_b64=vertices_b64,
        faces_b64=faces_b64,
        obj_b64=obj_b64,
        mtl_b64=mtl_b64,
        texture_uri=texture_uri or "",
        height=height,
        colors_json=json.dumps(LANDMARK_COLORS),
        hints_json=json.dumps(LANDMARK_HINTS),
        names_json=json.dumps(landmark_names),
        scale_factor=scale_factor,
        trans_x=translation[0],
        trans_y=translation[1],
        trans_z=translation[2],
        clear_storage="false" if has_any else "true",
    )
    import streamlit.components.v1 as components
    components.html(html, height=height)


# --------------------------------------------------------------------------- #
# 2. Heatmap Viewer
# --------------------------------------------------------------------------- #

_HEATMAP_TEMPLATE = """
<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>$common_css
.ctrl-panel {
    position:absolute; top:12px; left:12px; z-index:200;
    display:flex; flex-direction:column; gap:6px;
    background:rgba(6,12,20,0.85); backdrop-filter:blur(12px);
    border:1px solid rgba(255,255,255,0.07); border-radius:8px; padding:10px 12px;
    box-shadow:0 4px 24px rgba(0,0,0,0.5); min-width:240px;
}
.toggle-group { display:flex; gap:3px; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06); border-radius:7px; padding:3px; }
.toggle-btn { cursor:pointer; background:transparent; color:rgba(255,255,255,0.32); border:1px solid transparent; border-radius:5px; padding:4px 10px; font-family:'Space Grotesk',sans-serif; font-size:10px; font-weight:600; letter-spacing:0.07em; text-transform:uppercase; transition:all 0.15s ease; white-space:nowrap; user-select:none; text-align:center; flex:1; }
.toggle-btn.active { background:rgba(0,194,255,0.14); color:#00c2ff; border-color:rgba(0,194,255,0.35); box-shadow:0 0 10px rgba(0,194,255,0.15); }
.toggle-btn:hover:not(.active) { background:rgba(255,255,255,0.05); color:rgba(255,255,255,0.6); border-color:rgba(255,255,255,0.1); }
.ctrl-panel input[type=range] {
    -webkit-appearance:none; width:100%; height:4px; background:rgba(255,255,255,0.1);
    border-radius:2px; outline:none;
}
.ctrl-panel input[type=range]::-webkit-slider-thumb {
    -webkit-appearance:none; width:12px; height:12px; border-radius:50%;
    background:#00c2ff; box-shadow:0 0 6px #00c2ff; cursor:pointer;
    transition: transform 0.1s;
}
.ctrl-panel input[type=range]::-webkit-slider-thumb:hover {
    transform: scale(1.25);
}
</style>
$three_scripts
</head>
<body>
<div id="label-R" style="position: absolute; color: #ff3333; font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 700; pointer-events: none; text-shadow: 0 0 10px rgba(255, 51, 51, 0.6); z-index: 150;">R</div>
<div id="label-L" style="position: absolute; color: #33ff33; font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 700; pointer-events: none; text-shadow: 0 0 10px rgba(51, 255, 51, 0.6); z-index: 150;">L</div>

<!-- POINT MEASUREMENT TOOL -->
<div id="cursor-cross"></div>
<div id="cursor-ring"></div>
<div id="point-tooltip">
    <div class="deviation-label">Độ lệch (Deviation)</div>
    <div class="deviation-value" id="deviation-val">0.00 mm</div>
    <div class="coords" id="deviation-coords">X: 0.0 | Y: 0.0 | Z: 0.0</div>
</div>

<div class="ctrl-panel">
    <div style="font-family:'Space Grotesk',sans-serif; font-size:9px; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:#00c2ff; margin-bottom:2px; padding-left:2px;">Công cụ đo</div>
    <div class="toggle-group">
        <div class="toggle-btn active" id="btn-signed" onclick="setColorMode(0)">Signed ±d</div>
        <div class="toggle-btn" id="btn-mag" onclick="setColorMode(1)">|d| Mag</div>
        <div class="toggle-btn" id="btn-wire" onclick="toggleWire()">Wire</div>
        <div class="toggle-btn" id="btn-vector" onclick="toggleVectorMode()">Vector</div>
        <div class="toggle-btn" id="btn-point" onclick="togglePointTool()">📍 Probe</div>
    </div>
    <div style="display:flex; align-items:center; gap:8px; margin-top:4px; padding:0 2px;">
        <span style="font-family:'Inter',sans-serif; font-size:9px; color:rgba(255,255,255,0.4); text-transform:uppercase; letter-spacing:0.05em;">Opacity</span>
        <input type="range" id="opacity-slider" min="0" max="1" step="0.05" value="1" oninput="updateOpacity(this.value)">
        <span id="opacity-val" style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#00c2ff; font-weight:600; min-width:24px; text-align:right;">1.0</span>
    </div>
    <div id="vector-scale-row" style="display:none; align-items:center; gap:8px; margin-top:4px; padding:0 2px;">
        <span style="font-family:'Inter',sans-serif; font-size:9px; color:rgba(255,255,255,0.4); text-transform:uppercase; letter-spacing:0.05em;">Độ phóng Vector</span>
        <input type="range" id="vector-scale-slider" min="1" max="15" step="0.5" value="5" oninput="updateVectorScale(this.value)">
        <span id="vector-scale-val" style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#00c2ff; font-weight:600; min-width:24px; text-align:right;">5.0x</span>
    </div>
    <div id="vector-type-row" style="display:none; align-items:center; gap:8px; margin-top:4px; padding:0 2px;">
        <span style="font-family:'Inter',sans-serif; font-size:9px; color:rgba(255,255,255,0.4); text-transform:uppercase; letter-spacing:0.05em;">Hiển thị</span>
        <div class="toggle-group" style="flex:1; margin:0; gap:2px; padding:2px;">
            <div class="toggle-btn active" id="btn-vec-sum" onclick="setVectorDisplayMode('summary')" style="font-size:9px; padding:2px 4px; flex:1;">Tóm tắt (Summary)</div>
            <div class="toggle-btn" id="btn-vec-det" onclick="setVectorDisplayMode('detail')" style="font-size:9px; padding:2px 4px; flex:1;">Chi tiết (Detail)</div>
        </div>
    </div>
</div>
<div class="nav-panel">
    <div class="nav-btn" onclick="setView('front', currentZoom*0.8)">FRONT</div>
    <div class="nav-btn" onclick="setView('45right', currentZoom*0.8)">45°</div>
    <div class="nav-btn" onclick="setView('bottom', currentZoom*0.8)">SUBMENTAL</div>
    <div class="nav-btn" onclick="setView('left', currentZoom*0.8)">LEFT</div>
    <div class="nav-btn" onclick="setView('right', currentZoom*0.8)">RIGHT</div>
</div>
<div class="legend-box" id="legend-signed">
    <div class="legend-col">
        <div style="font-family:'Inter',sans-serif;font-size:9px;letter-spacing:0.1em;text-transform:uppercase;color:#334155;margin-bottom:6px;">Signed ±d</div>
        <div class="legend-label"><div class="legend-color" style="background:#ff0000;"></div><span>+$vmax mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#ffff00;"></div><span>+$vmax_half mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#00ff00;"></div><span>0 mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#00ffff;"></div><span>-$vmax_half mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#0000ff;"></div><span>-$vmax mm</span></div>
    </div>
</div>
<div class="legend-box" id="legend-mag" style="display:none;">
    <div class="legend-col">
        <div style="font-family:'Inter',sans-serif;font-size:9px;letter-spacing:0.1em;text-transform:uppercase;color:#334155;margin-bottom:6px;">|d| Magnitude</div>
        <div class="legend-label"><div class="legend-color" style="background:#ff0000;"></div><span>$vmax mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#ff8800;"></div><span>$vmax_half mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#00aaff;"></div><span>$vmax_q mm</span></div>
        <div class="legend-label"><div class="legend-color" style="background:#000080;"></div><span>0 mm</span></div>
    </div>
</div>
<div class="info-hud">FAS <b>$fas%</b> &nbsp;·&nbsp; RMSE <b>$rmse mm</b> &nbsp;·&nbsp; Tukey <b>$tukey_rmsd mm</b> &nbsp;·&nbsp; HD95 <b>$hd95 mm</b> &nbsp;·&nbsp; Mean|d| <b>$mean_abs_d mm</b></div>
<script>
let camera, controls, scene, renderer, posR, posL;
let currentZoom = 200;
let baseMesh, wireMesh;
let heatVisible = true, wireVisible = false;
let startX, startY;

// Reusable Raycasting Objects to prevent garbage collection lag
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

// Measurement Tool Globals
let geometryGlobal = null;
let pointToolActive = false;
let cursorRing, cursorCross, pointTooltip;
let hoveredPoint = null;
let hoveredD = 0;
const probeLabels = [];

// Vector Field Globals
let vectorModeActive = false;
const vectorArrows = [];
const landmarkArrows = [];
const regionalArrows = [];
const vectorFieldData = $vector_field_json;
const landmarkVectorsData = $landmark_vectors_json;
const regionalVectorsData = $regional_vectors_json;
let vectorDisplayMode = "summary"; // "summary" or "detail"

function b64ToFloat32(b64) {
    const bin = atob(b64);
    const buf = new Uint8Array(bin.length);
    for (let i=0;i<bin.length;i++) buf[i] = bin.charCodeAt(i);
    return new Float32Array(buf.buffer);
}
function b64ToUint32(b64) {
    const bin = atob(b64);
    const buf = new Uint8Array(bin.length);
    for (let i=0;i<bin.length;i++) buf[i] = bin.charCodeAt(i);
    return new Uint32Array(buf.buffer);
}
function b64ToUint8(b64) {
    const bin = atob(b64);
    const buf = new Uint8Array(bin.length);
    for (let i=0;i<bin.length;i++) buf[i] = bin.charCodeAt(i);
    return buf;
}

// Custom shader material supporting signed-distance and magnitude colour modes
const baseMat = new THREE.ShaderMaterial({
    uniforms: {
        uTexture:    { value: null },
        uUseTexture: { value: 0.0 },
        uOpacity:    { value: 1.0 },
        uFaceOpacity:{ value: 0.0 },
        uColorMode:  { value: 0.0 },  // 0=signed, 1=magnitude
    },
    transparent: true,
    depthWrite: true,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -2.0,
    polygonOffsetUnits: -2.0,
    vertexShader: `
        attribute float dValue;
        attribute vec3 colorMag;
        uniform float uColorMode;
        varying vec3 vColor;
        varying float vD;
        varying vec2 vUv;
        varying vec3 vNormal;
        void main() {
            // Blend between signed-distance color (color attr) and magnitude color
            vColor = mix(color, colorMag, uColorMode);
            vD = dValue;
            vUv = uv;
            vNormal = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
    fragmentShader: `
        uniform sampler2D uTexture;
        uniform float uUseTexture;
        uniform float uOpacity;
        uniform float uFaceOpacity;
        varying vec3 vColor;
        varying float vD;
        varying vec2 vUv;
        varying vec3 vNormal;
        void main() {
            vec3 texColor = vec3(0.85, 0.75, 0.7);
            if (uUseTexture > 0.5) {
                texColor = texture2D(uTexture, vUv).rgb;
            }
            vec3 finalColor = mix(texColor, vColor, uOpacity);
            vec3 normal = normalize(vNormal);
            vec3 lightDir = normalize(vec3(0.5, 0.8, 1.0));
            float light = max(dot(normal, lightDir), 0.0) * 0.55 + 0.45;
            gl_FragColor = vec4(finalColor * light, uFaceOpacity);
        }`,
    vertexColors: true,
    side: THREE.DoubleSide
});

function init() {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f19);
    camera = new THREE.PerspectiveCamera(45, window.innerWidth/window.innerHeight, 0.1, 5000);
    renderer = new THREE.WebGLRenderer({antialias:true});
    renderer.setSize(window.innerWidth, $height);
    renderer.setPixelRatio(window.devicePixelRatio);
    document.body.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = 0.08;

    const positions = b64ToFloat32("$vertices_b64");
    const indices = b64ToUint32("$faces_b64");
    const colorsArr = b64ToUint8("$colors_b64");
    const dArr = b64ToFloat32("$d_values_b64");
    const magColorsArr = b64ToUint8("$mag_colors_b64");

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));

    const colorsFloat = new Float32Array(colorsArr.length);
    for (let i=0;i<colorsArr.length;i++) colorsFloat[i] = colorsArr[i]/255.0;
    geometry.setAttribute('color', new THREE.BufferAttribute(colorsFloat, 3));

    // Magnitude colors for |d| Hausdorff-style view
    const magColorsFloat = new Float32Array(magColorsArr.length);
    for (let i=0;i<magColorsArr.length;i++) magColorsFloat[i] = magColorsArr[i]/255.0;
    geometry.setAttribute('colorMag', new THREE.BufferAttribute(magColorsFloat, 3));

    geometry.setAttribute('dValue', new THREE.BufferAttribute(dArr, 1));
    geometry.computeVertexNormals();
    geometryGlobal = geometry;

    // Initialize dummy UVs to avoid WebGL compiler errors if untextured
    geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(positions.length / 3 * 2), 2));

    // Base mesh: textured if available, otherwise neutral skin tone
    $base_material_js
    
    baseMesh = new THREE.Mesh(geometry, baseMat);
    scene.add(baseMesh);

    wireMesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color: 0x00f2fe,
        wireframe: true,
        transparent: true,
        opacity: 0.45
    }));
    wireMesh.visible = false;
    scene.add(wireMesh);

    const box = new THREE.Box3().setFromObject(baseMesh);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    
    // Position L & R label indicators in 3D (Transformed coordinate system: patient's Right is positive X, patient's Left is negative X)
    const offset = size.x * 0.55;
    posR = new THREE.Vector3(center.x + offset, center.y, center.z);
    posL = new THREE.Vector3(center.x - offset, center.y, center.z);

    const maxDim = Math.max(size.x, size.y, size.z);
    currentZoom = maxDim > 0 ? maxDim * 1.6 : 200;
    camera.position.set(0, 0, currentZoom);
    controls.target.copy(center);

    // Twin-mesh Transition Animation
    const animOriginal = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color: 0x00c6ff, // Blue
        wireframe: true,
        transparent: true,
        opacity: 0.8,
        depthWrite: false
    }));
    const animMirrored = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color: 0xff7200, // Orange
        wireframe: true,
        transparent: true,
        opacity: 0.8,
        depthWrite: false
    }));
    scene.add(animOriginal);
    scene.add(animMirrored);

    animOriginal.position.copy(baseMesh.position);
    animMirrored.position.copy(baseMesh.position);

    const D = size.x * 0.75;
    
    const slideOut = new TWEEN.Tween(animOriginal.position)
        .to({ x: center.x - D }, 1200)
        .easing(TWEEN.Easing.Cubic.Out);
        
    const slideOutMirror = new TWEEN.Tween(animMirrored.position)
        .to({ x: center.x + D }, 1200)
        .easing(TWEEN.Easing.Cubic.Out);
        
    const flipMirror = new TWEEN.Tween(animMirrored.scale)
        .to({ x: -1 }, 800)
        .easing(TWEEN.Easing.Cubic.InOut);
        
    const slideIn = new TWEEN.Tween(animOriginal.position)
        .to({ x: center.x }, 1200)
        .easing(TWEEN.Easing.Cubic.InOut);
        
    const slideInMirror = new TWEEN.Tween(animMirrored.position)
        .to({ x: center.x }, 1200)
        .easing(TWEEN.Easing.Cubic.InOut);
        
    const fadeOutWire = new TWEEN.Tween(animOriginal.material)
        .to({ opacity: 0.0 }, 1000);
        
    const fadeOutWireMirror = new TWEEN.Tween(animMirrored.material)
        .to({ opacity: 0.0 }, 1000);
        
    const revealFace = new TWEEN.Tween(baseMat.uniforms.uFaceOpacity)
        .to({ value: 1.0 }, 1000)
        .easing(TWEEN.Easing.Cubic.Out)
        .onComplete(() => {
            scene.remove(animOriginal);
            scene.remove(animMirrored);
            animOriginal.geometry.dispose();
            animOriginal.material.dispose();
            animMirrored.material.dispose();
        });
        
    slideOut.chain(flipMirror);
    slideOutMirror.chain(flipMirror);
    flipMirror.chain(slideIn, slideInMirror);
    slideIn.chain(fadeOutWire, fadeOutWireMirror, revealFace);
    
    slideOut.start();
    slideOutMirror.start();

    renderer.domElement.addEventListener('pointerdown', (e) => {
        startX = e.clientX;
        startY = e.clientY;
    });
    renderer.domElement.addEventListener('pointerup', (e) => {
        const diffX = Math.abs(e.clientX - startX);
        const diffY = Math.abs(e.clientY - startY);
        if (diffX < 4 && diffY < 4) {
            // onClick removed
        }
    });

    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth/window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, $height);
    });

    // Create Vector Field Arrows
    if (vectorFieldData && vectorFieldData.length > 0) {
        for (let i = 0; i < vectorFieldData.length; i++) {
            const item = vectorFieldData[i];
            // Offset along the local surface normal to float perfectly on the skin
            const norm = item.normal ? new THREE.Vector3(item.normal[0], item.normal[1], item.normal[2]) : new THREE.Vector3(0, 0, 1);
            const P = new THREE.Vector3(item.origin[0], item.origin[1], item.origin[2]).addScaledVector(norm, 2.0);
            
            const V = new THREE.Vector3(item.vector[0], item.vector[1], item.vector[2]);
            const L = V.length();
            if (L > 0.1) {
                const dir = V.clone();
                if (dir.lengthSq() > 1e-6) {
                    dir.normalize();
                } else {
                    dir.set(0, 1, 0);
                }
                const color = getSignedArrowColor(item.d_value);
                const arrow = createVolumetricArrow(dir, P, L, color, 5.0, true);
                arrow.visible = false;
                scene.add(arrow);
                vectorArrows.push(arrow);
            }
        }
    }

    // Create Landmark Vector Arrows
    if (landmarkVectorsData) {
        const lmColors = {
            "Glabella": 0xFF5252,
            "Pronasale": 0xFFD600,
            "Subnasale": 0x00E676,
            "Pogonion": 0x40C4FF,
            "Left Exocanthion": 0xE040FB,
            "Right Exocanthion": 0xFF6E40,
        };
        for (const name in landmarkVectorsData) {
            const pt = landmarkVectorsData[name];
            if (pt) {
                const norm = pt.normal ? new THREE.Vector3(pt.normal[0], pt.normal[1], pt.normal[2]) : new THREE.Vector3(0, 0, 1);
                const P = new THREE.Vector3(pt.origin[0], pt.origin[1], pt.origin[2]).addScaledVector(norm, 2.5);
                
                const V = new THREE.Vector3(pt.vector[0], pt.vector[1], pt.vector[2]);
                const L = V.length();
                if (L > 0.1) {
                    const dir = V.clone();
                    if (dir.lengthSq() > 1e-6) {
                        dir.normalize();
                    } else {
                        dir.set(0, 1, 0);
                    }
                    const color = lmColors[name] || 0xffffff;
                    const arrow = createVolumetricArrow(dir, P, L, color, 5.0, false);
                    arrow.visible = false;
                    scene.add(arrow);
                    landmarkArrows.push(arrow);
                }
            }
        }
    }

    // Create Regional Summary Arrows
    if (typeof regionalVectorsData !== 'undefined' && regionalVectorsData) {
        const rColors = {
            "upper": 0x3b82f6,   // Blue
            "middle": 0xeab308,  // Yellow/Orange
            "lower": 0xef4444    // Red
        };
        for (const name in regionalVectorsData) {
            const data = regionalVectorsData[name];
            if (data && data.magnitude > 0.1) {
                const norm = data.normal ? new THREE.Vector3(data.normal[0], data.normal[1], data.normal[2]) : new THREE.Vector3(0, 0, 1);
                const P = new THREE.Vector3(data.origin[0], data.origin[1], data.origin[2]).addScaledVector(norm, 3.5);
                
                const V = new THREE.Vector3(data.vector[0], data.vector[1], data.vector[2]);
                const dir = V.clone();
                if (dir.lengthSq() > 1e-6) {
                    dir.normalize();
                } else {
                    dir.set(0, 1, 0);
                }
                const color = rColors[name] || 0xffffff;
                
                const arrowGroup = createVolumetricArrow(dir, P, data.magnitude, color, 5.0, false);
                arrowGroup.visible = false;
                scene.add(arrowGroup);
                regionalArrows.push(arrowGroup);
            }
        }
    }

    animateLoop();
}

function getSignedArrowColor(d) {
    const vmax = parseFloat("$vmax");
    let t = (d + vmax) / (2 * vmax);
    t = Math.max(0, Math.min(1, t));
    
    let r = 0, g = 0, b = 0;
    if (t < 0.25) {
        // Blue to Cyan
        g = Math.floor((t / 0.25) * 255);
        b = 255;
    } else if (t < 0.5) {
        // Cyan to Green
        g = 255;
        b = Math.floor((1 - (t - 0.25) / 0.25) * 255);
    } else if (t < 0.75) {
        // Green to Yellow
        r = Math.floor(((t - 0.5) / 0.25) * 255);
        g = 255;
    } else {
        // Yellow to Red
        r = 255;
        g = Math.floor((1 - (t - 0.75) / 0.25) * 255);
    }
    return (r << 16) | (g << 8) | b;
}

function createVolumetricArrow(dirFlat, origin, length, color, scale, isDetailed = false) {
    const group = new THREE.Group();
    
    // Clamp the render length to a minimum value so the arrow remains visible,
    // but scale all dimensions proportionally to this render length to prevent stubby distortion.
    const minL = isDetailed ? 3.0 : 6.0;
    const renderL = Math.max(minL, length * scale);
    
    let shaftRadius, headRadius, headLength, shaftLength;
    if (isDetailed) {
        shaftRadius = renderL * 0.08;
        headRadius = renderL * 0.18;
        headLength = renderL * 0.38;
        shaftLength = renderL - headLength;
    } else {
        shaftRadius = renderL * 0.10;
        headRadius = renderL * 0.24;
        headLength = renderL * 0.40;
        shaftLength = renderL - headLength;
    }
    
    // Shaft (Cylinder)
    const shaftGeo = new THREE.CylinderGeometry(shaftRadius, shaftRadius, shaftLength, 8);
    shaftGeo.translate(0, shaftLength / 2, 0);
    const shaftMat = new THREE.MeshBasicMaterial({
        color: color,
        depthTest: false,
        transparent: true,
        opacity: 0.92
    });
    const shaft = new THREE.Mesh(shaftGeo, shaftMat);
    shaft.renderOrder = 3000;
    group.add(shaft);
    
    // Head (Cone)
    const coneGeo = new THREE.ConeGeometry(headRadius, headLength, 12);
    coneGeo.translate(0, headLength / 2, 0);
    const coneMat = new THREE.MeshBasicMaterial({
        color: color,
        depthTest: false,
        transparent: true,
        opacity: 0.92
    });
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.position.y = shaftLength;
    cone.renderOrder = 3000;
    group.add(cone);
    
    // Position and rotation alignment
    group.position.copy(origin);
    const up = new THREE.Vector3(0, 1, 0);
    const quaternion = new THREE.Quaternion().setFromUnitVectors(up, dirFlat.clone().normalize());
    group.setRotationFromQuaternion(quaternion);
    
    group.userData = {
        originalL: length,
        dir: dirFlat,
        origin: origin,
        color: color,
        isDetailed: isDetailed
    };
    
    return group;
}

function updateArrowVisibilities() {
    const showAll = vectorModeActive;
    
    // Detailed arrows (vector field)
    for (let i = 0; i < vectorArrows.length; i++) {
        vectorArrows[i].visible = showAll && (vectorDisplayMode === 'detail');
    }
    
    // Summary arrows (regional thirds)
    for (let i = 0; i < regionalArrows.length; i++) {
        regionalArrows[i].visible = showAll && (vectorDisplayMode === 'summary');
    }
    
    // Landmark vectors (visible in both modes for anatomy context)
    for (let i = 0; i < landmarkArrows.length; i++) {
        landmarkArrows[i].visible = showAll;
    }
}

function toggleVectorMode() {
    vectorModeActive = !vectorModeActive;
    document.getElementById('btn-vector').classList.toggle('active', vectorModeActive);
    document.getElementById('vector-scale-row').style.display = vectorModeActive ? 'flex' : 'none';
    document.getElementById('vector-type-row').style.display = vectorModeActive ? 'flex' : 'none';
    
    updateArrowVisibilities();
}

function setVectorDisplayMode(mode) {
    vectorDisplayMode = mode;
    document.getElementById('btn-vec-sum').classList.toggle('active', mode === 'summary');
    document.getElementById('btn-vec-det').classList.toggle('active', mode === 'detail');
    
    updateArrowVisibilities();
}

function updateVectorScale(scale) {
    const s = parseFloat(scale);
    document.getElementById('vector-scale-val').textContent = s.toFixed(1) + 'x';
    
    const scaleFactor = s / 5.0; // since initial scale is 5.0
    
    // Scale detailed vector field arrows
    for (let i = 0; i < vectorArrows.length; i++) {
        vectorArrows[i].scale.set(scaleFactor, scaleFactor, scaleFactor);
    }
    
    // Scale landmark vectors
    for (let i = 0; i < landmarkArrows.length; i++) {
        landmarkArrows[i].scale.set(scaleFactor, scaleFactor, scaleFactor);
    }
    
    // Scale volumetric regional arrows
    for (let i = 0; i < regionalArrows.length; i++) {
        regionalArrows[i].scale.set(scaleFactor, scaleFactor, scaleFactor);
    }
}

function updateLRLabels() {
    const labelR = document.getElementById('label-R');
    const labelL = document.getElementById('label-L');
    if (!labelR || !labelL || !posR || !posL) return;
    
    const rect = renderer.domElement.getBoundingClientRect();
    
    const vR = posR.clone().project(camera);
    const xR = (vR.x + 1) / 2 * rect.width + rect.left;
    const yR = -(vR.y - 1) / 2 * rect.height + rect.top;
    
    const vL = posL.clone().project(camera);
    const xL = (vL.x + 1) / 2 * rect.width + rect.left;
    const yL = -(vL.y - 1) / 2 * rect.height + rect.top;
    
    const tempR = posR.clone().applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
    if (tempR.z > 1) {
        labelR.style.display = 'none';
    } else {
        labelR.style.display = 'block';
        labelR.style.left = (xR - 10) + 'px';
        labelR.style.top = (yR - 16) + 'px';
    }
    
    const tempL = posL.clone().applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
    if (tempL.z > 1) {
        labelL.style.display = 'none';
    } else {
        labelL.style.display = 'block';
        labelL.style.left = (xL - 10) + 'px';
        labelL.style.top = (yL - 16) + 'px';
    }
}

function togglePointTool() {
    pointToolActive = !pointToolActive;
    document.getElementById('btn-point').classList.toggle('active', pointToolActive);
    
    cursorRing = document.getElementById('cursor-ring');
    cursorCross = document.getElementById('cursor-cross');
    pointTooltip = document.getElementById('point-tooltip');
    
    if (pointToolActive) {
        renderer.domElement.style.cursor = 'none';
        controls.enabled = false;
        cursorRing.style.display = 'block';
        cursorCross.style.display = 'block';
        pointTooltip.style.display = 'block';
        renderer.domElement.addEventListener('pointermove', onPointToolMove);
        renderer.domElement.addEventListener('click', onPointToolClick);
    } else {
        renderer.domElement.style.cursor = 'default';
        controls.enabled = true;
        cursorRing.style.display = 'none';
        cursorCross.style.display = 'none';
        pointTooltip.style.display = 'none';
        renderer.domElement.removeEventListener('pointermove', onPointToolMove);
        renderer.domElement.removeEventListener('click', onPointToolClick);
    }
}

function onPointToolMove(event) {
    if (!pointToolActive) return;
    
    const rect = renderer.domElement.getBoundingClientRect();
    const mouseX = event.clientX;
    const mouseY = event.clientY;
    
    cursorRing.style.left = mouseX + 'px';
    cursorRing.style.top = mouseY + 'px';
    cursorCross.style.left = mouseX + 'px';
    cursorCross.style.top = mouseY + 'px';
    
    mouse.x = ((mouseX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((mouseY - rect.top) / rect.height) * 2 + 1;
    
    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObject(baseMesh);
    
    if (intersects.length > 0) {
        const hit = intersects[0];
        const face = hit.face;
        const point = hit.point;
        
        const dArr = geometryGlobal.attributes.dValue.array;
        const posArr = geometryGlobal.attributes.position.array;
        
        const ia = face.a, ib = face.b, ic = face.c;
        const va = new THREE.Vector3(posArr[ia*3], posArr[ia*3+1], posArr[ia*3+2]);
        const vb = new THREE.Vector3(posArr[ib*3], posArr[ib*3+1], posArr[ib*3+2]);
        const vc = new THREE.Vector3(posArr[ic*3], posArr[ic*3+1], posArr[ic*3+2]);
        
        const da = dArr[ia], db = dArr[ib], dc = dArr[ic];
        
        const areaABC = triangleArea(va, vb, vc);
        const areaPBC = triangleArea(point, vb, vc);
        const areaPCA = triangleArea(va, point, vc);
        
        const wa = Math.max(0, Math.min(1, areaPBC / areaABC));
        const wb = Math.max(0, Math.min(1, areaPCA / areaABC));
        const wc = Math.max(0, Math.min(1, 1.0 - wa - wb));
        
        const dInterp = wa * da + wb * db + wc * dc;
        
        const valEl = document.getElementById('deviation-val');
        const coordsEl = document.getElementById('deviation-coords');
        const color = deviationToColor(dInterp);
        
        valEl.style.color = color;
        valEl.textContent = (dInterp >= 0 ? '+' : '') + dInterp.toFixed(2) + ' mm';
        coordsEl.textContent = `X:${point.x.toFixed(1)} Y:${point.y.toFixed(1)} Z:${point.z.toFixed(1)}`;
        
        pointTooltip.style.left = (mouseX + 20) + 'px';
        pointTooltip.style.top = (mouseY - 20) + 'px';
        
        cursorRing.style.borderColor = color;
        cursorRing.style.boxShadow = `0 0 15px ${color}66, inset 0 0 10px ${color}33`;
        
        hoveredPoint = point.clone();
        hoveredD = dInterp;
    } else {
        document.getElementById('deviation-val').textContent = '---';
        hoveredPoint = null;
    }
}

function onPointToolClick(event) {
    if (!hoveredPoint || !pointToolActive) return;
    
    const markerGeo = new THREE.SphereGeometry(currentZoom * 0.003, 16, 16);
    const markerColor = deviationToColor(hoveredD);
    const markerMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(markerColor),
        depthTest: false,
        transparent: true,
        opacity: 0.9
    });
    
    const marker = new THREE.Mesh(markerGeo, markerMat);
    marker.position.copy(hoveredPoint);
    marker.renderOrder = 2000;
    scene.add(marker);
    
    createFloatingMeasureLabel(hoveredPoint, hoveredD, marker);
}

function triangleArea(a, b, c) {
    return a.clone().sub(b).cross(a.clone().sub(c)).length() * 0.5 + 1e-10;
}

function deviationToColor(d) {
    const vmax = parseFloat("$vmax");
    // map -vmax..vmax to 0..1
    let t = (d + vmax) / (2 * vmax);
    t = Math.max(0, Math.min(1, t));
    
    // Signed deviation: Blue (0) -> Cyan -> Green (0.5) -> Yellow -> Red (1.0)
    if (t < 0.25) {
        // Blue to Cyan
        const g = Math.floor((t / 0.25) * 255);
        return `rgb(0, ${g}, 255)`;
    } else if (t < 0.5) {
        // Cyan to Green
        const b = Math.floor((1 - (t - 0.25) / 0.25) * 255);
        return `rgb(0, 255, ${b})`;
    } else if (t < 0.75) {
        // Green to Yellow
        const r = Math.floor(((t - 0.5) / 0.25) * 255);
        return `rgb(${r}, 255, 0)`;
    } else {
        // Yellow to Red
        const g = Math.floor((1 - (t - 0.75) / 0.25) * 255);
        return `rgb(255, ${g}, 0)`;
    }
}

function createFloatingMeasureLabel(point, dValue, marker) {
    const label = document.createElement('div');
    label.className = 'marker-label';
    label.style.pointerEvents = 'auto'; // Enable pointer events for button interaction
    const color = deviationToColor(dValue);
    label.style.background = 'rgba(13, 25, 41, 0.9)';
    label.style.borderColor = color;
    label.style.boxShadow = `0 0 8px ${color}`;
    
    const textSpan = document.createElement('span');
    textSpan.style.color = color;
    textSpan.style.fontWeight = 'bold';
    textSpan.style.fontSize = '12px';
    textSpan.textContent = (dValue >= 0 ? '+' : '') + dValue.toFixed(2) + 'mm';
    
    const closeBtn = document.createElement('button');
    closeBtn.style.marginLeft = '8px';
    closeBtn.style.background = 'none';
    closeBtn.style.border = 'none';
    closeBtn.style.color = '#fff';
    closeBtn.style.cursor = 'pointer';
    closeBtn.style.fontSize = '14px';
    closeBtn.style.fontWeight = 'bold';
    closeBtn.textContent = '×';
    
    closeBtn.onclick = function(e) {
        e.stopPropagation();
        scene.remove(marker);
        marker.geometry.dispose();
        marker.material.dispose();
        label.remove();
    };
    
    label.appendChild(textSpan);
    label.appendChild(closeBtn);
    document.body.appendChild(label);
    
    probeLabels.push({
        label: label,
        point: point,
        marker: marker
    });
}

function setColorMode(mode) {
    // mode: 0 = signed distance, 1 = magnitude |d|
    baseMat.uniforms.uColorMode.value = mode;
    baseMat.uniforms.uOpacity.value = 1.0;
    const slider = document.getElementById('opacity-slider');
    if (slider) slider.value = 1.0;
    const valSpan = document.getElementById('opacity-val');
    if (valSpan) valSpan.textContent = '1.0';
    document.getElementById('btn-signed').classList.toggle('active', mode === 0);
    document.getElementById('btn-mag').classList.toggle('active', mode === 1);
    document.getElementById('legend-signed').style.display = mode === 0 ? '' : 'none';
    document.getElementById('legend-mag').style.display = mode === 1 ? '' : 'none';
}
function updateOpacity(val) {
    baseMat.uniforms.uOpacity.value = parseFloat(val);
    const valSpan = document.getElementById('opacity-val');
    if (valSpan) valSpan.textContent = parseFloat(val).toFixed(1);
}
function toggleWire() {
    wireVisible = !wireVisible;
    wireMesh.visible = wireVisible;
    document.getElementById('btn-wire').classList.toggle('active', wireVisible);
}

$view_tween_js

function updateProbeLabels() {
    const rect = renderer.domElement.getBoundingClientRect();
    for (let i = probeLabels.length - 1; i >= 0; i--) {
        const item = probeLabels[i];
        if (!item.label.parentElement) {
            probeLabels.splice(i, 1);
            continue;
        }
        const p = item.point.clone();
        const v = p.project(camera);
        const x = (v.x + 1) / 2 * rect.width + rect.left;
        const y = -(v.y - 1) / 2 * rect.height + rect.top;
        item.label.style.left = (x + 12) + 'px';
        item.label.style.top = (y - 12) + 'px';
        
        // Hide if behind camera
        const tempV = p.applyMatrix4(camera.matrixWorldInverse).applyMatrix4(camera.projectionMatrix);
        item.label.style.display = tempV.z > 1 ? 'none' : 'block';
    }
}

function animateLoop() {
    requestAnimationFrame(animateLoop);
    TWEEN.update();
    controls.update();
    updateLRLabels();
    updateProbeLabels();
    renderer.render(scene, camera);
}

init();
</script>
</body></html>
"""

_BASE_MATERIAL_TEXTURED = """
    const texLoader = new THREE.TextureLoader();
    const tex = texLoader.load("$texture_uri");
    tex.encoding = THREE.sRGBEncoding;
    geometry.setAttribute('uv', new THREE.BufferAttribute(b64ToFloat32("$uv_b64"), 2));
    baseMat.uniforms.uTexture.value = tex;
    baseMat.uniforms.uUseTexture.value = 1.0;
"""

_BASE_MATERIAL_PLAIN = """
    baseMat.uniforms.uUseTexture.value = 0.0;
"""


def render_heatmap_viewer(
    vertices_b64: str,
    faces_b64: str,
    colors_b64: str,
    d_values_b64: str,
    uv_b64: str | None,
    texture_uri: str | None,
    vmax: float,
    threshold: float,
    fas: float,
    rmse: float,
    mag_colors_b64: str | None = None,
    mean_abs_d: float = 0.0,
    median_abs_d: float = 0.0,
    vector_field_json: str = "[]",
    landmark_vectors_json: str = "{}",
    regional_vectors_json: str = "{}",
    height: int = 650,
    tukey_rmsd: float = 0.0,
    hd95: float = 0.0,
):
    if uv_b64 and texture_uri:
        base_material_js = Template(_BASE_MATERIAL_TEXTURED).safe_substitute(
            texture_uri=texture_uri, uv_b64=uv_b64
        )
    else:
        base_material_js = _BASE_MATERIAL_PLAIN

    slider_max = max(round(vmax * 1.2, 1), 0.5)
    # If no magnitude colors passed (e.g. old call site), fall back to signed colors
    _mag_b64 = mag_colors_b64 if mag_colors_b64 else colors_b64

    t_rmsd_str = f"{tukey_rmsd:.3f}" if tukey_rmsd > 0 else f"{rmse:.3f}"
    hd95_str = f"{hd95:.2f}" if hd95 > 0 else f"{rmse * 1.645:.2f}"

    html = Template(_HEATMAP_TEMPLATE).safe_substitute(
        common_css=_COMMON_CSS,
        three_scripts=_THREE_SCRIPTS,
        view_tween_js=_VIEW_TWEEN_JS,
        vertices_b64=vertices_b64,
        faces_b64=faces_b64,
        colors_b64=colors_b64,
        d_values_b64=d_values_b64,
        mag_colors_b64=_mag_b64,
        base_material_js=base_material_js,
        height=height,
        threshold=round(threshold, 2),
        slider_max=slider_max,
        vmax=round(vmax, 1),
        vmax_half=round(vmax / 2, 1),
        vmax_q=round(vmax / 4, 1),
        legend_gradient="linear-gradient(to right, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000)",
        fas=f"{fas:.2f}",
        rmse=f"{rmse:.3f}",
        tukey_rmsd=t_rmsd_str,
        hd95=hd95_str,
        mean_abs_d=f"{mean_abs_d:.2f}",
        median_abs_d=f"{median_abs_d:.2f}",
        vector_field_json=vector_field_json,
        landmark_vectors_json=landmark_vectors_json,
        regional_vectors_json=regional_vectors_json,
    )
    import streamlit.components.v1 as components
    components.html(html, height=height)
