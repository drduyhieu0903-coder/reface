"""Regenerate ``studio.html`` from the original Streamlit Studio (commit 61edf04).

The original ``render_studio_viewer`` builds one f-string of HTML/JS and shows it
with ``streamlit.components.v1.html``. This script lifts that string out by AST
(so the text is exactly what the browser received), turns its f-string fields
into ``__ARUCO_*__`` placeholders and applies the few patches needed to run it
inside the React app:

* CDN ``<script>``/font tags become ``<!--aruco-vendor:NAME-->`` markers; the
  API inlines the vendored copies (byte-identical to those CDN files).
* The Streamlit sync bridge (``fetch('http://127.0.0.1:<port>/sync_project')``)
  becomes a ``postMessage`` to the parent page, which saves through the API.
* Strokes, measurements and notes are recorded so that a saved project reopens
  with them (see ``STUDIO_STATE``).
* The chrome is re-themed to DESIGN.md (see ``apply_theme``).
* Canvas controls and labels are simplified (see ``apply_canvas_copy``).

Run from the repository root::

    python -m api.services.studio_viewer.build_template
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

SOURCE_COMMIT = "61edf04"
SOURCE_PATH = "aruco_face_3d_cpu/app_3d.py"
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "studio.html"

FIELDS = {
    "scale_factor": "SCALE_FACTOR",
    "sync_port": "SYNC_PORT",
    "height": "HEIGHT",
    "b64_tex_val": "TEXTURE_B64",
    "b64_mtl": "MTL_B64",
    "b64_obj": "OBJ_B64",
}

VENDOR_TAGS = {
    '<link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">': "material-icons.css",
    '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>': "three.min.js",
    '<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/OBJLoader.js"></script>': "OBJLoader.js",
    '<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/MTLLoader.js"></script>': "MTLLoader.js",
    '<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>': "OrbitControls.js",
    '<script src="https://cdnjs.cloudflare.com/ajax/libs/tween.js/18.6.4/tween.umd.js"></script>': "tween.umd.js",
    '<script src="https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js"></script>': "html2canvas.min.js",
    '<script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>': "jspdf.umd.min.js",
}

SYNC_START = "            // --- AUTOMATIC SYNCHRONIZATION TO ALL STREAMLIT TABS ---\n"
SYNC_END = "            // --- UTILITIES ---\n"
SYNC_BRIDGE = r"""            // --- SAVE PROJECT -> PARENT PAGE (ArUco API) ---
            // Replaces the Streamlit 127.0.0.1 sync bridge. Measurements keep live
            // DOM labels and three.js objects (circular), so they are dropped here.
            window.syncProjectToAllTabs = function(projectData) {
                if (!projectData) return;
                const seen = new WeakSet();
                let payload;
                try {
                    payload = JSON.stringify(projectData, function(key, value) {
                        if (key === 'labelData') return undefined;
                        if (value && typeof value === 'object') {
                            if ((typeof Node !== 'undefined' && value instanceof Node) || value.isObject3D || value.isMaterial || value.isBufferGeometry || value.isTexture) return undefined;
                            if (seen.has(value)) return undefined;
                            seen.add(value);
                        }
                        return value;
                    });
                } catch (err) {
                    console.warn('Studio project serialization error:', err);
                    window.showStudioSaveResult(false, err && err.message ? err.message : String(err));
                    return false;
                }
                if (!window.parent || window.parent === window) {
                    window.showStudioSaveResult(false, 'Studio không chạy trong ứng dụng.');
                    return false;
                }
                window.parent.postMessage({ type: 'ARUCO_STUDIO_PROJECT', project: payload, reason: arucoSaveReason }, '*');
                return true;
            };
            window.showStudioSaveResult = function(ok, message) {
                const hud = document.getElementById('info-hud');
                if (!hud) return;
                hud.innerText = ok
                    ? ('✅ ' + (message || 'Đã lưu Project lên máy chủ.'))
                    : ('⚠️ Lưu Project thất bại: ' + (message || 'lỗi không xác định'));
                hud.classList.add('visible');
                clearTimeout(window.__studioSaveHudTimer);
                window.__studioSaveHudTimer = setTimeout(function() { hud.classList.remove('visible'); }, ok ? 3500 : 6000);
            };
            window.addEventListener('message', function(event) {
                if (event.source !== window.parent) return;
                const msg = event.data || {};
                if (msg.type === 'ARUCO_STUDIO_SAVE_RESULT') {
                    window.showStudioSaveResult(!!msg.ok, typeof msg.message === 'string' ? msg.message : '');
                }
            });

"""

# 61edf04's Vietnamese Studio calls initDraggablePanels() at the end of init()
# but never defines it, so init() throws before animate(): no render loop and
# no tool reacts. The definition is taken verbatim from the same commit's
# English Studio (aruco_face_3d_en/app_3d.py), which uses the same
# makePanelDraggable() and panel ids.
INIT_DRAGGABLE_PANELS = """            function initDraggablePanels() {
                const pairs = [
                    ['refine-panel', document.querySelector('#refine-panel .panel-header')],
                    ['heal-panel', document.querySelector('#heal-panel .panel-header')],
                    ['settings', document.querySelector('#settings .panel-header')],
                    ['lighting-panel', document.querySelector('#lighting-panel .panel-header')],
                    ['crop-panel', document.querySelector('#crop-panel .panel-header')],
                    ['nav-panel', document.getElementById('nav-drag-handle') || document.getElementById('nav-panel')]
                ];
                pairs.forEach(([pId, handle]) => {
                    const p = document.getElementById(pId);
                    if (p && handle) {
                        makePanelDraggable(p, handle);
                    }
                });
            }
"""

# 61edf04 saved drawn objects as raw vertex buffers (indexed tubes and groups
# cannot be rebuilt from those) and had no way to reopen a saved project: its
# loadProject() is wired to no control. Marks are recorded here as the inputs
# that drew them (stroke points, measured points, note text) in the face mesh's
# own frame, because a cropped mesh is re-centred when it is loaded again. When
# the saved project is reopened the API embeds them (validated) as
# __ARUCO_STATE_B64__ and they are replayed through the Studio's own drawing
# functions, so they look, measure, undo and erase exactly like fresh marks.
STUDIO_STATE = """            // --- SAVED PROJECT MARKS (ArUco) ---
            const ARUCO_STATE_B64 = "__ARUCO_STATE_B64__";
            function arucoStyle() {
                return { color: settings.color, opacity: settings.opacity, lineWidth: settings.lineWidth, zoom: currentZoom };
            }
            function arucoMeshMatrix() {
                const tm = getTargetMesh();
                if (!tm) return null;
                tm.updateWorldMatrix(true, false);
                return tm.matrixWorld;
            }
            function arucoToLocal(p, inverse) {
                const v = new THREE.Vector3(p.x, p.y, p.z).applyMatrix4(inverse);
                return [+v.x.toFixed(4), +v.y.toFixed(4), +v.z.toFixed(4)];
            }
            function arucoLabelOffset(labelData) {
                return labelData ? [labelData.offsetX, labelData.offsetY] : [0, -30];
            }
            window.arucoCollectMarks = function() {
                const matrix = arucoMeshMatrix();
                if (!matrix) return null;
                const inverse = matrix.clone().invert();
                const local = (list) => list.map(p => arucoToLocal(p, inverse));
                // Fresh objects only: the save serialiser drops any object it has seen before.
                const style = (s) => Object.assign({}, s);
                const strokes = [];
                const seen = new Set();
                drawnObjects.forEach(obj => {
                    const record = obj.userData && obj.userData.arucoStroke;
                    if (record && !seen.has(record)) {
                        seen.add(record);
                        strokes.push({ points: local(record.points), style: style(record.style) });
                    }
                });
                const marks = [];
                measurements.forEach(m => {
                    if (!m || !m.arucoStyle) return;
                    const points = m.type === 'area' ? m.arucoLoop : m.points;
                    if (!points) return;
                    marks.push({ type: m.type, points: local(points), style: style(m.arucoStyle), offset: arucoLabelOffset(m.labelData) });
                });
                const notes = annotations.map(a => {
                    const input = a.label.querySelector('.annotation-input');
                    return {
                        id: a.id,
                        point: arucoToLocal(a.point3D, inverse),
                        offset: [a.offsetX, a.offsetY],
                        text: input ? input.value : '',
                        color: a.marker.material.color.getHex()
                    };
                });
                return { version: 1, strokes: strokes, measurements: marks, annotations: notes };
            };
            function arucoWithStyle(style, draw) {
                const saved = { color: settings.color, colorHex: settings.colorHex, opacity: settings.opacity, lineWidth: settings.lineWidth, zoom: currentZoom };
                settings.color = style.color;
                settings.colorHex = '#' + style.color.toString(16).padStart(6, '0').toUpperCase();
                settings.opacity = style.opacity;
                settings.lineWidth = style.lineWidth;
                currentZoom = style.zoom;
                try {
                    return draw();
                } finally {
                    settings.color = saved.color;
                    settings.colorHex = saved.colorHex;
                    settings.opacity = saved.opacity;
                    settings.lineWidth = saved.lineWidth;
                    currentZoom = saved.zoom;
                }
            }
            function arucoPlaceLabel(labelData, offset) {
                if (labelData && offset) {
                    labelData.offsetX = offset[0];
                    labelData.offsetY = offset[1];
                }
            }
            function arucoReplayStroke(points, style, id) {
                arucoWithStyle(style, () => {
                    drawPoints = points;
                    updateBrushStroke();
                    const record = { points: points.map(p => p.clone()), style: arucoStyle(), arucoId: id || arucoUuid() };
                    tempMeshes.forEach(m => {
                        m.userData.arucoStroke = record;
                        drawnObjects.push(m);
                    });
                    tempMeshes = [];
                    drawPoints = [];
                });
            }
            function arucoReplayMeasurement(mark, points, id) {
                arucoWithStyle(mark.style, () => {
                    if (mark.type === 'area') {
                        const areaResult = calculateArea(points);
                        const flapMesh = fillClosedLoop(points, areaResult);
                        const labelData = createFloatingLabel(areaResult.center, areaResult.value.toFixed(1) + ' mm²', 'area');
                        if (labelData && flapMesh) labelData.relatedObjects.push(flapMesh);
                        measurements.push({
                            type: 'area', value: areaResult.value, unit: 'mm²', points: [areaResult.center],
                            labelData: labelData, arucoLoop: points.map(p => p.clone()), arucoStyle: arucoStyle()
                        });
                    } else if (mark.type === 'angle') {
                        const [pointA, pointB, pointC] = points;
                        const line1 = drawSurfaceLine(pointB, pointA);
                        const line2 = drawSurfaceLine(pointB, pointC);
                        const angleDeg = THREE.MathUtils.radToDeg(
                            pointA.clone().sub(pointB).normalize().angleTo(pointC.clone().sub(pointB).normalize()));
                        const labelData = createFloatingLabel(pointB, '∠' + angleDeg.toFixed(1) + '°', 'angle');
                        labelData.relatedObjects = [line1, line2];
                        measurements.push({
                            type: 'angle', value: angleDeg, unit: '°', points: [pointA.clone(), pointB.clone(), pointC.clone()],
                            labelData: labelData, arucoStyle: arucoStyle()
                        });
                    } else {
                        measureDistance(points[0], points[1], mark.type === 'direct-distance' ? 'direct' : 'surface');
                    }
                });
                measurements[measurements.length - 1].arucoId = id || arucoUuid();
                arucoPlaceLabel(measurements[measurements.length - 1].labelData, mark.offset);
            }
            function arucoReplayNote(note, point, id) {
                const style = { color: note.color, opacity: settings.opacity, lineWidth: settings.lineWidth, zoom: currentZoom };
                arucoWithStyle(style, () => {
                    annotationCounter = note.id;
                    createAnnotation(point, null);
                });
                const annotation = annotations[annotations.length - 1];
                annotation.arucoId = id || arucoUuid();
                annotation.offsetX = note.offset[0];
                annotation.offsetY = note.offset[1];
                const input = annotation.label.querySelector('.annotation-input');
                if (input) input.value = note.text;
            }
            function arucoRestoreLighting(ls) {
                const setValue = (id, value) => {
                    const el = document.getElementById(id);
                    if (el && typeof value === 'number') el.value = value;
                };
                setValue('light-brightness', ls.brightness);
                setValue('light-contrast', ls.contrast);
                setValue('light-shininess', ls.shininess);
                if (ls.lightPreset && ls.lightPreset !== currentLightPreset) {
                    // Colour tuning is already baked into the saved texture: do not reset it.
                    const resetColours = window.resetColorSettings;
                    window.resetColorSettings = null;
                    try { window.setLightPreset(ls.lightPreset); } finally { window.resetColorSettings = resetColours; }
                } else {
                    window.updateLightingSettings();
                }
                const smooth = document.getElementById('light-smooth');
                if (smooth && typeof ls.smoothShading === 'boolean' && smooth.checked !== ls.smoothShading) {
                    smooth.checked = ls.smoothShading;
                    window.toggleSurfaceSmoothing();
                }
                if (ls.renderMode && ls.renderMode !== currentRenderMode) window.setRenderMode(ls.renderMode);
            }
            function arucoRestoreState() {
                if (!ARUCO_STATE_B64) return;
                let state;
                try {
                    state = JSON.parse(atob(ARUCO_STATE_B64));
                } catch (err) {
                    console.warn('Studio saved state is unreadable:', err);
                    return;
                }
                const matrix = arucoMeshMatrix();
                if (!state || !matrix) return;
                const world = (list) => list.map(p => new THREE.Vector3(p[0], p[1], p[2]).applyMatrix4(matrix));
                let restored = 0;
                const attempt = (what, replay) => {
                    try { replay(); restored += 1; } catch (err) { console.warn('Studio could not restore ' + what + ':', err); }
                };
                if (state.lighting) {
                    try { arucoRestoreLighting(state.lighting); } catch (err) { console.warn('Studio could not restore lighting:', err); }
                }
                if (state.marks) {
                    arucoApplyRemote({type:'marks.reset', marks:state.marks});
                    return;
                }
                (state.strokes || []).forEach(s => attempt('a stroke', () => arucoReplayStroke(world(s.points), s.style)));
                (state.measurements || []).forEach(m => attempt('a measurement', () => arucoReplayMeasurement(m, world(m.points))));
                let lastNote = 0;
                (state.annotations || []).forEach(n => attempt('a note', () => {
                    arucoReplayNote(n, world([n.point])[0]);
                    lastNote = Math.max(lastNote, n.id);
                }));
                annotationCounter = Math.max(annotationCounter, lastNote + 1);
                if (restored > 0) {
                    const hud = document.getElementById('info-hud');
                    if (hud) {
                        hud.innerText = '♻️ Đã khôi phục ' + restored + ' nét vẽ, số đo và ghi chú từ Project đã lưu.';
                        hud.classList.add('visible');
                        setTimeout(() => { hud.classList.remove('visible'); }, 4000);
                    }
                }
            }
"""

COLLAB_BRIDGE = r"""            // --- LIVE COLLABORATION (parent owns the authenticated socket) ---
            const arucoGuest = document.body.hasAttribute('data-guest-view');
            window.arucoLive = false;
            window.arucoRole = arucoGuest ? 'viewer' : 'owner';
            if (arucoGuest) document.body.classList.add('aruco-readonly', 'aruco-guest');
            let arucoApplying = false;
            let arucoKnown = new Map();
            const arucoCursors = new Map();
            function arucoPost(type, fields) {
                if (window.parent !== window) window.parent.postMessage(Object.assign({type: type}, fields), '*');
            }
            function arucoEditable() { return window.arucoRole !== 'viewer'; }
            const HEAL_IDLE_MS = 20000;
            const arucoHeavyControls = [
                '#t-crop', '#t-refine', '#t-heal', '.heal-mode-btn', '#btn-refine-apply',
                'button[onclick="executeGeometryCrop()"]', 'button[onclick*="executeInstantTextureSharpen"]',
                'button[onclick*="executeSmoothSkinDenoise"]', 'button[onclick*="executeRevertTexture"]',
                'input[id^="color-"]', 'button[onclick^="setColorPreset("]'
            ].join(',');
            let arucoAction = null;
            let arucoLockBlocked = true;
            let arucoSaveReason = null;
            function arucoHeavyHud(text) {
                const hud = document.getElementById('info-hud');
                if (!hud) return;
                hud.textContent = text;
                hud.classList.add('visible');
                clearTimeout(window.__studioSaveHudTimer);
                window.__studioSaveHudTimer = setTimeout(() => hud.classList.remove('visible'), 4500);
            }
            function arucoSetHeavyControls(blocked) {
                document.body.classList.toggle('aruco-locked', blocked);
                document.querySelectorAll(arucoHeavyControls).forEach(control => {
                    control.dataset.arucoHeavy = '';
                    control.disabled = blocked;
                });
            }
            function arucoClearAction(action, release) {
                if (action !== arucoAction) return;
                clearTimeout(action.timer);
                arucoAction = null;
                if (release && action.granted) arucoPost('ARUCO_COLLAB_LOCK_RELEASE', {});
            }
            function arucoSaveAction(action) {
                clearTimeout(action.timer);
                action.saving = true;
                arucoSaveReason = action.reason;
                try {
                    if (!window.saveProject()) arucoClearAction(action, true);
                } catch (err) {
                    window.showStudioSaveResult(false, err.message);
                    arucoClearAction(action, true);
                } finally {
                    arucoSaveReason = null;
                }
            }
            function arucoFinishBrush() {
                const action = arucoAction;
                if (!action || !action.brush || action.saving) return;
                if (!action.granted) { action.cancelled = true; return; }
                healUndoStack.length = 0;
                if (action.dirty) arucoSaveAction(action);
                else arucoClearAction(action, true);
            }
            function arucoBrushDab(action, run) {
                try {
                    if (run() === false) {
                        if (!action.dirty) arucoFinishBrush();
                        return;
                    }
                    if (action !== arucoAction) return;
                    action.dirty = true;
                    clearTimeout(action.timer);
                    action.timer = setTimeout(arucoFinishBrush, HEAL_IDLE_MS);
                } catch (err) {
                    arucoHeavyHud(err.message);
                    arucoFinishBrush();
                }
            }
            async function arucoWithLock(kind, reason, run, brush = false) {
                if (!arucoEditable()) return;
                if (!window.arucoLive) return run();
                if (arucoLockBlocked) return;
                if (arucoAction) {
                    const action = arucoAction;
                    if (brush && action.brush && action.granted && !action.saving && action.kind === kind) {
                        arucoBrushDab(action, run);
                    }
                    return;
                }
                const action = {kind, reason, brush, granted: false, dirty: false, saving: false, cancelled: false};
                arucoAction = action;
                const result = await new Promise(resolve => {
                    action.resolve = resolve;
                    arucoPost('ARUCO_COLLAB_LOCK_REQUEST', {kind, reason});
                });
                action.resolve = null;
                action.granted = !!result.granted;
                if (!action.granted || action.cancelled || arucoLockBlocked || !arucoEditable()) {
                    if (result.by) arucoHeavyHud('⏳ ' + result.by.name + ' đang chỉnh lưới hoặc texture.');
                    arucoClearAction(action, true);
                    return;
                }
                if (brush) {
                    healUndoStack.length = 0;
                    arucoBrushDab(action, run);
                    return;
                }
                try {
                    const changed = await run();
                    if (action !== arucoAction) return;
                    if (changed === false || arucoLockBlocked || !arucoEditable()) arucoClearAction(action, true);
                    else arucoSaveAction(action);
                } catch (err) {
                    arucoHeavyHud(err.message);
                    arucoClearAction(action, true);
                }
            }
            function arucoLockState(msg) {
                arucoLockBlocked = !!msg.offline || !!msg.by;
                arucoSetHeavyControls(window.arucoLive && arucoLockBlocked);
                if (msg.offline) arucoHeavyHud('Mất kết nối — tạm khóa chỉnh lưới và vá texture.');
                const action = arucoAction;
                if (arucoLockBlocked && action && action.granted && !action.saving) arucoClearAction(action, true);
            }
            function arucoCameraState() {
                const numeric = id => Number(document.getElementById(id).value);
                return camera && controls ? {
                    position: camera.position.toArray(), target: controls.target.toArray(), zoom: camera.zoom,
                    lighting: {
                        brightness: numeric('light-brightness'), contrast: numeric('light-contrast'),
                        shininess: numeric('light-shininess'), smoothShading: document.getElementById('light-smooth').checked,
                        lightPreset: currentLightPreset, renderMode: currentRenderMode
                    }
                } : null;
            }
            function arucoRestoreCamera(state) {
                const vector = value => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
                if (!camera || !controls || !state || !vector(state.position) || !vector(state.target) ||
                    !Number.isFinite(state.zoom) || state.zoom <= 0) return;
                camera.position.fromArray(state.position);
                controls.target.fromArray(state.target);
                camera.zoom = state.zoom;
                camera.updateProjectionMatrix();
                controls.update();
                if (state.lighting) arucoRestoreLighting(state.lighting);
            }
            function arucoUuid() {
                if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
                const bytes = crypto.getRandomValues(new Uint8Array(16));
                bytes[6] = (bytes[6] & 0x0f) | 0x40;
                bytes[8] = (bytes[8] & 0x3f) | 0x80;
                const hex = Array.from(bytes, byte => byte.toString(16).padStart(2,'0')).join('');
                return hex.slice(0,8) + '-' + hex.slice(8,12) + '-' + hex.slice(12,16) + '-' + hex.slice(16,20) + '-' + hex.slice(20);
            }
            function arucoId(record) {
                if (!record.arucoId) record.arucoId = arucoUuid();
                return record.arucoId;
            }
            function arucoMarkList() {
                const matrix = arucoMeshMatrix();
                if (!matrix) return [];
                const inverse = matrix.clone().invert();
                const local = list => list.map(p => arucoToLocal(p, inverse));
                const marks = [], seen = new Set();
                drawnObjects.forEach(obj => {
                    const record = obj.userData && obj.userData.arucoStroke;
                    if (record && !seen.has(record)) {
                        seen.add(record);
                        const id = arucoId(record);
                        marks.push({id, kind:'stroke', data:{points:local(record.points), style:Object.assign({}, record.style)}});
                    }
                });
                measurements.forEach(m => {
                    if (!m || !m.arucoStyle) return;
                    const points = m.type === 'area' ? m.arucoLoop : m.points;
                    if (!points) return;
                    const id = arucoId(m);
                    (m.labelData && m.labelData.relatedObjects || []).forEach(obj => { obj.userData.arucoId = id; });
                    marks.push({id, kind:'measurement', data:{type:m.type, points:local(points), style:Object.assign({},m.arucoStyle), offset:arucoLabelOffset(m.labelData)}});
                });
                annotations.forEach(a => {
                    const id = arucoId(a), input = a.label.querySelector('.annotation-input');
                    a.marker.userData.arucoId = id;
                    marks.push({id, kind:'annotation', data:{number:a.id, point:arucoToLocal(a.point3D,inverse), offset:[a.offsetX,a.offsetY], text:input ? input.value : '', color:a.marker.material.color.getHex()}});
                });
                return marks;
            }
            function arucoRemember() {
                arucoKnown = new Map(arucoMarkList().map(mark => [mark.id, mark]));
            }
            function arucoSyncMarks() {
                // Event-boundary diff: transient brush vertices never become ops.
                if (arucoApplying || !window.arucoLive || !arucoEditable()) return;
                const next = new Map(arucoMarkList().map(mark => [mark.id, mark]));
                next.forEach((mark,id) => {
                    const before = arucoKnown.get(id);
                    if (!before) arucoPost('ARUCO_COLLAB_OP', {op:{type:'mark.add', mark}});
                    else if (JSON.stringify(before.data) !== JSON.stringify(mark.data)) arucoPost('ARUCO_COLLAB_OP', {op:{type:'mark.update', id, data:mark.data}});
                });
                arucoKnown.forEach((mark,id) => {
                    if (!next.has(id)) arucoPost('ARUCO_COLLAB_OP', {op:{type:'mark.delete', id}});
                });
                arucoKnown = next;
            }
            function arucoObjectId(obj) {
                return obj.userData && (obj.userData.arucoId || (obj.userData.arucoStroke && obj.userData.arucoStroke.arucoId));
            }
            function arucoDispose(obj) {
                if (obj.parent) obj.parent.remove(obj);
                else scene.remove(obj);
                obj.traverse(child => {
                    if (child.geometry) child.geometry.dispose();
                    const materials = Array.isArray(child.material) ? child.material : [child.material];
                    materials.forEach(material => { if (material) material.dispose(); });
                });
            }
            function arucoRemoveMark(id) {
                const labels = new Set();
                const objects = new Set(drawnObjects.filter(obj => arucoObjectId(obj) === id));
                measurements.filter(m => m.arucoId === id).forEach(m => {
                    if (m.labelData) {
                        labels.add(m.labelData);
                        m.labelData.relatedObjects.forEach(obj => objects.add(obj));
                    }
                });
                annotations.filter(a => a.arucoId === id).forEach(a => {
                    a.label.remove(); objects.add(a.marker);
                    if (draggedAnnotation === a) { draggedAnnotation = null; isDraggingAnnotation = false; }
                });
                objects.forEach(arucoDispose);
                labels.forEach(label => { label.element.remove(); if (draggedLabel === label) draggedLabel = null; });
                floatingLabels = floatingLabels.filter(label => !labels.has(label));
                drawnObjects = drawnObjects.filter(obj => !objects.has(obj));
                measurements = measurements.filter(m => m.arucoId !== id);
                annotations = annotations.filter(a => a.arucoId !== id);
            }
            function arucoReplayMark(mark) {
                const matrix = arucoMeshMatrix();
                if (!matrix) return;
                const world = list => list.map(p => new THREE.Vector3(p[0],p[1],p[2]).applyMatrix4(matrix));
                const data = mark.data;
                if (mark.kind === 'stroke') arucoReplayStroke(world(data.points), data.style, mark.id);
                else if (mark.kind === 'measurement') arucoReplayMeasurement(data, world(data.points), mark.id);
                else if (mark.kind === 'annotation') arucoReplayNote(Object.assign({},data,{id:data.number}), world([data.point])[0], mark.id);
            }
            function arucoApplyRemote(op) {
                const wasApplying = arucoApplying;
                arucoApplying = true;
                try {
                    if (op.type === 'marks.reset') {
                        arucoMarkList().forEach(mark => arucoRemoveMark(mark.id));
                        op.marks.forEach(arucoReplayMark);
                    } else if (op.type === 'mark.add') {
                        arucoRemoveMark(op.mark.id);
                        arucoReplayMark(op.mark);
                    } else if (op.type === 'mark.delete') arucoRemoveMark(op.id);
                    else if (op.type === 'mark.update') {
                        const before = arucoKnown.get(op.id);
                        if (!before) return;
                        const note = annotations.find(a => a.arucoId === op.id);
                        if (note) {
                            const data = op.data;
                            note.offsetX = data.offset[0]; note.offsetY = data.offset[1];
                            note.point3D.set(...data.point).applyMatrix4(arucoMeshMatrix());
                            note.marker.position.copy(note.point3D);
                            note.id = data.number;
                            note.label.querySelector('.annotation-number').textContent = String(data.number);
                            note.label.querySelector('.annotation-input').value = data.text;
                            note.marker.material.color.setHex(data.color);
                            note.label.style.background = '#' + data.color.toString(16).padStart(6,'0');
                        } else {
                            arucoRemoveMark(op.id);
                            arucoReplayMark({id:op.id, kind:before.kind, data:op.data});
                        }
                    }
                    arucoRemember();
                    arucoReadOnlyInputs();
                } finally { arucoApplying = wasApplying; }
            }
            function arucoReadOnlyInputs() {
                document.querySelectorAll('.annotation-input').forEach(input => { input.readOnly = !arucoEditable(); });
            }
            const arucoSetupAnnotationDrag = setupAnnotationDrag;
            setupAnnotationDrag = function(annotation) {
                arucoSetupAnnotationDrag(annotation);
                const header = annotation.label.querySelector('.annotation-header');
                const remove = document.createElement('button');
                remove.type = 'button';
                remove.className = 'annotation-delete';
                remove.setAttribute('aria-label', 'Xóa ghi chú');
                remove.title = 'Xóa ghi chú';
                remove.innerHTML = '<i class="material-icons" aria-hidden="true">close</i>';
                ['mousedown', 'touchstart'].forEach(type => {
                    remove.addEventListener(type, event => event.stopPropagation());
                });
                remove.addEventListener('click', event => {
                    event.stopPropagation();
                    if (!arucoEditable()) return;
                    arucoRemoveMark(arucoId(annotation));
                    arucoSyncMarks();
                });
                header.appendChild(remove);
            };
            // Wrap the original creation/drag boundaries, retaining their drawing algorithms.
            function arucoAfter(fn) {
                return function() {
                    if (!arucoEditable() && !arucoApplying) return;
                    const result = fn.apply(this, arguments);
                    if (!arucoApplying) arucoMarkList(); // assign UUIDs even before live mode
                    arucoSyncMarks();
                    return result;
                };
            }
            onUp = arucoAfter(onUp);
            measureDistance = arucoAfter(measureDistance);
            handleAngleMeasurement = arucoAfter(handleAngleMeasurement);
            createAnnotation = arucoAfter(createAnnotation);
            endAnnotationDrag = arucoAfter(endAnnotationDrag);
            endAllDrags = arucoAfter(endAllDrags);
            deleteFloatingLabel = arucoAfter(deleteFloatingLabel);
            const arucoErase = eraseAtPoint;
            eraseAtPoint = function(point) {
                if (!arucoEditable()) return;
                arucoMarkList();
                if (window.arucoLive) {
                    const radius = eraserRadius * currentZoom;
                    drawnObjects.slice().forEach(obj => {
                        if (!drawnObjects.includes(obj)) return;
                        const id = arucoObjectId(obj);
                        if (!id) return;
                        obj.updateWorldMatrix(true,true);
                        let hit = false;
                        obj.traverse(child => {
                            const positions = child.geometry && child.geometry.attributes.position;
                            if (!positions || hit) return;
                            for (let i = 0; i < positions.count; i++) {
                                const vertex = new THREE.Vector3().fromBufferAttribute(positions,i).applyMatrix4(child.matrixWorld);
                                if (vertex.distanceTo(point) < radius) { hit = true; break; }
                            }
                        });
                        if (hit) arucoRemoveMark(id);
                    });
                    arucoSyncMarks();
                    return;
                }
                const before = drawnObjects.slice();
                arucoErase(point);
                // The legacy eraser removes one tube segment. Live strokes are
                // whole objects, so remove all segments sharing that UUID.
                before.filter(obj => !drawnObjects.includes(obj)).forEach(obj => {
                    const id = arucoObjectId(obj);
                    if (id) arucoRemoveMark(id);
                });
                arucoSyncMarks();
            };
            const arucoUndo = window.undo;
            window.undo = function() {
                if (!arucoEditable()) return;
                if (window.arucoLive) { arucoPost('ARUCO_COLLAB_UNDO', {}); return; }
                arucoUndo();
            };
            const arucoClear = window.clearAll;
            window.clearAll = function() {
                if (!arucoEditable()) return;
                if (!window.arucoLive) { arucoClear(); return; }
                if (confirm('Clear all surgical markings and annotations?')) {
                    arucoMarkList().forEach(mark => arucoRemoveMark(mark.id));
                    resetTemp(); arucoSyncMarks();
                }
            };
            const arucoSelect = window.selectTool;
            window.selectTool = function(tool) {
                if (!arucoEditable() && tool !== 'view') return;
                if (tool !== currentTool) arucoFinishBrush();
                return arucoSelect(tool);
            };
            const arucoExitHeal = window.exitHealMode;
            window.exitHealMode = function() { arucoFinishBrush(); return arucoExitHeal(); };
            const arucoHealMode = window.setHealMode;
            window.setHealMode = function(mode) {
                if (mode !== healSettings.mode) arucoFinishBrush();
                if (arucoEditable()) return arucoHealMode(mode);
            };
            const arucoLightingPanel = window.toggleLightingPanel;
            window.toggleLightingPanel = function() {
                if (lightingPanelVisible) arucoFinishBrush();
                return arucoLightingPanel();
            };
            ['toggleHealPanel','enterHealMode','toggleRefinePanel','toggleCropPanel'].forEach(name => {
                const open = window[name];
                window[name] = function() {
                    if (!arucoEditable()) return;
                    if (name === 'toggleRefinePanel' && !refinePanelVisible) arucoFinishBrush();
                    if (name === 'toggleCropPanel' && !window.healModeActive) arucoFinishBrush();
                    return open();
                };
            });
            const arucoRefine = window.executeMeshRefine;
            window.executeMeshRefine = function() {
                const wasOpen = refinePanelVisible;
                return arucoWithLock('mesh', 'refine', () => wasOpen && !refinePanelVisible ? false : arucoRefine());
            };
            const arucoCrop = window.executeGeometryCrop;
            window.executeGeometryCrop = function() {
                const wasOpen = cropModeActive;
                return arucoWithLock('mesh', 'crop', () => wasOpen && !cropModeActive ? false : arucoCrop());
            };
            const arucoHealDab = apply3DHealAtHit;
            apply3DHealAtHit = function(hit, singleClick) {
                if (!window.arucoLive) return arucoEditable() && arucoHealDab(hit, singleClick);
                const weld = healSettings.mode === 'weld';
                return arucoWithLock(weld ? 'mesh' : 'texture', weld ? 'weld' : 'heal', () => {
                    if (singleClick) pushHealUndo();
                    return arucoHealDab(hit, singleClick);
                }, true);
            };
            ['executeInstantTextureSharpen', 'executeSmoothSkinDenoise', 'executeRevertTexture', 'applyTextureColorTuning'].forEach(name => {
                const change = window[name];
                window[name] = function() {
                    return arucoWithLock('texture', 'heal', () => change(), name === 'applyTextureColorTuning');
                };
            });
            ['restoreOriginalFullMesh', 'restorePreRefineMesh'].forEach(name => {
                const restore = window[name];
                window[name] = function() { if (arucoEditable() && !window.arucoLive) return restore(); };
            });
            ['undoHeal', 'resetHealModifications'].forEach(name => {
                const undo = window[name];
                window[name] = function() {
                    if (arucoEditable() && (!window.arucoLive ||
                        (arucoAction && arucoAction.brush && arucoAction.granted && !arucoAction.saving))) return undo();
                };
            });
            const arucoSave = window.saveProject;
            window.saveProject = function() {
                if (arucoEditable() && (!window.arucoLive || arucoSaveReason)) return arucoSave();
                return false;
            };
            document.addEventListener('change', event => {
                if (event.target.matches('.annotation-input')) arucoSyncMarks();
            });
            window.addEventListener('keydown', event => {
                if (window.arucoLive && !window.healModeActive && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' &&
                    !event.target.matches('input,textarea,[contenteditable="true"]')) {
                    event.preventDefault(); window.undo();
                }
            });
            const arucoCollabStyle = document.createElement('style');
            arucoCollabStyle.textContent = `
                body.aruco-readonly :is(.tool-btn:not(#t-view):not(#t-lighting):not(#t-fullscreen), .heal-panel, .refine-panel, .crop-panel, .export-btn.save) { display:none !important; }
                body.aruco-readonly :is(.annotation-header,.floating-label) { pointer-events:none !important; }
                body.aruco-readonly .annotation-delete { display:none; }
                body.aruco-guest :is(.export-panel, #t-fullscreen) { display:none !important; }
                body.aruco-live :is(.export-btn.save, [onclick="restorePreRefineMesh()"], [onclick="restoreOriginalFullMesh()"]) { display:none !important; }
                body.aruco-locked [data-aruco-heavy] { opacity:.5 !important; cursor:not-allowed !important; }
                .aruco-peer-label { position:fixed; pointer-events:none; z-index:10001; padding:2px 5px; color:white; border-radius:3px; font:11px sans-serif; }
            `;
            document.head.appendChild(arucoCollabStyle);
            window.addEventListener('message', event => {
                if (event.source !== window.parent) return;
                const msg = event.data || {};
                if (arucoGuest && !['ARUCO_COLLAB_RESET', 'ARUCO_COLLAB_APPLY'].includes(msg.type)) return;
                if (msg.type === 'ARUCO_COLLAB_MODE') {
                    window.arucoLive = !!msg.live; window.arucoRole = msg.role;
                    document.body.classList.toggle('aruco-live', window.arucoLive);
                    arucoSetHeavyControls(window.arucoLive && arucoLockBlocked);
                    document.body.classList.toggle('aruco-readonly', !arucoEditable());
                    // A past version previewed from the history list: look only, no tools.
                    document.body.classList.toggle('aruco-preview', !!msg.preview);
                    if (!arucoEditable()) {
                        if (arucoAction) {
                            arucoAction.cancelled = true;
                            if (arucoAction.granted && !arucoAction.saving) arucoClearAction(arucoAction, true);
                        }
                        resetTemp(); window.selectTool('view');
                    }
                    arucoReadOnlyInputs(); arucoRemember();
                } else if (msg.type === 'ARUCO_COLLAB_RESET') {
                    arucoApplyRemote({type:'marks.reset', marks:msg.marks});
                } else if (msg.type === 'ARUCO_COLLAB_APPLY') arucoApplyRemote(msg.op);
                else if (msg.type === 'ARUCO_COLLAB_CURSORS') arucoSetCursors(msg.peers);
                else if (msg.type === 'ARUCO_COLLAB_LOCK') arucoLockState(msg);
                else if (msg.type === 'ARUCO_COLLAB_LOCK_RESULT' && arucoAction && arucoAction.resolve) arucoAction.resolve(msg);
                else if (msg.type === 'ARUCO_STUDIO_SAVE_RESULT' && arucoAction && arucoAction.saving) arucoClearAction(arucoAction, false);
                else if (msg.type === 'ARUCO_CAMERA_GET') arucoPost('ARUCO_CAMERA', {camera: arucoCameraState()});
                else if (msg.type === 'ARUCO_CAMERA_SET') arucoRestoreCamera(msg.camera);
            });
            function arucoSetCursors(peers) {
                const keep = new Set();
                peers.forEach(peer => {
                    if (!peer.p) return;
                    keep.add(peer.conn);
                    let cursor = arucoCursors.get(peer.conn);
                    if (!cursor) {
                        const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.8 / SCALE_FACTOR,12,12), new THREE.MeshBasicMaterial({color:peer.color,depthTest:false}));
                        mesh.renderOrder = 2001; scene.add(mesh);
                        const label = document.createElement('div'); label.className = 'aruco-peer-label';
                        label.style.background = peer.color; label.textContent = peer.name; document.body.appendChild(label);
                        cursor = {mesh,label,p:peer.p}; arucoCursors.set(peer.conn,cursor);
                    }
                    cursor.p = peer.p;
                });
                arucoCursors.forEach((cursor,conn) => {
                    if (!keep.has(conn)) { arucoDispose(cursor.mesh); cursor.label.remove(); arucoCursors.delete(conn); }
                });
            }
            function arucoCursorFrame() {
                const matrix = arucoMeshMatrix();
                if (matrix) arucoCursors.forEach(cursor => {
                    cursor.mesh.position.set(...cursor.p).applyMatrix4(matrix);
                    const screen = toScreenPosition(cursor.mesh.position);
                    cursor.label.style.left = (screen.x + 8) + 'px'; cursor.label.style.top = screen.y + 'px';
                });
                requestAnimationFrame(arucoCursorFrame);
            }
            requestAnimationFrame(arucoCursorFrame);
            document.addEventListener('pointermove', event => {
                if (!window.arucoLive || !renderer || event.target !== renderer.domElement) return;
                const matrix = arucoMeshMatrix(), hits = getIntersects(event);
                const p = matrix && hits.length ? arucoToLocal(hits[0].point,matrix.clone().invert()) : null;
                arucoPost('ARUCO_COLLAB_CURSOR', {p});
            });
            document.addEventListener('pointerout', event => {
                if (window.arucoLive && renderer && event.target === renderer.domElement) arucoPost('ARUCO_COLLAB_CURSOR',{p:null});
            });
"""

PATCHES = [
    (
        "                if (typeof window.resetColorSettings === 'function') window.resetColorSettings();",
        "                if (!window.arucoLive && typeof window.resetColorSettings === 'function') window.resetColorSettings();",
    ),
    (
        "                if (typeof window.syncProjectToAllTabs === 'function') {\n"
        "                    window.syncProjectToAllTabs(projectData);\n"
        "                }\n"
        "                const hud = document.getElementById('info-hud');",
        "                const sent = window.syncProjectToAllTabs(projectData);\n"
        "                if (!sent) return false;\n"
        "                const hud = document.getElementById('info-hud');",
    ),
    (
        "                    setTimeout(() => { hud.classList.remove('visible'); }, 3000);\n"
        "                }\n"
        "            };\n"
        "            \n"
        "            // --- LOAD PROJECT ---",
        "                    clearTimeout(window.__studioSaveHudTimer);\n"
        "                    window.__studioSaveHudTimer = setTimeout(() => hud.classList.remove('visible'), 3000);\n"
        "                }\n"
        "                return true;\n"
        "            };\n"
        "            \n"
        "            // --- LOAD PROJECT ---",
    ),
    (
        "            window.executeGeometryCrop = function() {\n"
        "                const tm = getTargetMesh();\n"
        "                if (!tm || !tm.geometry) return;",
        "            window.executeGeometryCrop = function() {\n"
        "                const tm = getTargetMesh();\n"
        "                if (!tm || !tm.geometry) return false;",
    ),
    (
        '                    alert("Cảnh báo: Giới hạn cắt quá hẹp khiến không còn tam giác nào. Vui lòng mở rộng phạm vi cắt.");\n'
        "                    return;",
        '                    alert("Cảnh báo: Giới hạn cắt quá hẹp khiến không còn tam giác nào. Vui lòng mở rộng phạm vi cắt.");\n'
        "                    return false;",
    ),
    (
        "            };\n            window.restoreOriginalFullMesh = function() {",
        "                return true;\n            };\n            window.restoreOriginalFullMesh = function() {",
    ),
    (
        "            window.executeMeshRefine = function() {\n"
        "                const tm = getTargetMesh();\n"
        "                if (!tm || !tm.geometry) return;",
        "            window.executeMeshRefine = function() {\n"
        "                const tm = getTargetMesh();\n"
        "                if (!tm || !tm.geometry) return false;\n"
        "                const wasOpen = refinePanelVisible;",
    ),
    (
        "                setTimeout(() => {\n"
        "                    try {\n"
        "                        if (!window.preRefineGeometry) {",
        "                return new Promise(resolve => setTimeout(() => {\n"
        "                    try {\n"
        "                        if (window.arucoLive && (arucoLockBlocked || !arucoEditable() || (wasOpen && !refinePanelVisible))) {\n"
        "                            resolve(false);\n"
        "                            return;\n"
        "                        }\n"
        "                        if (!window.preRefineGeometry) {",
    ),
    (
        '                    } catch(err) {\n                        console.error("Refine execution error:", err);',
        '                        resolve(true);\n                    } catch(err) {\n'
        '                        resolve(false);\n                        console.error("Refine execution error:", err);',
    ),
    (
        "                }, 25);\n            };\n            // --- LIGHTING & DISPLAY STUDIO CONTROLS ---",
        "                }, 25));\n            };\n            // --- LIGHTING & DISPLAY STUDIO CONTROLS ---",
    ),
    (
        "                if (!hit) return;\n"
        "                // Mode 4: 3D Mesh Weld\n"
        "                if (healSettings.mode === 'weld') {\n"
        "                    applyMeshWeldAtPoint(hit.point, healSettings.radiusMm, healSettings.strength);\n"
        "                    return;\n"
        "                }\n"
        "                if (!hit.uv || !window.ensureHealCanvas()) return;",
        "                if (!hit) return false;\n"
        "                if (healSettings.mode === 'weld') {\n"
        "                    return applyMeshWeldAtPoint(hit.point, healSettings.radiusMm, healSettings.strength);\n"
        "                }\n"
        "                if (!hit.uv || !window.ensureHealCanvas()) return false;",
    ),
    (
        "                    if (distMoved < minSpacing && (now - lastDabTime) < 25) {\n                        return;",
        "                    if (distMoved < minSpacing && (now - lastDabTime) < 25) {\n                        return false;",
    ),
    (
        "            }\n            function startHealStrokeAtHit(hit) {\n",
        "                return true;\n"
        "            }\n"
        "            function startHealStrokeAtHit(hit) {\n"
        "                if (healSettings.mode === 'weld') return apply3DHealAtHit(hit, true);\n",
    ),
    (
        "            function applyMeshWeldAtPoint(hitPoint, radiusMm, strengthVal) {\n"
        "                const tm = getTargetMesh();\n"
        "                if (!tm || !tm.geometry) return;\n"
        "                const pos = tm.geometry.attributes.position;\n"
        "                if (!pos || pos.count === 0) return;",
        "            function applyMeshWeldAtPoint(hitPoint, radiusMm, strengthVal) {\n"
        "                const tm = getTargetMesh();\n"
        "                if (!tm || !tm.geometry) return false;\n"
        "                const pos = tm.geometry.attributes.position;\n"
        "                if (!pos || pos.count === 0) return false;",
    ),
    (
        "                    if (tm.userData) tm.userData.isCropped = true;\n"
        "                }\n"
        "            }\n"
        "            window.downloadHealedTexture",
        "                    if (tm.userData) tm.userData.isCropped = true;\n"
        "                    return true;\n"
        "                }\n"
        "                return false;\n"
        "            }\n"
        "            window.downloadHealedTexture",
    ),
    (
        "                        pushHealUndo();\n                        startHealStrokeAtHit(hits[0]);",
        "                        if (!window.arucoLive) pushHealUndo();\n"
        "                        startHealStrokeAtHit(hits[0]);",
    ),
    (
        "            init();\n        </script>",
        INIT_DRAGGABLE_PANELS + STUDIO_STATE + COLLAB_BRIDGE + "            init();\n        </script>",
    ),
    (
        "                initDraggablePanels();\n                animate();\n                selectTool('view');\n",
        "                initDraggablePanels();\n                animate();\n                selectTool('view');\n"
        "                arucoRestoreState();\n",
    ),
    # The texture finishes loading after a saved project restored its render
    # mode (or after the user picked one), and put the photo back on the mesh.
    (
        "                            if (renderer && scene && camera) renderer.render(scene, camera);\n"
        "                        });\n"
        "                        if (loadedFaceTexture) {\n",
        "                            if (currentRenderMode !== 'texture') window.setRenderMode(currentRenderMode);\n"
        "                            if (renderer && scene && camera) renderer.render(scene, camera);\n"
        "                        });\n"
        "                        if (loadedFaceTexture) {\n",
    ),
    (
        "            function onDown(event) {\n",
        "            function onDown(event) {\n                if (window.arucoRole === 'viewer') return;\n",
    ),
    (
        "            function endAllDrags() {\n",
        "            function endAllDrags() {\n                arucoSyncMarks();\n",
    ),
    # Record what drew each mark (see STUDIO_STATE).
    (
        "                                drawSurfaceLine(measurePoints[0], measurePoints[1]);\n",
        "                                drawSurfaceLine(measurePoints[0], measurePoints[1], { recordStroke: true });\n",
    ),
    (
        "            function drawSurfaceLine(p1, p2, color = null) {\n",
        "            function drawSurfaceLine(p1, p2, { color = null, recordStroke = false } = {}) {\n",
    ),
    (
        "                return tube; // Return for linking to label\n",
        "                if (recordStroke) {\n"
        "                    tube.userData.arucoStroke = { points: projected, style: arucoStyle(), arucoId: arucoUuid() };\n"
        "                }\n"
        "                return tube; // Return for linking to label\n",
    ),
    (
        "                        tempMeshes.forEach(m => drawnObjects.push(m));\n",
        "                        const arucoStrokeRecord = { points: drawPoints.map(p => p.clone()), style: arucoStyle(), arucoId: arucoUuid() };\n"
        "                        tempMeshes.forEach(m => { m.userData.arucoStroke = arucoStrokeRecord; });\n"
        "                        tempMeshes.forEach(m => drawnObjects.push(m));\n",
    ),
    (
        "                                points: [areaResult.center],\n",
        "                                points: [areaResult.center],\n"
        "                                arucoLoop: drawPoints.map(p => p.clone()),\n"
        "                                arucoStyle: arucoStyle(),\n",
    ),
    (
        "                    projected: projected,\n",
        "                    projected: projected,\n"
        "                    arucoStyle: arucoStyle(),\n",
    ),
    (
        "                        points: [pointA.clone(), pointB.clone(), pointC.clone()],\n",
        "                        points: [pointA.clone(), pointB.clone(), pointC.clone()],\n"
        "                        arucoStyle: arucoStyle(),\n",
    ),
    (
        "                // Tự động đồng nhất sang tất cả các Tab trong Streamlit (chỉ cập nhật đồng bộ, không tải file .json)\n",
        "                projectData.marks = window.arucoCollectMarks();\n"
        "                // Tự động đồng nhất sang tất cả các Tab trong Streamlit (chỉ cập nhật đồng bộ, không tải file .json)\n",
    ),
    (
        "            const SYNC_SERVER_PORT = __ARUCO_SYNC_PORT__;\n",
        "            const SYNC_SERVER_PORT = 0; // Streamlit bridge removed: saves go through the parent page.\n",
    ),
    (
        'hud.innerText = "✨ Đã đồng bộ & cập nhật mô hình sang tất cả các Tab!";',
        'hud.innerText = "⏳ Đang lưu Project lên máy chủ…";',
    ),
    # The OBJ export (Save Project, "Tải File .OBJ") wrote bare "v x y z", so a
    # saved mesh lost the reconstruction's per-vertex colours and the
    # vertex-colour render mode went black. Keep "v x y z r g b" when present.
    (
        "                const uvs = geom.attributes.uv;\n"
        "                if (!pos || pos.count === 0) return null;\n"
        "                const nl = String.fromCharCode(10);\n",
        "                const uvs = geom.attributes.uv;\n"
        "                const cols = geom.attributes.color;\n"
        "                if (!pos || pos.count === 0) return null;\n"
        "                const nl = String.fromCharCode(10);\n",
    ),
    (
        "                const uniqueNorms = [];\n                const vertMap = new Map();\n",
        "                const uniqueNorms = [];\n                const uniqueCols = [];\n"
        "                const vertMap = new Map();\n",
    ),
    (
        "                            if (norm) uniqueNorms.push([nx, ny, nz]);\n",
        "                            if (norm) uniqueNorms.push([nx, ny, nz]);\n"
        "                            if (cols) uniqueCols.push([cols.getX(idx), cols.getY(idx), cols.getZ(idx)]);\n",
    ),
    (
        '                    objData += "v " + v[0].toFixed(4) + " " + v[1].toFixed(4) + " " + v[2].toFixed(4) + nl;\n',
        '                    const vc = cols ? uniqueCols[i] : null;\n'
        '                    objData += "v " + v[0].toFixed(4) + " " + v[1].toFixed(4) + " " + v[2].toFixed(4)'
        ' + (vc ? " " + vc[0].toFixed(4) + " " + vc[1].toFixed(4) + " " + vc[2].toFixed(4) : "") + nl;\n',
    ),
]


# ---- DESIGN.md theme ---------------------------------------------------------
# The original Studio mixes a dozen accent palettes (Stanford red, Tailwind sky,
# violet, amber, emerald...). DESIGN.md asks for one action colour (Scan Blue),
# lime only as a signal on dark surfaces, coral/lime/blue for the X/Y/Z axes,
# ink surfaces for the 3D viewport and flat (gradient-free) chrome. The theme is
# applied in three passes over the patched template: flatten gradients, remap
# the original chrome colours onto the DESIGN.md scales, then append a
# stylesheet for what colour swaps cannot express (radius, borders, type).
# Behaviour and markup are untouched.

# Patches that must run before the colour remap.
THEME_PATCHES = [
    # A WebGL failure is an error: Red, not the coral the X axis gets.
    (
        "document.body.innerHTML = '<div style=\"color:#f87171;",
        "document.body.innerHTML = '<div style=\"color:#EF6661;",
    ),
    # Both distance-mode toggles share one selected style (Scan Blue).
    ("btnSurface.style.border = '1px solid #10b981';", "btnSurface.style.border = '1px solid #06b6d4';"),
    ("btnSurface.style.background = 'rgba(16, 185, 129, 0.35)';", "btnSurface.style.background = 'rgba(6, 182, 212, 0.35)';"),
    ("btnSurface.style.color = '#6ee7b7';", "btnSurface.style.color = '#67e8f9';"),
    # Non-1:1 scale is a soft warning (coral), 1:1 is "done" (lime).
    ('badge.style.color = (Math.abs(s - 1.0) < 0.001) ? "#6ee7b7" : "#fde047";',
     'badge.style.color = (Math.abs(s - 1.0) < 0.001) ? "#C8FF3E" : "#FF7A59";'),
]

INK = {50: "#F8FAFF", 200: "#E2E6EF", 300: "#D0D4DC", 400: "#9EA1A9", 700: "#3B404A",
       800: "#252932", 950: "#0A0D15"}
BLUE = {300: "#A0BCFF", 400: "#7199FF", 600: "#2349F0", 700: "#1937CE", 900: "#0B1E67"}
LIME_300 = "#C8FF3E"
CORAL_400 = "#FF7A59"

# Original chrome colour (lower-case hex as written) -> DESIGN.md colour.
# Upper-case hex is left alone on purpose: that is the surgical-marker palette
# (#9C27B0, #2196F3, ...), which is drawing data, not chrome.
HEX_MAP = {
    **dict.fromkeys(["#1c1c1e", "#1a1a1a", "#0b0f19"], INK[950]),
    **dict.fromkeys(["#f5f5f4", "#f1f5f9"], INK[50]),
    **dict.fromkeys(["#e2e8f0", "#e3f2fd", "#e0f2fe", "#e0e7ff"], INK[200]),
    **dict.fromkeys(["#cbd5e1", "#fca5a5"], INK[300]),
    "#94a3b8": INK[400],
    "#475569": INK[700],
    "#1e293b": INK[800],
    # every panel accent (sky, cyan, violet, indigo, amber, pink) -> Scan Blue
    **dict.fromkeys(["#38bdf8", "#60a5fa", "#22d3ee", "#06b6d4", "#a78bfa", "#818cf8",
                     "#64b5f6", "#f59e0b", "#fbbf24"], BLUE[400]),
    **dict.fromkeys(["#93c5fd", "#7dd3fc", "#67e8f9", "#c4b5fd", "#ddd6fe", "#f472b6",
                     "#f9a8d4", "#fbcfe8", "#fcd34d", "#fde68a"], BLUE[300]),
    **dict.fromkeys(["#2563eb", "#0284c7", "#3b82f6", "#2196f3", "#8b5cf6", "#7c3aed",
                     "#9333ea", "#d97706"], BLUE[600]),
    **dict.fromkeys(["#1d4ed8", "#0369a1", "#b45309"], BLUE[700]),
    "#2e1065": BLUE[900],
    # success / measured values / Y axis -> lime (dark surfaces only)
    **dict.fromkeys(["#10b981", "#34d399", "#4ade80", "#4caf50", "#6ee7b7", "#a7f3d0",
                     "#a5d6a7", "#d1fae5", "#059669"], LIME_300),
    # X axis
    "#f87171": CORAL_400,
}

# Original rgb triplet (inside rgb()/rgba()) -> DESIGN.md rgb, alpha kept.
_INK_900, _INK_800 = (20, 24, 33), (37, 41, 50)
_BLUE_400, _BLUE_600 = (113, 153, 255), (35, 73, 240)
RGB_MAP = {
    **dict.fromkeys([(15, 23, 42), (28, 25, 23)], _INK_900),
    **dict.fromkeys([(30, 41, 59), (41, 37, 36), (30, 27, 75), (140, 21, 21)], _INK_800),
    **dict.fromkeys([(6, 182, 212), (56, 189, 248), (14, 165, 233), (59, 130, 246),
                     (96, 165, 250), (167, 139, 250), (139, 92, 246), (124, 58, 237),
                     (99, 102, 241), (79, 70, 229), (245, 158, 11), (244, 114, 182),
                     (156, 39, 176), (123, 31, 162), (14, 116, 144)], _BLUE_400),
    **dict.fromkeys([(37, 99, 235), (29, 78, 216), (2, 132, 199), (33, 150, 243)], _BLUE_600),
    **dict.fromkeys([(16, 185, 129), (5, 150, 105), (76, 175, 80)], (200, 255, 62)),
    **dict.fromkeys([(239, 68, 68), (255, 152, 0)], (255, 122, 89)),
    (244, 67, 54): (239, 102, 97),  # delete / close -> red-400
}

# three.js colours (0xRRGGBB literals) of scene chrome.
THREE_MAP = {
    "0x1a1a1a": "0x0a0d15",  # scene background: ink-950
    "0x3b82f6": "0x3b404a",  # grid centre line: ink-700
    "0x334155": "0x252932",  # grid: ink-800
    "0xf59e0b": "0xc8ff3e",  # crop box: selection = lime
    "0xa78bfa": "0xc8ff3e",  # heal brush ring: selection = lime
    "0xef4444": "0xff7a59",  # crop handles X: coral
    "0x10b981": "0xc8ff3e",  # crop handles Y: lime
    "0x06b6d4": "0x7199ff",  # crop handles Z, straight ruler: blue-400
    "0x38bdf8": "0x7199ff",  # crop gizmo, sample-mode ring: blue-400
}

FONT_LINKS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600'
    '&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">\n'
)

DESIGN_CSS = """        <style id="aruco-design">
            /* ArUco DESIGN.md: ink viewport, ink-900 panels with ink-800 borders and no
               shadows (dark mode), Scan Blue as the one action colour, lime only as a
               signal on dark, Inter for UI and JetBrains Mono for data. */
            :root {
                --ink-50: #F8FAFF; --ink-200: #E2E6EF; --ink-300: #D0D4DC; --ink-400: #9EA1A9;
                --ink-500: #71747C; --ink-700: #3B404A; --ink-800: #252932; --ink-900: #141821;
                --ink-950: #0A0D15;
                --blue-200: #C8D9FF; --blue-300: #A0BCFF; --blue-400: #7199FF; --blue-600: #2349F0;
                --blue-700: #1937CE; --blue-800: #142D94; --blue-900: #0B1E67;
                --lime-300: #C8FF3E; --coral-400: #FF7A59; --red-400: #EF6661;
                --surface: rgba(20, 24, 33, 0.94);
                --font-ui: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
                --font-data: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
                --ease: cubic-bezier(.2, .8, .2, 1);
            }
            html, body { background: var(--ink-950); color: var(--ink-50); font-family: var(--font-ui); touch-action: auto; }
            button, input, select, textarea { font-family: inherit; }
            input[type="checkbox"] { accent-color: var(--blue-400); }
            select { background: var(--ink-800) !important; border-color: var(--ink-700) !important; color: var(--ink-50) !important; border-radius: 6px !important; }

            .annotation-header > .material-icons { margin-inline-start: auto; }
            .annotation-delete {
                display: grid;
                place-items: center;
                flex: 0 0 28px;
                height: 28px;
                margin-inline-start: 4px;
                padding: 0;
                border: 0;
                border-radius: 4px;
                background: transparent;
                color: inherit;
                cursor: pointer;
            }
            .annotation-delete .material-icons { font-size: 16px; }
            .annotation-delete:hover { background: rgba(0, 0, 0, .2); }
            .annotation-delete:focus-visible { outline: 2px solid currentColor; outline-offset: -2px; }

            /* floating surfaces */
            .toolbar, .lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel, .nav-panel {
                background: var(--surface);
                border: 1px solid var(--ink-800);
                box-shadow: none;
                color: var(--ink-50);
                font-family: var(--font-ui);
            }
            .lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel {
                border-radius: 16px;
                max-width: calc(100vw - 88px);
            }
            @media (max-width: 400px) {
                .panel-minimized { min-width: 0 !important; max-width: calc(100vw - 88px) !important; }
                .setting-row { flex-wrap: wrap; }
                .settings-panel .color-presets { grid-template-columns: repeat(auto-fit, 36px); }
            }
            .toolbar, .nav-panel { border-radius: 12px; }
            .panel-minimized { box-shadow: none !important; }
            /* Let touch gestures scroll the controls while the canvas keeps its own gestures. */
            .toolbar, .tool-btn { touch-action: pan-y; }
            .lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel {
                touch-action: pan-y;
                overscroll-behavior-y: contain;
            }
            .settings-panel .color-preset { touch-action: pan-y; }
            .panel-header { touch-action: none; }
            .toolbar, .lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel { scrollbar-color: var(--ink-700) transparent; }
            .toolbar::-webkit-scrollbar-thumb, .crop-panel::-webkit-scrollbar-thumb,
            .heal-panel::-webkit-scrollbar-thumb, .refine-panel::-webkit-scrollbar-thumb { background: var(--ink-700); }

            /* toolbar: active tool = Scan Blue with a lime glyph (the app icon pairing) */
            .tool-btn {
                background: transparent; color: var(--ink-300); border-radius: 8px;
                transition: background-color 120ms var(--ease), color 120ms var(--ease);
            }
            .tool-btn:hover { background: var(--ink-800); transform: none; box-shadow: none; }
            .tool-btn:hover .tool-label { color: var(--ink-50); }
            .tool-btn { width: 100%; min-width: 0; height: auto; }
            .tool-btn:focus-visible { outline-offset: -2px; }
            .tool-label {
                max-width: 100%; white-space: normal;
                color: var(--ink-400); font-size: 9px; font-weight: 500; letter-spacing: 0;
            }
            .tool-btn.active { background: var(--blue-600); box-shadow: none; transform: none; }
            .tool-btn.active i { color: var(--lime-300); }
            .tool-btn.active .tool-label { color: #FFFFFF; text-shadow: none; }
            .tool-btn.fs-active { background: var(--blue-600) !important; border: 1px solid var(--blue-400) !important; box-shadow: none !important; }
            /* an open lighting/refine panel: outlined, never filled (only the current tool is) */
            .tool-btn.panel-open:not(.active) { box-shadow: inset 0 0 0 1.5px var(--blue-400); }
            .tool-btn.panel-open:not(.active) i { color: var(--blue-300); }
            .divider { background: var(--ink-800); }

            /* Panel titles and controls */
            .panel-header {
                color: var(--ink-50) !important; border-bottom: 1px solid var(--ink-800) !important;
                font-size: 12px; font-weight: 600; text-transform: none;
            }
            .panel-header > span { font-size: 12px !important; font-weight: 600 !important; }
            .minimize-panel-btn, .close-panel-btn {
                background: var(--ink-800); color: var(--ink-300); border-radius: 6px;
                transition: background-color 120ms var(--ease), color 120ms var(--ease);
            }
            .minimize-panel-btn:hover { background: var(--ink-700); color: var(--ink-50); }
            .close-panel-btn:hover { background: var(--red-400); color: var(--ink-950); transform: none; }

            /* labels, values, sliders, switches */
            .setting-label { color: var(--ink-300); }
            .setting-label[style*="margin-bottom"] {
                color: var(--ink-400) !important; font-size: 11px !important; font-weight: 500 !important;
                letter-spacing: 0.08em; text-transform: uppercase;
            }
            .setting-label[style*="margin-bottom"] .material-icons { color: var(--ink-400) !important; }
            .value-display {
                color: var(--ink-50) !important; font-family: var(--font-data);
                font-size: 12px; font-weight: 500; font-variant-numeric: tabular-nums;
                white-space: nowrap; flex-shrink: 0; margin-left: 8px;
            }
            .slider { background: var(--ink-700); }
            .slider::-webkit-slider-thumb { background: var(--blue-400); box-shadow: 0 0 0 3px rgba(113, 153, 255, 0.25); }
            .slider::-moz-range-thumb { background: var(--blue-400); border: 0; }
            .toggle-slider { background-color: var(--ink-700); }
            input:checked + .toggle-slider { background-color: var(--blue-600); }
            .color-preset { border-radius: 6px; }
            .color-preset.active, .color-preset:hover { border-color: var(--ink-50); box-shadow: 0 0 0 2px var(--blue-400); }

            /* segmented options: secondary, selected = Scan Blue */
            .light-preset-btn, .mat-mode-btn, .heal-mode-btn, .refine-level-btn {
                background: var(--ink-800); border: 1px solid var(--ink-700); color: var(--ink-200);
                border-radius: 8px; font-weight: 500; box-shadow: none;
                transition: background-color 120ms var(--ease), border-color 120ms var(--ease), color 120ms var(--ease);
            }
            .light-preset-btn:hover, .mat-mode-btn:hover, .heal-mode-btn:hover, .refine-level-btn:hover {
                background: var(--ink-700); border-color: var(--ink-500); color: var(--ink-50);
            }
            .light-preset-btn.active, .mat-mode-btn.active, .heal-mode-btn.active, .refine-level-btn.active {
                background: var(--blue-600) !important; border-color: var(--blue-400) !important;
                color: #FFFFFF !important; font-weight: 600; box-shadow: none !important;
            }

            /* inline-styled panel buttons: secondary by default ... */
            :is(.lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel) button[style]:not([id^="btn-mode-"]) {
                background: var(--ink-800) !important; border: 1px solid var(--ink-700) !important;
                color: var(--ink-200) !important; border-radius: 8px !important; box-shadow: none !important;
                font-weight: 500 !important;
                transition: background-color 120ms var(--ease), border-color 120ms var(--ease), color 120ms var(--ease);
            }
            :is(.lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel) button[style]:not([id^="btn-mode-"]):hover {
                background: var(--ink-700) !important; border-color: var(--ink-500) !important; color: var(--ink-50) !important;
            }
            /* ... and the two "apply" actions are primary (the :is() carries an id so it
               outranks the rule above) */
            :is(.crop-panel, .refine-panel) button:is([onclick="executeGeometryCrop()"], #btn-refine-apply) {
                background: var(--blue-600) !important; border-color: var(--blue-600) !important;
                color: #FFFFFF !important; font-weight: 600 !important;
            }
            :is(.crop-panel, .refine-panel) button:is([onclick="executeGeometryCrop()"], #btn-refine-apply):hover {
                background: var(--blue-700) !important; border-color: var(--blue-700) !important; color: #FFFFFF !important;
            }
            .refine-panel #btn-refine-apply:disabled { background: var(--blue-800) !important; border-color: var(--blue-800) !important; cursor: progress; }
            #btn-mode-direct, #btn-mode-surface { border-radius: 8px !important; }

            /* measurement read-out */
            .measurement-box { background: var(--ink-950); border: 1px solid var(--ink-800); border-radius: 12px; }
            .measurement-label { color: var(--ink-400); font-weight: 500; letter-spacing: 0.08em; }
            .measurement-value { color: var(--lime-300); font-family: var(--font-data); font-variant-numeric: tabular-nums; }
            #measure-box [id^="val-"], #live-scale-input, #refine-poly-count, #crop-box-vol,
            #val-box-w, #val-box-h, #val-box-d, [id$="-range-display"] {
                font-family: var(--font-data) !important; font-variant-numeric: tabular-nums;
            }

            /* HUD and toasts */
            .info-hud {
                background: rgba(20, 24, 33, 0.94); color: var(--ink-50);
                border: 1px solid var(--ink-800); border-radius: 8px; box-shadow: none;
                font-family: var(--font-ui);
            }

            /* 3D measurement labels (DESIGN.md 12): mono ink-50 on ink-900/90%,
               one accent per label marks the tool that made it */
            .floating-label {
                background: rgba(20, 24, 33, 0.9) !important; color: var(--ink-50) !important;
                border: 1px solid var(--ink-700) !important; border-left: 3px solid var(--blue-400) !important;
                border-radius: 6px; box-shadow: none; font-family: var(--font-data);
                font-variant-numeric: tabular-nums;
            }
            .floating-label.distance { border-left-color: var(--lime-300) !important; }
            .floating-label.angle { border-left-color: var(--coral-400) !important; }
            .floating-label.area { border-left-color: var(--blue-300) !important; }
            .label-close-btn { background: var(--red-400); color: var(--ink-950); }

            /* export actions: Save is the primary action, the rest secondary */
            .export-btn, .export-btn.capture {
                background: var(--surface) !important; border: 1px solid var(--ink-700);
                color: var(--ink-50); border-radius: 8px; font-weight: 500; box-shadow: none;
                transition: background-color 120ms var(--ease), border-color 120ms var(--ease);
            }
            .export-btn:hover, .export-btn:hover.capture {
                background: var(--ink-800) !important; border-color: var(--ink-500);
                box-shadow: none !important; transform: none !important;
            }
            .export-btn.save { background: var(--blue-600) !important; border-color: var(--blue-600); color: #FFFFFF; font-weight: 600; }
            .export-btn:hover.save { background: var(--blue-700) !important; border-color: var(--blue-700); box-shadow: none; }

            /* navigation */
            .nav-header-title { color: var(--ink-400); font-weight: 500; letter-spacing: 0.08em; }
            .nav-toggle-btn { background: var(--ink-800); border: 1px solid var(--ink-700); color: var(--ink-300); border-radius: 6px; }
            .nav-toggle-btn:hover { background: var(--blue-600); color: #FFFFFF; }
            .nav-btn, .rotate-btn {
                background: var(--ink-800); border: 1px solid var(--ink-700); color: var(--ink-200);
                border-radius: 6px; box-shadow: none;
                transition: background-color 120ms var(--ease), border-color 120ms var(--ease), color 120ms var(--ease);
            }
            .nav-btn:hover, .rotate-btn:hover {
                background: var(--blue-600); border-color: var(--blue-600); color: #FFFFFF;
                transform: none; box-shadow: none;
            }
            .nav-btn.center { background: var(--blue-900); border-color: var(--blue-700); color: var(--blue-200); }

            /* Phones (frame 560px wide or less): the canvas gets the screen. Tools dock
               along the bottom edge in thumb reach, one group at a time (Mô hình, Vẽ, Đo)
               with a switch button at the end; tool panels open as sheets above the dock;
               save/export shrink to an icon column under the navigation pad, which starts
               collapsed (see MOBILE_START). */
            .tool-group-switch { display: none; }
            #aruco-note-editor {
                position: fixed; left: 10px; right: 10px; bottom: 10px; z-index: 10002;
                display: flex; flex-direction: column; gap: 6px; padding: 10px 12px 12px;
                background: var(--surface); border: 1px solid var(--ink-700); border-radius: 14px;
                color: var(--ink-50); font-family: var(--font-ui);
            }
            #aruco-note-editor[hidden] { display: none; }
            #aruco-note-editor label { font-size: 12px; font-weight: 600; color: var(--ink-300); }
            #aruco-note-editor .note-editor-row { display: flex; gap: 8px; }
            #aruco-note-editor input {
                flex: 1; min-width: 0; height: 44px; padding: 0 12px;
                font-size: 16px; /* 16px keeps iOS from zooming the page on focus */
                background: var(--ink-950); color: var(--ink-50);
                border: 1px solid var(--ink-700); border-radius: 8px;
            }
            #aruco-note-editor input:focus-visible { outline: 2px solid var(--blue-400); outline-offset: 0; }
            #aruco-note-editor button {
                height: 44px; padding: 0 18px; border: 0; border-radius: 8px;
                background: var(--blue-600); color: #FFFFFF; font-size: 15px; font-weight: 600; cursor: pointer;
            }
            body.aruco-preview :is(.toolbar, .export-panel) { display: none !important; }
            @media (max-width: 560px), (max-height: 500px) {
                .toolbar {
                    top: auto; bottom: 10px; left: 10px; right: 10px;
                    width: auto; max-height: none;
                    flex-direction: row; gap: 2px; padding: 4px;
                    overflow-x: auto; overflow-y: hidden;
                    overscroll-behavior-x: contain; scrollbar-width: none;
                    touch-action: pan-x;
                    z-index: 101;
                }
                .toolbar::-webkit-scrollbar { display: none; }
                .tool-btn { flex: 1 1 0; width: auto; min-width: 44px; max-width: 76px; height: 52px; touch-action: pan-x; }
                .tool-label { font-size: 10px; line-height: 1.1; }
                .divider { display: none; }
                .toolbar[data-group="0"] > [data-group]:not([data-group="0"]),
                .toolbar[data-group="1"] > [data-group]:not([data-group="1"]),
                .toolbar[data-group="2"] > [data-group]:not([data-group="2"]) { display: none; }
                .tool-btn.tool-group-switch {
                    display: flex; flex: 0 0 52px; max-width: none; margin-left: auto;
                    border-left: 1px solid var(--ink-700); border-radius: 0 8px 8px 0;
                }
                .tool-group-switch i { color: var(--blue-300); }
                .tool-group-switch .tool-label { color: var(--ink-200); }
                .tool-group-dots { display: flex; gap: 3px; }
                .tool-group-dots > span { width: 4px; height: 4px; border-radius: 50%; background: var(--ink-700); }
                .tool-group-dots > span.on { background: var(--blue-300); }

                .lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel {
                    top: auto; left: 10px; right: 10px; bottom: 80px;
                    width: auto; max-width: none;
                    max-height: 52vh; /* the model stays in sight above the sheet */
                    padding: 14px;
                    z-index: 1001;
                }
                .panel-minimized { min-width: 0 !important; max-width: none !important; }
                .minimize-panel-btn, .close-panel-btn { width: 32px; height: 32px; }

                .nav-panel { top: 10px; right: 10px; }
                .nav-panel.collapsed { width: 140px; }
                .nav-toggle-btn { width: 32px; height: 32px; }

                .export-panel { top: 58px; bottom: auto; right: 10px; gap: 6px; max-width: none; }
                body:has(.nav-panel:not(.collapsed)) .export-panel { top: auto; bottom: 80px; }
                .export-btn { width: 40px; height: 40px; padding: 0; justify-content: center; }
                .export-btn i { font-size: 20px; }
                .export-btn span {
                    position: absolute; width: 1px; height: 1px; overflow: hidden;
                    clip: rect(0 0 0 0); white-space: nowrap;
                }

                .info-hud {
                    bottom: 80px; max-width: calc(100vw - 24px);
                    padding: 8px 14px; white-space: normal; text-align: center;
                }
                /* a note's floating field only shows the text; taps open the note editor */
                .annotation-input { pointer-events: none; }
                .annotation-body { cursor: text; }
            }
            /* Phones in landscape: height is what is scarce, so the dock runs down the
               left edge (icons only; names stay for screen readers) and panels open as
               a sheet along the right edge. */
            @media (max-height: 500px) and (min-width: 561px) {
                .toolbar {
                    top: 8px; bottom: 8px; left: 8px; right: auto;
                    width: 52px; flex-direction: column; gap: 2px; padding: 4px;
                    overflow-x: hidden; overflow-y: auto; overscroll-behavior-y: contain;
                    touch-action: pan-y;
                }
                .tool-btn { flex: 0 0 36px; width: 100%; min-width: 0; max-width: none; height: 36px; min-height: 0; touch-action: pan-y; }
                .tool-btn .tool-label {
                    position: absolute; width: 1px; height: 1px; overflow: hidden;
                    clip: rect(0 0 0 0); white-space: nowrap;
                }
                .tool-btn i { font-size: 22px; }
                .tool-btn.tool-group-switch {
                    flex: 0 0 44px; margin: auto 0 0; gap: 3px;
                    border-left: 0; border-top: 1px solid var(--ink-700); border-radius: 0 0 8px 8px;
                }
                .tool-group-switch .tool-label {
                    position: static; width: auto; height: auto; clip: auto;
                    font-size: 9px;
                }

                .lighting-panel, .crop-panel, .heal-panel, .refine-panel, .settings-panel {
                    top: 8px; bottom: 8px; right: 8px; left: auto;
                    width: min(320px, calc(100vw - 80px)); max-height: none;
                }
                .panel-minimized { top: auto; bottom: 8px; }

                .nav-panel { top: 8px; right: 8px; }
                .export-panel { top: 56px; right: 8px; }
                body:has(.nav-panel:not(.collapsed)) .export-panel { top: auto; bottom: 8px; }
                .info-hud { top: 10px; bottom: auto; max-width: calc(100vw - 360px); }
            }

            /* focus ring: 2px, offset 2px */
            button:focus-visible, input:focus-visible, select:focus-visible {
                outline: 2px solid var(--blue-400); outline-offset: 2px;
            }
            @media (prefers-reduced-motion: reduce) {
                *, *::before, *::after { transition: none !important; animation: none !important; }
            }
        </style>
"""


def flatten_gradients(text: str) -> str:
    """Replace each ``linear-gradient(<angle>, c1, ...)`` with its first stop ``c1``."""
    out: list[str] = []
    pos = 0
    while (start := text.find("linear-gradient(", pos)) != -1:
        out.append(text[pos:start])
        depth, i = 0, start + len("linear-gradient")
        args, arg_start = [], i + 1
        while True:
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(text[arg_start:i].strip())
                    break
            elif ch == "," and depth == 1:
                args.append(text[arg_start:i].strip())
                arg_start = i + 1
            i += 1
        assert args[0].endswith("deg"), args
        out.append(args[1])
        pos = i + 1
    out.append(text[pos:])
    return "".join(out)


def remap_colours(text: str) -> str:
    text = re.sub(r"#[0-9a-f]{6}\b", lambda m: HEX_MAP.get(m.group(0), m.group(0)), text)

    def rgb(match: re.Match[str]) -> str:
        triplet = tuple(int(match.group(n)) for n in (2, 3, 4))
        if triplet not in RGB_MAP:
            return match.group(0)
        r, g, b = RGB_MAP[triplet]
        alpha = match.group(5) or ""
        return f"{match.group(1)}({r}, {g}, {b}{alpha})"

    text = re.sub(r"(rgba?)\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(,\s*[\d.]+\s*)?\)", rgb, text)
    for old, new in THREE_MAP.items():
        text = text.replace(old, new)
    return text


def apply_theme(template: str) -> str:
    for old, new in THEME_PATCHES:
        template = replace_once(template, old, new)
    template = remap_colours(flatten_gradients(template))
    template = replace_once(template, "<!--aruco-vendor:material-icons.css-->\n",
                            "<!--aruco-vendor:material-icons.css-->\n        " + FONT_LINKS)
    head_end = template.index("</head>")
    return template[:head_end] + DESIGN_CSS + "    " + template[head_end:]


# The original sized the canvas to the requested height. The app now sizes the
# frame (one screen tall on phones), so the canvas follows the frame and the
# requested height is only the fallback.
FRAME_HEIGHT = ("__ARUCO_HEIGHT__ || window.innerHeight", "window.innerHeight || __ARUCO_HEIGHT__")
MOBILE_START = (
    "                initDraggablePanels();\n",
    "                initDraggablePanels();\n"
    "                // Phones: keep the navigation pad off the model until asked for.\n"
    "                if (window.arucoPhone() && navPanelExpanded) window.toggleNavPanel();\n"
    + r"""                // Phones: the dock shows one group of tools at a time (the toolbar's
                // dividers mark the groups; undo/clear stay with the measuring tools) and
                // its last button switches to the next group. Hidden on wider frames.
                (function arucoToolGroups() {
                    const bar = document.querySelector('.toolbar');
                    if (!bar) return;
                    const names = ['Mô hình', 'Vẽ', 'Đo'];
                    let index = 0;
                    Array.from(bar.children).forEach((el) => {
                        if (el.classList.contains('divider')) index = Math.min(index + 1, names.length - 1);
                        else el.dataset.group = String(index);
                    });
                    const icons = names.map((_, i) => {
                        const icon = bar.querySelector('[data-group="' + i + '"] i');
                        return icon ? icon.textContent : 'apps';
                    });
                    const button = document.createElement('button');
                    button.type = 'button';
                    button.className = 'tool-btn tool-group-switch';
                    button.innerHTML = '<span class="tool-group-dots" aria-hidden="true">' +
                        names.map(() => '<span></span>').join('') + '</span>' +
                        '<i aria-hidden="true" class="material-icons"></i><span class="tool-label"></span>';
                    bar.appendChild(button);
                    function showGroup(group) {
                        const next = (group + 1) % names.length;
                        bar.dataset.group = String(group);
                        button.querySelector('i').textContent = icons[next];
                        button.querySelector('.tool-label').textContent = names[next];
                        button.title = 'Chuyển sang nhóm ' + names[next];
                        button.setAttribute('aria-label', 'Đang ở nhóm ' + names[group] + '. Chuyển sang nhóm ' + names[next]);
                        button.querySelectorAll('.tool-group-dots > span').forEach((dot, i) => dot.classList.toggle('on', i === group));
                        bar.scrollLeft = 0;
                    }
                    button.addEventListener('click', () => showGroup((Number(bar.dataset.group) + 1) % names.length));
                    showGroup(0);
                })();
                // Phones: a tool sheet must not sit on the model the user is about to draw
                // on. The drawing/measuring sheet opens collapsed to its title strip
                // ("+" opens it), and touching the model collapses any open sheet.
                (function arucoMobileSheets() {
                    const phone = window.arucoPhone;
                    const sheets = ['settings', 'lighting-panel', 'crop-panel', 'heal-panel', 'refine-panel'];
                    const isShown = (panel) => getComputedStyle(panel).display !== 'none';
                    const collapse = (panel) => {
                        if (panel && isShown(panel) && !panel.classList.contains('panel-minimized')) {
                            window.toggleMinimizePanel(panel.id);
                        }
                    };
                    const settings = document.getElementById('settings');
                    if (settings) {
                        let shown = isShown(settings);
                        new MutationObserver(() => {
                            const now = isShown(settings);
                            if (now && !shown && phone()) collapse(settings);
                            shown = now;
                        }).observe(settings, { attributes: true, attributeFilter: ['style'] });
                    }
                    // Only a touch that changes the model (draw, measure, note, heal, crop)
                    // collapses the sheet; turning the model in "Góc nhìn" leaves it open.
                    if (renderer && renderer.domElement) {
                        renderer.domElement.addEventListener('pointerdown', () => {
                            if (phone() && window.arucoTouchEdits()) sheets.forEach((id) => collapse(document.getElementById(id)));
                        }, true);
                    }
                })();
                arucoSyncToolStates();
                // Phones: "Toàn màn hình" asks the app page for focus mode. The page hides
                // its header and gives this frame the whole screen (iPhone Safari cannot
                // make a page element fullscreen), then answers with FOCUS_STATE.
                (function arucoFocusMode() {
                    if (!window.parent || window.parent === window) return;
                    const button = document.getElementById('t-fullscreen');
                    const nativeToggle = window.toggleFullScreen;
                    let focused = false;
                    function showFocus(on) {
                        focused = on;
                        if (!button) return;
                        button.classList.toggle('fs-active', on);
                        button.querySelector('i').innerText = on ? 'fullscreen_exit' : 'fullscreen';
                        button.title = on ? 'Thoát toàn màn hình' : 'Toàn màn hình';
                        button.querySelector('.tool-label').textContent = on ? 'Thoát' : 'Toàn màn hình';
                    }
                    window.toggleFullScreen = function() {
                        if (!focused && !window.arucoPhone()) return nativeToggle.apply(this, arguments);
                        arucoPost('ARUCO_STUDIO_FOCUS', { on: !focused });
                    };
                    window.addEventListener('message', (event) => {
                        if (event.source !== window.parent) return;
                        const msg = event.data || {};
                        if (msg.type === 'ARUCO_STUDIO_FOCUS_STATE') showFocus(!!msg.on);
                    });
                })();
                // Phones: a note is written in one fixed field just above the keyboard, not
                // in the small field floating at the note's point, which the keyboard covers.
                // The app page reports how much of this frame the keyboard hides.
                (function arucoNoteEditor() {
                    const editor = document.createElement('div');
                    editor.id = 'aruco-note-editor';
                    editor.hidden = true;
                    editor.innerHTML = '<label for="aruco-note-text"></label>' +
                        '<div class="note-editor-row"><input id="aruco-note-text" type="text" enterkeyhint="done"' +
                        ' autocomplete="off" placeholder="Nhập ghi chú…"><button type="button">Xong</button></div>';
                    document.body.appendChild(editor);
                    const title = editor.querySelector('label');
                    const field = editor.querySelector('input');
                    const done = editor.querySelector('button');
                    let note = null;
                    let keyboardInset = 0;
                    const place = () => { editor.style.bottom = (keyboardInset + 10) + 'px'; };
                    const noteInput = (a) => a && a.label.querySelector('.annotation-input');
                    function openNote(a) {
                        if (!arucoEditable() || !noteInput(a)) return;
                        note = a;
                        title.textContent = 'Ghi chú ' + a.id;
                        field.value = noteInput(a).value;
                        editor.hidden = false;
                        place();
                        field.focus();
                    }
                    function closeNote() {
                        if (!note) return;
                        const input = noteInput(note);
                        note = null;
                        editor.hidden = true;
                        field.blur();
                        // The collab bridge syncs a note's text on "change".
                        if (input) input.dispatchEvent(new Event('change', { bubbles: true }));
                    }
                    field.addEventListener('input', () => { const input = noteInput(note); if (input) input.value = field.value; });
                    field.addEventListener('keydown', (e) => {
                        e.stopPropagation();
                        if (e.key === 'Enter') { e.preventDefault(); closeNote(); }
                    });
                    done.addEventListener('pointerdown', (e) => e.preventDefault());
                    done.addEventListener('click', closeNote);
                    // Tapping a note's text opens it here (the floating field ignores taps on phones).
                    document.addEventListener('click', (e) => {
                        if (!window.arucoPhone() || !e.target.closest) return;
                        const body = e.target.closest('.annotation-body');
                        const a = body && annotations.find((item) => item.label.contains(body));
                        if (a) { e.preventDefault(); e.stopPropagation(); openNote(a); }
                    }, true);
                    // Touching the model again finishes the note being written.
                    if (renderer && renderer.domElement) {
                        renderer.domElement.addEventListener('pointerdown', () => { if (note) closeNote(); }, true);
                    }
                    const create = createAnnotation;
                    createAnnotation = function(point3D, event) {
                        const result = create.apply(this, arguments);
                        if (event && window.arucoPhone()) openNote(annotations[annotations.length - 1]);
                        return result;
                    };
                    window.addEventListener('message', (event) => {
                        if (event.source !== window.parent) return;
                        const msg = event.data || {};
                        if (msg.type === 'ARUCO_STUDIO_KEYBOARD') {
                            keyboardInset = Math.max(0, Number(msg.inset) || 0);
                            place();
                        }
                    });
                })();
""",
)
# One tool panel at a time, on every screen size. The original let the lighting,
# crop, heal, refine and tool-settings panels open together in the same spot and
# let each button keep its own "active" class, so several buttons lit up at once.
PANEL_COORDINATOR = r"""            // --- TOOL PANELS: ONE AT A TIME (ArUco) ---
            // Lighting and refine are panels that leave the current tool alone; crop and
            // heal take over what a touch on the model does. Only that current tool is
            // filled blue; an open lighting/refine panel gets an outline (.panel-open).
            let arucoSwitchingPanels = false;
            // A phone: narrow in portrait, or short in landscape (the desktop frame is 780px tall).
            window.arucoPhone = function() { return window.innerWidth <= 560 || window.innerHeight <= 500; };
            function arucoModeButton() {
                if (window.healModeActive) return 't-heal';
                if (cropModeActive) return 't-crop';
                return 't-' + currentTool;
            }
            function arucoSyncToolStates() {
                const mode = arucoModeButton();
                document.querySelectorAll('.toolbar .tool-btn').forEach((b) => b.classList.toggle('active', b.id === mode));
                const lighting = document.getElementById('t-lighting');
                if (lighting) lighting.classList.toggle('panel-open', lightingPanelVisible);
                const refine = document.getElementById('t-refine');
                if (refine) refine.classList.toggle('panel-open', refinePanelVisible);
            }
            window.arucoTouchEdits = function() {
                return !!window.healModeActive || cropModeActive || currentTool !== 'view';
            };
            function arucoClosePanels(keep) {
                const wasSwitching = arucoSwitchingPanels;
                arucoSwitchingPanels = true;
                try {
                    if (keep !== 'lighting' && lightingPanelVisible) window.toggleLightingPanel();
                    if (keep !== 'refine' && refinePanelVisible) window.toggleRefinePanel();
                    if (keep !== 'crop' && cropModeActive) window.exitCropMode();
                    if (keep !== 'heal' && window.healModeActive) window.exitHealMode();
                    if (keep !== 'settings' && settingsPanelVisible) window.toggleSettingsPanel();
                } finally {
                    arucoSwitchingPanels = wasSwitching;
                }
            }
            // Closing lighting/refine brings back the settings of the tool still in use.
            function arucoRestoreToolSettings() {
                if (arucoSwitchingPanels || settingsPanelVisible || lightingPanelVisible || refinePanelVisible) return;
                if (currentTool !== 'view' && currentTool !== 'heal' && !cropModeActive && !window.healModeActive) {
                    window.toggleSettingsPanel();
                }
            }
            [['toggleLightingPanel', 'lighting', () => lightingPanelVisible],
             ['toggleRefinePanel', 'refine', () => refinePanelVisible]].forEach(([name, key, isOpen]) => {
                const toggle = window[name];
                window[name] = function() {
                    const opening = !isOpen();
                    if (opening) arucoClosePanels(key);
                    const result = toggle.apply(this, arguments);
                    if (!opening && !isOpen()) arucoRestoreToolSettings();
                    arucoSyncToolStates();
                    return result;
                };
            });
            [['toggleCropPanel', 'crop', () => cropModeActive],
             ['toggleHealPanel', 'heal', () => !!window.healModeActive],
             ['enterHealMode', 'heal', () => false]].forEach(([name, key, isOpen]) => {
                const toggle = window[name];
                window[name] = function() {
                    if (!isOpen() && arucoEditable()) {
                        arucoClosePanels(key);
                        if (currentTool !== 'view' && currentTool !== 'heal') window.selectTool('view');
                    }
                    const result = toggle.apply(this, arguments);
                    arucoSyncToolStates();
                    return result;
                };
            });
            const arucoPickTool = window.selectTool;
            window.selectTool = function(tool) {
                const other = lightingPanelVisible || refinePanelVisible;
                if (tool !== 'view' && tool !== 'heal' && other && arucoEditable()) {
                    arucoClosePanels('settings');
                    if (tool === currentTool) {
                        // Tapping the tool in use while another panel is open shows its settings.
                        if (!settingsPanelVisible) window.toggleSettingsPanel();
                        arucoSyncToolStates();
                        return;
                    }
                }
                const result = arucoPickTool.apply(this, arguments);
                arucoSyncToolStates();
                return result;
            };
            ['exitCropMode', 'exitHealMode', 'toggleSettingsPanel'].forEach((name) => {
                const run = window[name];
                window[name] = function() {
                    const result = run.apply(this, arguments);
                    arucoSyncToolStates();
                    return result;
                };
            });
"""
INIT_CALL = "            init();\n        </script>"
# The original fitted the model to the vertical field of view only; on a portrait
# frame the horizontal one is narrower and the model overflowed the sides.
FIT_PORTRAIT = (
    "const fovRad = (camera.fov * 0.5) * (Math.PI / 180);",
    "const fovRad = Math.min((camera.fov * 0.5) * (Math.PI / 180),"
    " Math.atan(Math.tan((camera.fov * 0.5) * (Math.PI / 180)) * camera.aspect));",
)


# Labels the original left in English.
ENGLISH_COPY = [
    (">Surgical Marker Color<", ">Màu nét đánh dấu<", 1),
    (">Line Width<", ">Độ dày nét<", 1),
    (">Eraser Size<", ">Cỡ tẩy<", 1),
    (">Opacity<", ">Độ đậm<", 1),
    (">Surface Offset<", ">Độ nổi trên da<", 1),
    (">Auto-Calc Area<", ">Tự tính diện tích<", 1),
    ('title="Hide Settings"', 'title="Đóng"', 1),
    (">Select a tool to start<", ">Chọn một công cụ để bắt đầu<", 1),
    ('"Starting new angle..."', '"Chọn điểm A để đo góc mới."', 1),
    ('"Point A set. Click Vertex B (Đỉnh góc)"', '"Đã chọn A. Chọn đỉnh góc B."', 1),
    ('"Vertex B set. Click Point C"', '"Đã chọn B. Chọn điểm C."', 1),
    ("'Expand tool panel' : 'Collapse tool panel'", "'Mở rộng bảng' : 'Thu gọn bảng'", 1),
    ("confirm('Clear all surgical markings and annotations?')", "confirm('Xóa tất cả nét vẽ, số đo và ghi chú?')", 2),
    ("alert('Error loading project: '", "alert('Không mở được dự án: '", 1),
]
# The original project loader wired note dragging to a function it never defined.
LEGACY_NOTE_DRAG = [
    (' onmousedown="startDragAnnotation(event, ${aData.id})"', ""),
    ("                                if(aData.id >= annotationCounter) {\n",
     "                                setupAnnotationDrag(annotation);\n"
     "                                if(aData.id >= annotationCounter) {\n"),
]


def apply_mobile(template: str) -> str:
    old, new = FRAME_HEIGHT
    if template.count(old) != 3:
        raise SystemExit(f"expected 3 canvas height reads, found {template.count(old)}")
    template = template.replace(old, new)
    template = replace_once(template, *FIT_PORTRAIT)
    template = replace_once(template, INIT_CALL, PANEL_COORDINATOR + INIT_CALL)
    for old, new, count in ENGLISH_COPY:
        if template.count(old) != count:
            raise SystemExit(f"expected {count} of {old!r}, found {template.count(old)}")
        template = template.replace(old, new)
    for old, new in LEGACY_NOTE_DRAG:
        template = replace_once(template, old, new)
    return replace_once(template, *MOBILE_START)


def original_source() -> str:
    return subprocess.run(
        ["git", "show", f"{SOURCE_COMMIT}:{SOURCE_PATH}"],
        check=True, capture_output=True, text=True,
    ).stdout


def extract_template(source: str) -> str:
    tree = ast.parse(source)
    func = next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "render_studio_viewer")
    joined = next(stmt.value for stmt in func.body
                  if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.JoinedStr)
                  and [ast.unparse(t) for t in stmt.targets] == ["html_code"])
    parts: list[str] = []
    for value in joined.values:
        if isinstance(value, ast.Constant):
            parts.append(value.value)
            continue
        name = FIELDS[ast.unparse(value.value)]
        if value.format_spec is not None:
            assert ast.unparse(value.format_spec) == "f'.4f'", ast.unparse(value.format_spec)
            name += "_4F"
        parts.append(f"__ARUCO_{name}__")
    return "".join(parts)


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"expected exactly one occurrence, found {count}: {old[:80]!r}")
    return text.replace(old, new)


def apply_canvas_copy(template: str) -> str:
    start = template.index("<body>") + len("<body>")
    end = template.index("<script>", start)
    markup = template[start:end]
    # Retain the crop axis colors. The other pictographs repeat nearby text.
    markup = re.sub(r"(?![🔴🟢🔵])[\U0001f300-\U0001faff\u2600-\u2712\u2719-\u27bf]\ufe0f?[ \t]?", "", markup)
    for pattern, replacement in (
        (r"        <!-- TOP FULLSCREEN TOGGLE BUTTON -->.*?</button>\n", ""),
        (r'                <button [^>]*id="nav-btn-lighting"[^>]*>.*?</button>\n', ""),
        (r"""<button type="button" class="rotate-btn" onclick="setView\('front'\)"[^>]*>.*?</button>""", "<div></div>"),
        (r"            <!-- Quick Instructions -->\s*<div[^>]*>\s*<b>Chuẩn Photoshop.*?</div>\n", ""),
        (r"            <!-- Quick Instructions -->\s*<div[^>]*>\s*<b>Mục đích lâm sàng.*?</div>\n", ""),
    ):
        markup, count = re.subn(pattern, replacement, markup, flags=re.DOTALL)
        if count != 1:
            raise SystemExit(f"expected exactly one canvas control or hint, found {count}: {pattern}")

    # Keep the toolbar icons and names. Short tooltips distinguish similar tools.
    for identifier, label, title in (
        ("view", "Góc nhìn", "Xoay góc nhìn"),
        ("lighting", "Ánh sáng", "Chỉnh ánh sáng và màu da"),
        ("crop", "Cắt gọt", "Cắt mô hình theo khung"),
        ("heal", "Vá da", "Vá bề mặt da"),
        ("refine", "Làm mịn", "Làm mịn và tăng mật độ lưới"),
        ("fullscreen", "Toàn màn hình", "Toàn màn hình"),
        ("brush", "Cọ vẽ", "Vẽ trên mô hình"),
        ("eraser", "Tẩy xóa", "Tẩy nét vẽ"),
        ("line", "Vẽ đường", "Vẽ đường trên bề mặt"),
        ("annotation", "Ghi chú", "Thêm ghi chú"),
        ("direct-distance", "Đo thẳng", "Đo khoảng cách thẳng giữa hai điểm"),
        ("distance", "Theo da", "Đo khoảng cách dọc bề mặt da"),
        ("angle", "Đo góc", "Đo góc giữa ba điểm"),
        ("undo", "Hoàn tác", "Hoàn tác thao tác vừa làm"),
        ("clear", "Xóa hết", "Xóa tất cả đánh dấu"),
    ):
        pattern = rf'(id="t-{identifier}" [^>]*title=")[^"]*(">\s*<i )([^<]+</i>\s*<span class="tool-label">)[^<]+'
        markup, count = re.subn(pattern, rf'\g<1>{title}\g<2>aria-hidden="true" \g<3>{label}', markup)
        if count != 1:
            raise SystemExit(f"expected exactly one toolbar button, found {count}: t-{identifier}")

    for old, new in (
        (">ĐIỀU HƯỚNG</span>", ">Điều hướng</span>"),
        (">TRÊN</button>", ">Trên</button>"),
        (">TRÁI</button>", ">Trái</button>"),
        (">CHÍNH</button>", ">Trước</button>"),
        (">PHẢI</button>", ">Phải</button>"),
        (">DƯỚI</button>", ">Dưới</button>"),
        (" Lật Dọc</button>", " Lật dọc</button>"),
        ("ÁNH SÁNG & TINH CHỈNH MÀU SẮC 3D", "Ánh sáng và màu da"),
        ("CẮT GỌT 3 CHIỀU THỦ CÔNG", "Cắt gọt"),
        ("HEALING BRUSH 3D", "Vá da"),
        ("SIÊU MỊN & TĂNG MẬT ĐỘ LƯỚI", "Làm mịn lưới"),
        ("TOOL SETTINGS", "Cài đặt công cụ"),
        ("Chọn Chế Độ Chữa Lành:", "Chế độ vá"),
        ("Spot Healing\n", "Vá điểm\n"),
        ("Healing Brush\n", "Vá từ mẫu\n"),
        ("Độ Sáng (Brightness)", "Độ sáng"),
        ("Độ Tương Phản (Contrast)", "Độ tương phản"),
        ("Độ Bóng Da (Glossiness)", "Độ bóng da"),
        ("Độ Mịn Bề Mặt (Smooth)", "Làm mịn bề mặt"),
        ("Nhiệt Độ / Tông Màu Ánh Sáng", "Tông ánh sáng"),
        ("Chế Độ Hiển Thị Mô Hình", "Hiển thị mô hình"),
        ("Độ Bão Hòa (Saturation)", "Độ bão hòa"),
        ("Phơi Sáng Da (Exposure)", "Phơi sáng da"),
        ("Tương Phản Vân Da (Contrast)", "Tương phản vân da"),
        ("Độ Ấm Da (Warmth)", "Độ ấm của da"),
        ("Sắc Hồng (Tint / Rosy)", "Sắc hồng"),
        (">0 (Lì/Matte)</span>", ">0</span>"),
        (">Screenshot</span>", ">Chụp ảnh</span>"),
        (">Export PDF</span>", ">Xuất PDF</span>"),
        (">Save Project</span>", ">Lưu dự án</span>"),
        ('title="Copy Screenshot to Clipboard"', 'title="Chụp ảnh và sao chép vào bộ nhớ tạm"'),
        ('title="Export PDF Report"', 'title="Xuất báo cáo PDF"'),
        ('title="Save Project & Đồng Nhất Tất Cả Các Tab"', 'title="Lưu dự án"'),
    ):
        markup = replace_once(markup, old, new)
    markup = re.sub(
        r'<i class="material-icons"[^>]*>[^<]+</i> (?=(?:Cắt gọt|Vá da|Làm mịn lưới)\s+</span>)',
        "",
        markup,
    )

    template = template[:start] + markup + template[end:]
    template = replace_once(template, "const icon1 = document.getElementById('fullscreen-icon');",
                            "const icon = document.getElementById('fullscreen-icon');")
    begin = template.index("                    const icon2 = document.getElementById('top-fullscreen-icon');")
    finish = template.index("                    setTimeout(() => {", begin)
    template = template[:begin] + """                    const button = document.getElementById('t-fullscreen');
                    icon.innerText = isFS ? 'fullscreen_exit' : 'fullscreen';
                    button.classList.toggle('fs-active', isFS);
                    button.title = isFS ? 'Thoát toàn màn hình' : 'Toàn màn hình';
                    button.querySelector('.tool-label').textContent = button.title;
""" + template[finish:]
    for note_id in ("${annotId}", "${aData.id}"):
        template = replace_once(template, f"Note #{note_id}", "Ghi chú")
    template = replace_once(template, 's === 0 ? "0 (Lì/Matte)" : s.toFixed(0)', "s.toFixed(0)")
    for old, new in (
        ('"SURFACE BRUSH"', '"Cọ vẽ"'),
        ('"Draw closed loop for area measurement"', '"Vẽ vùng kín để đo diện tích."'),
        ('"ERASER TOOL"', '"Tẩy xóa"'),
        ('"Click and drag to erase"', '"Kéo trên nét vẽ để xóa."'),
        ('"SURGICAL MARKING LINE"', '"Vẽ đường"'),
        ('"Click two points to draw line"', '"Chọn hai điểm để vẽ đường."'),
        ('"ANNOTATION TOOL"', '"Ghi chú"'),
        ('"Click to place numbered marker"', '"Chọn vị trí đặt ghi chú."'),
        ('"THƯỚC ĐO THẲNG NGẮN NHẤT 3D"', '"Đo thẳng"'),
        ('"Click 2 điểm: Đo khoảng cách ngắn nhất (đoạn thẳng không gian 3D)"', '"Chọn hai điểm để đo khoảng cách thẳng."'),
        ('"THƯỚC ĐO ÔM SÁT BỀ MẶT"', '"Đo theo da"'),
        ('"Click 2 điểm: Đoạn đường uốn lượn ôm sát bề mặt da 3D"', '"Chọn hai điểm để đo dọc bề mặt da."'),
        ('"ANGLE MEASUREMENT"', '"Đo góc"'),
        ('"Click: A (green) → B (red vertex) → C (blue)"', '"Chọn A, đỉnh B rồi C."'),
    ):
        template = replace_once(template, old, new).replace(f"{new}; \n", f"{new};\n")
    return template.replace('placeholder="Enter note..."', 'aria-label="Nội dung ghi chú" placeholder="Nhập ghi chú…"')


def patch(template: str) -> str:
    for tag, name in VENDOR_TAGS.items():
        template = replace_once(template, tag, f"<!--aruco-vendor:{name}-->")
    start = template.index(SYNC_START)
    end = template.index(SYNC_END, start)
    template = template[:start] + SYNC_BRIDGE + template[end:]
    for old, new in PATCHES:
        template = replace_once(template, old, new)
    template = apply_mobile(template)
    template = apply_theme(template)
    template = apply_canvas_copy(template)
    # The only network reference left is the Google Fonts stylesheet the app shell
    # itself loads (DESIGN.md typography); offline, the system font stack applies.
    rest = template.replace(FONT_LINKS, "")
    leftovers = [marker for marker in ("http://", "https://", "<script src", "sync_project")
                 if marker in rest]
    if leftovers:
        raise SystemExit(f"unpatched external references remain: {leftovers}")
    return template


def main() -> None:
    template = patch(extract_template(original_source()))
    OUTPUT.write_text(template, encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(template)} chars)")


if __name__ == "__main__":
    main()
