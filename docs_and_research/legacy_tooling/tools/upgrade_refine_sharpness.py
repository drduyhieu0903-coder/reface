import os, sys, py_compile

sys.stdout.reconfigure(encoding='utf-8')

def patch_app_3d(edition, is_english=False):
    filepath = os.path.join(r'd:\Desktop\ar uco', edition, 'app_3d.py')
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Upgrade max_dim in make_web_safe_b64 and process_file_high_quality
    content = content.replace('max_dim=1536', 'max_dim=2048')
    content = content.replace('> 1536:', '> 2048:')
    content = content.replace('1536.0 /', '2048.0 /')
    content = content.replace('max 1536px', 'max 2048px Ultra-HD')
    print(f"[{edition}] Upgraded max_dim to 2048 in app_3d.py.")

    # 2. Add Anisotropic Filtering and Mipmaps to initial texture loading
    old_tex_setup = '''                            tex.encoding = THREE.sRGBEncoding;
                            tex.wrapS = THREE.ClampToEdgeWrapping;
                            tex.wrapT = THREE.ClampToEdgeWrapping;
                            tex.needsUpdate = true;'''

    new_tex_setup = '''                            tex.encoding = THREE.sRGBEncoding;
                            tex.wrapS = THREE.ClampToEdgeWrapping;
                            tex.wrapT = THREE.ClampToEdgeWrapping;
                            if (typeof renderer !== 'undefined' && renderer && renderer.capabilities) {
                                tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
                            }
                            tex.minFilter = THREE.LinearMipmapLinearFilter;
                            tex.magFilter = THREE.LinearFilter;
                            tex.generateMipmaps = true;
                            tex.needsUpdate = true;'''

    # Handle single/double curly braces in template
    if old_tex_setup in content:
        content = content.replace(old_tex_setup, new_tex_setup)
        print(f"[{edition}] Added Anisotropic Filtering to loadedFaceTexture.")

    old_ctex_setup = '''                                    cTex.encoding = THREE.sRGBEncoding;
                                    cTex.wrapS = THREE.ClampToEdgeWrapping;
                                    cTex.wrapT = THREE.ClampToEdgeWrapping;'''

    new_ctex_setup = '''                                    cTex.encoding = THREE.sRGBEncoding;
                                    cTex.wrapS = THREE.ClampToEdgeWrapping;
                                    cTex.wrapT = THREE.ClampToEdgeWrapping;
                                    if (typeof renderer !== 'undefined' && renderer && renderer.capabilities) {
                                        cTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
                                    }
                                    cTex.minFilter = THREE.LinearMipmapLinearFilter;
                                    cTex.magFilter = THREE.LinearFilter;
                                    cTex.generateMipmaps = true;'''

    if old_ctex_setup in content:
        content = content.replace(old_ctex_setup, new_ctex_setup)
        print(f"[{edition}] Added Anisotropic Filtering to cTex.")

    # 3. Add HD Texture Clarity & Sharpness Boost section into refine-panel HTML
    if is_english:
        sharpness_html = '''            <!-- HD Texture Super-Resolution & Clarity Boost -->
            <div style="background: rgba(14, 165, 233, 0.12); border-radius: 8px; padding: 8px 10px; border: 1px solid rgba(56, 189, 248, 0.35); display: flex; flex-direction: column; gap: 6px; margin-top: 2px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size: 11px; font-weight:700; color: #38bdf8; display:flex; align-items:center; gap:4px;">
                        <i class="material-icons" style="font-size:15px; color:#38bdf8;">shutter_speed</i> 🔍 HD Texture Clarity & Sharpness
                    </span>
                    <label class="switch" style="transform: scale(0.85); margin:0;">
                        <input type="checkbox" id="refine-auto-sharpen" checked onchange="toggleRefineAutoSharpen()">
                        <span class="toggle-slider"></span>
                    </label>
                </div>
                <div style="font-size: 10px; color: #cbd5e1; line-height: 1.35;">
                    💡 <b>Unsharp Masking & Micro-contrast</b>: Automatically clarifies eyes, pupils, lips, philtrum and skin pores alongside mesh subdivision.
                </div>
                <!-- Sharpness Slider -->
                <div class="setting-row" style="margin: 0; padding: 2px 0;">
                    <span class="setting-label" style="font-size: 10.5px; color:#e0f2fe;">Clarity Boost:</span>
                    <input type="range" id="refine-sharpness-val" class="slider" min="10" max="100" step="5" value="65" oninput="updateRefineSharpnessDisplay(this.value)">
                    <span class="value-display" id="disp-refine-sharpness" style="min-width: 32px; font-size: 10.5px;">65%</span>
                </div>
                <!-- Instant Sharpen Button -->
                <button type="button" onclick="executeInstantTextureSharpen()" style="width:100%; background:rgba(56, 189, 248, 0.2); border:1px solid #38bdf8; color:#e0f2fe; border-radius:6px; padding:5px 8px; font-size:10.5px; font-weight:600; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:4px; transition:0.2s;" title="Instantly sharpen texture clarity without re-subdividing mesh polygons">
                    <i class="material-icons" style="font-size:14px; color:#38bdf8;">auto_fix_high</i> ⚡ Instant Texture Clarity Boost
                </button>
            </div>'''
    else:
        sharpness_html = '''            <!-- HD Texture Super-Resolution & Clarity Boost -->
            <div style="background: rgba(14, 165, 233, 0.12); border-radius: 8px; padding: 8px 10px; border: 1px solid rgba(56, 189, 248, 0.35); display: flex; flex-direction: column; gap: 6px; margin-top: 2px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size: 11px; font-weight:700; color: #38bdf8; display:flex; align-items:center; gap:4px;">
                        <i class="material-icons" style="font-size:15px; color:#38bdf8;">shutter_speed</i> 🔍 Làm Nét Vân Da & Vi Cấu Trúc
                    </span>
                    <label class="switch" style="transform: scale(0.85); margin:0;">
                        <input type="checkbox" id="refine-auto-sharpen" checked onchange="toggleRefineAutoSharpen()">
                        <span class="toggle-slider"></span>
                    </label>
                </div>
                <div style="font-size: 10px; color: #cbd5e1; line-height: 1.35;">
                    💡 <b>Tự động khử mờ / Unsharp Masking</b>: Tăng cường độ nét vi cấu trúc mắt, mũi, môi và lỗ chân lông khi chia lưới tam giác.
                </div>
                <!-- Sharpness Slider -->
                <div class="setting-row" style="margin: 0; padding: 2px 0;">
                    <span class="setting-label" style="font-size: 10.5px; color:#e0f2fe;">Độ Nét (Sharpness):</span>
                    <input type="range" id="refine-sharpness-val" class="slider" min="10" max="100" step="5" value="65" oninput="updateRefineSharpnessDisplay(this.value)">
                    <span class="value-display" id="disp-refine-sharpness" style="min-width: 32px; font-size: 10.5px;">65%</span>
                </div>
                <!-- Instant Sharpen Button -->
                <button type="button" onclick="executeInstantTextureSharpen()" style="width:100%; background:rgba(56, 189, 248, 0.2); border:1px solid #38bdf8; color:#e0f2fe; border-radius:6px; padding:5px 8px; font-size:10.5px; font-weight:600; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:4px; transition:0.2s;" title="Làm nét ảnh texture ngay lập tức mà không cần chia lại lưới tam giác">
                    <i class="material-icons" style="font-size:14px; color:#38bdf8;">auto_fix_high</i> ⚡ Nâng Nét Ảnh Ngay Lập Tức
                </button>
            </div>'''

    target_above_actions = '<!-- Action Buttons -->'
    if 'id="refine-sharpness-val"' not in content and target_above_actions in content:
        # insert right before Action Buttons
        content = content.replace(target_above_actions, sharpness_html + '\n            ' + target_above_actions, 1)
        print(f"[{edition}] Added HD Texture Clarity UI into refine-panel.")

    # 4. Add JavaScript functions for Texture Sharpening
    if is_english:
        toast_success = '🔍 <b>Texture clarity boosted successfully!</b> (+ " + Math.round(factor * 100) + "% Micro-Clarity Boost).'
        status_suffix = ' + 🔍 HD Texture Sharpness (" + Math.round(factor * 100) + "% Clarity Boost)'
    else:
        toast_success = '🔍 <b>Đã tăng độ nét vân da thành công!</b> (+ " + Math.round(factor * 100) + "% Micro-Clarity Boost).'
        status_suffix = ' + 🔍 Vân da HD siêu nét (" + Math.round(factor * 100) + "% Clarity Boost)'

    js_sharpen_funcs = f'''
            // --- HD TEXTURE CLARITY & SHARPNESS BOOST ---
            window.updateRefineSharpnessDisplay = function(val) {{
                const disp = document.getElementById('disp-refine-sharpness');
                if (disp) disp.innerText = val + '%';
            }};

            window.toggleRefineAutoSharpen = function() {{
                const chk = document.getElementById('refine-auto-sharpen');
                const sRow = document.getElementById('refine-sharpness-val');
                if (sRow) sRow.disabled = !(chk && chk.checked);
            }};

            window.applyTextureClarityAndSharpness = function(strengthFactor = 0.65) {{
                if (typeof window.ensureHealCanvas === 'function') {{
                    window.ensureHealCanvas();
                }}
                if (!window.healCanvas || !window.healCtx) return false;

                const canvas = window.healCanvas;
                const ctx = window.healCtx;
                const w = canvas.width;
                const h = canvas.height;

                // Fast 3x3 Laplacian edge-enhancement convolution
                const imgData = ctx.getImageData(0, 0, w, h);
                const src = imgData.data;
                const dstImgData = ctx.createImageData(w, h);
                const dst = dstImgData.data;

                // Normalize strength (0.1 to 1.0) -> weight k (0.08 to 0.42)
                const k = Math.min(0.42, Math.max(0.08, strengthFactor * 0.35));
                const center = 1.0 + 4.0 * k;
                const rowBytes = w * 4;

                // Copy first row
                for (let i = 0; i < rowBytes; i++) dst[i] = src[i];

                for (let y = 1; y < h - 1; y++) {{
                    const rowOffset = y * rowBytes;
                    const upOffset = (y - 1) * rowBytes;
                    const downOffset = (y + 1) * rowBytes;

                    dst[rowOffset] = src[rowOffset];
                    dst[rowOffset + 1] = src[rowOffset + 1];
                    dst[rowOffset + 2] = src[rowOffset + 2];
                    dst[rowOffset + 3] = src[rowOffset + 3];

                    for (let x = 1; x < w - 1; x++) {{
                        const idx = rowOffset + (x << 2);
                        const lIdx = idx - 4;
                        const rIdx = idx + 4;
                        const uIdx = upOffset + (x << 2);
                        const dIdx = downOffset + (x << 2);

                        for (let c = 0; c < 3; c++) {{
                            const val = center * src[idx + c] - k * (src[lIdx + c] + src[rIdx + c] + src[uIdx + c] + src[dIdx + c]);
                            dst[idx + c] = val < 0 ? 0 : (val > 255 ? 255 : (val | 0));
                        }}
                        dst[idx + 3] = src[idx + 3];
                    }}

                    const lastIdx = rowOffset + ((w - 1) << 2);
                    dst[lastIdx] = src[lastIdx];
                    dst[lastIdx + 1] = src[lastIdx + 1];
                    dst[lastIdx + 2] = src[lastIdx + 2];
                    dst[lastIdx + 3] = src[lastIdx + 3];
                }}

                // Copy last row
                const lastRowOffset = (h - 1) * rowBytes;
                for (let i = 0; i < rowBytes; i++) dst[lastRowOffset + i] = src[lastRowOffset + i];

                ctx.putImageData(dstImgData, 0, 0);

                if (window.rawBaseTextureCanvas) {{
                    window.rawBaseTextureCanvas.getContext('2d').drawImage(canvas, 0, 0);
                }}

                const maxAniso = (typeof renderer !== 'undefined' && renderer && renderer.capabilities) ? renderer.capabilities.getMaxAnisotropy() : 16;
                const activeTex = window.loadedFaceTexture || loadedFaceTexture;
                if (activeTex) {{
                    activeTex.anisotropy = maxAniso;
                    activeTex.minFilter = THREE.LinearMipmapLinearFilter;
                    activeTex.magFilter = THREE.LinearFilter;
                    activeTex.generateMipmaps = true;
                    activeTex.needsUpdate = true;
                }}

                const tm = getTargetMesh();
                if (tm && tm.material) {{
                    if (tm.material.map) {{
                        tm.material.map.anisotropy = maxAniso;
                        tm.material.map.minFilter = THREE.LinearMipmapLinearFilter;
                        tm.material.map.magFilter = THREE.LinearFilter;
                        tm.material.map.generateMipmaps = true;
                        tm.material.map.needsUpdate = true;
                    }}
                    tm.material.needsUpdate = true;
                }}

                window.textureModified = true;
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
                return true;
            }};

            window.executeInstantTextureSharpen = function() {{
                const sInput = document.getElementById('refine-sharpness-val');
                const factor = sInput ? (parseFloat(sInput.value) / 100.0) : 0.65;
                const ok = window.applyTextureClarityAndSharpness(factor);
                const msg = document.getElementById('refine-status-msg');
                if (msg) {{
                    msg.style.display = 'block';
                    if (ok) {{
                        msg.innerHTML = "{toast_success}";
                    }}
                }}
            }};
'''

    if 'window.applyTextureClarityAndSharpness' not in content:
        insert_marker = 'window.setRefineLevel = function'
        if insert_marker in content:
            content = content.replace(insert_marker, js_sharpen_funcs + '\n            ' + insert_marker, 1)
            print(f"[{edition}] Added JS sharpen functions.")

    # 5. Hook into executeMeshRefine so it automatically sharpens texture alongside mesh subdivision
    hook_target = 'window.updateRefineStats();'
    hook_code = f'''window.updateRefineStats();

                        // HD Texture Clarity and Sharpness Boost on Refine:
                        const autoSharpenChk = document.getElementById('refine-auto-sharpen');
                        const shouldSharpen = autoSharpenChk ? autoSharpenChk.checked : true;
                        let sharpenNote = "";
                        if (shouldSharpen) {{
                            const sInput = document.getElementById('refine-sharpness-val');
                            const factor = sInput ? (parseFloat(sInput.value) / 100.0) : 0.65;
                            if (factor > 0.05 && typeof window.applyTextureClarityAndSharpness === 'function') {{
                                window.applyTextureClarityAndSharpness(factor);
                                sharpenNote = "{status_suffix}";
                            }}
                        }}'''

    if 'refine-auto-sharpen' not in content.split('window.executeMeshRefine')[1][:4000]:
        if hook_target in content:
            content = content.replace(hook_target, hook_code, 1)
            print(f"[{edition}] Hooked HD texture sharpening into executeMeshRefine.")

        # update status message text to append sharpenNote
        old_msg_end = 'Polygonal faceting eliminated.";'
        new_msg_end = 'Polygonal faceting eliminated." + sharpenNote;'
        if old_msg_end in content:
            content = content.replace(old_msg_end, new_msg_end)

        old_msg_end_vn = 'Triệt tiêu hoàn toàn đa giác thô.";'
        new_msg_end_vn = 'Triệt tiêu hoàn toàn đa giác thô." + sharpenNote;'
        if old_msg_end_vn in content:
            content = content.replace(old_msg_end_vn, new_msg_end_vn)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

    py_compile.compile(filepath, doraise=True)
    print(f"[{edition}] SUCESSFULLY compiled app_3d.py!\n")

def patch_app_py(edition):
    filepath = os.path.join(r'd:\Desktop\ar uco', edition, 'app.py')
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Upgrade max_dim from 1536 to 2048 in app.py
    content = content.replace('max_dim=1536', 'max_dim=2048')

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

    py_compile.compile(filepath, doraise=True)
    print(f"[{edition}] SUCESSFULLY upgraded max_dim to 2048 and compiled app.py!\n")

if __name__ == '__main__':
    print("--- Patching app_3d.py ---")
    patch_app_3d('aruco_face_3d_en', is_english=True)
    patch_app_3d('aruco_face_3d_cpu', is_english=False)
    patch_app_3d('aruco_face_3d_gpu', is_english=False)

    print("--- Patching app.py ---")
    patch_app_py('aruco_face_3d_en')
    patch_app_py('aruco_face_3d_cpu')
    patch_app_py('aruco_face_3d_gpu')
