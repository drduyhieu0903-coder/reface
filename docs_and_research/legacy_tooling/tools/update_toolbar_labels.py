# -*- coding: utf-8 -*-
"""
Update script for adding clear text labels to the 3D Studio toolbar,
improving toolbar CSS layout, and fixing unicode glyphs on navigation buttons.
"""

import sys
import re
import py_compile
from pathlib import Path

# --- CSS Definitions ---
NEW_TOOLBAR_CSS = """            /* EXECUTIVE SURGICAL 3D TOOLBAR */
            .toolbar {{
                position: absolute; top: 14px; left: 12px;
                background: linear-gradient(135deg, rgba(28, 25, 23, 0.95), rgba(41, 37, 36, 0.95));
                backdrop-filter: blur(15px);
                border-radius: 12px;
                padding: 6px 4px;
                border: 1.5px solid rgba(140, 21, 21, 0.4);
                display: flex; flex-direction: column; gap: 4px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.5);
                width: 58px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                overflow-x: hidden;
                scrollbar-width: thin;
                scrollbar-color: rgba(255, 255, 255, 0.25) transparent;
                z-index: 100;
                touch-action: pan-y;
                box-sizing: border-box;
            }}
            .toolbar::-webkit-scrollbar {{
                width: 4px;
            }}
            .toolbar::-webkit-scrollbar-track {{
                background: transparent;
            }}
            .toolbar::-webkit-scrollbar-thumb {{
                background: rgba(255, 255, 255, 0.25);
                border-radius: 4px;
            }}
            .toolbar::-webkit-scrollbar-thumb:hover {{
                background: rgba(255, 255, 255, 0.45);
            }}
            
            .tool-btn {{
                width: 50px; height: 44px;
                min-width: 50px; min-height: 44px;
                border-radius: 8px; border: none;
                background: rgba(255,255,255,0.08); 
                color: #f5f5f4;
                cursor: pointer; 
                transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
                display: flex; flex-direction: column; align-items: center; justify-content: center;
                gap: 2px;
                padding: 3px 1px;
                touch-action: none;
                flex-shrink: 0;
                box-sizing: border-box;
            }}
            .tool-btn:hover {{ 
                background: rgba(140, 21, 21, 0.4); 
                transform: translateY(-1px);
                box-shadow: 0 3px 10px rgba(140, 21, 21, 0.4);
            }}
            .tool-btn:hover .tool-label {{
                color: #ffffff;
            }}
            .tool-btn.active {{ 
                background: linear-gradient(135deg, #8C1515, #B1040E);
                box-shadow: 0 3px 14px rgba(140, 21, 21, 0.7);
                transform: scale(1.04);
            }}
            .tool-btn.active .tool-label {{
                color: #ffffff;
                text-shadow: 0 1px 2px rgba(0,0,0,0.5);
            }}
            .tool-btn.fs-active {{
                background: linear-gradient(135deg, #0284c7, #0369a1) !important;
                box-shadow: 0 3px 14px rgba(2, 132, 199, 0.6) !important;
                border: 1px solid #38bdf8 !important;
            }}
            .tool-btn i {{
                font-size: 18px;
                line-height: 18px;
                pointer-events: none;
            }}
            .tool-label {{
                font-size: 8.5px;
                font-weight: 600;
                line-height: 1;
                letter-spacing: 0.1px;
                text-align: center;
                pointer-events: none;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                max-width: 48px;
                color: #cbd5e1;
            }}
            
            .divider {{ height: 1px; background: rgba(255,255,255,0.15); margin: 2px 2px; border-radius: 1px; flex-shrink: 0; }}"""

# --- HTML Toolbars ---
TOOLBAR_HTML_EN = """<!-- TOOLBAR -->
        <div class="toolbar">
            <button class="tool-btn active" id="t-view" onclick="selectTool('view')" title="Rotate View">
                <i class="material-icons">3d_rotation</i>
                <span class="tool-label">View</span>
            </button>
            <button class="tool-btn" id="t-lighting" onclick="toggleLightingPanel()" title="3D Lighting, Contrast & Skin Smoothness Studio">
                <i class="material-icons">tune</i>
                <span class="tool-label">Light</span>
            </button>
            <button class="tool-btn" id="t-crop" onclick="toggleCropPanel()" title="✂️ 3D Model Cropping & Anatomical Rim Cleanup (Crop & Rim Cleanup)">
                <i class="material-icons">crop</i>
                <span class="tool-label">Crop</span>
            </button>
            <button class="tool-btn" id="t-heal" onclick="toggleHealPanel()" title="🩹 3D Surface Healing, Spot Inpainting & Welding Brush">
                <i class="material-icons">healing</i>
                <span class="tool-label">Heal</span>
            </button>
            <button class="tool-btn" id="t-fullscreen" onclick="toggleFullScreen()" title="⛶ Fullscreen Studio Mode (Full Screen / ESC)">
                <i class="material-icons" id="fullscreen-icon">fullscreen</i>
                <span class="tool-label">Full</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-brush" onclick="selectTool('brush')" title="Surface Brush">
                <i class="material-icons">brush</i>
                <span class="tool-label">Brush</span>
            </button>
            <button class="tool-btn" id="t-eraser" onclick="selectTool('eraser')" title="Eraser">
                <i class="material-icons">auto_fix_high</i>
                <span class="tool-label">Erase</span>
            </button>
            <button class="tool-btn" id="t-line" onclick="selectTool('line')" title="Measurement Line">
                <i class="material-icons">timeline</i>
                <span class="tool-label">Line</span>
            </button>
            <button class="tool-btn" id="t-annotation" onclick="selectTool('annotation')" title="Annotation">
                <i class="material-icons">pin_drop</i>
                <span class="tool-label">Note</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-direct-distance" onclick="selectTool('direct-distance')" title="Direct 3D Euclidean Distance (Shortest straight-line distance between 2 points)">
                <i class="material-icons">straighten</i>
                <span class="tool-label">Direct</span>
            </button>
            <button class="tool-btn" id="t-distance" onclick="selectTool('distance')" title="Skin Surface Contour Ruler (True 3D surface geodesic distance)">
                <i class="material-icons">gesture</i>
                <span class="tool-label">Contour</span>
            </button>
            <button class="tool-btn" id="t-angle" onclick="selectTool('angle')" title="Angle Measurement Tool">
                <i class="material-icons">architecture</i>
                <span class="tool-label">Angle</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-undo" onclick="undo()" title="Undo">
                <i class="material-icons">undo</i>
                <span class="tool-label">Undo</span>
            </button>
            <button class="tool-btn" id="t-clear" onclick="clearAll()" title="Clear All">
                <i class="material-icons">delete_outline</i>
                <span class="tool-label">Clear</span>
            </button>
        </div>"""

TOOLBAR_HTML_VN = """<!-- TOOLBAR -->
        <div class="toolbar">
            <button class="tool-btn active" id="t-view" onclick="selectTool('view')" title="Góc nhìn 3D (Rotate View)">
                <i class="material-icons">3d_rotation</i>
                <span class="tool-label">Góc nhìn</span>
            </button>
            <button class="tool-btn" id="t-lighting" onclick="toggleLightingPanel()" title="Hiệu Chỉnh Ánh Sáng, Tương Phản & Độ Mịn Da">
                <i class="material-icons">tune</i>
                <span class="tool-label">Ánh sáng</span>
            </button>
            <button class="tool-btn" id="t-crop" onclick="toggleCropPanel()" title="✂️ Cắt Gọt Mô Hình 3D & Xóa Rìa Giải Phẫu (Crop & Rim Cleanup)">
                <i class="material-icons">crop</i>
                <span class="tool-label">Cắt gọt</span>
            </button>
            <button class="tool-btn" id="t-heal" onclick="toggleHealPanel()" title="🩹 Cọ Vá Hàn, Xóa Tem & Làm Mờ Bề Mặt 3D (Direct 3D Surface Healing & Welding Brush)">
                <i class="material-icons">healing</i>
                <span class="tool-label">Vá da</span>
            </button>
            <button class="tool-btn" id="t-fullscreen" onclick="toggleFullScreen()" title="⛶ Phóng Toàn Màn Hình (Full Screen / ESC)">
                <i class="material-icons" id="fullscreen-icon">fullscreen</i>
                <span class="tool-label">Toàn màn</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-brush" onclick="selectTool('brush')" title="Bút cọ bề mặt (Surface Brush)">
                <i class="material-icons">brush</i>
                <span class="tool-label">Cọ vẽ</span>
            </button>
            <button class="tool-btn" id="t-eraser" onclick="selectTool('eraser')" title="Tẩy xóa chi tiết thừa (Eraser)">
                <i class="material-icons">auto_fix_high</i>
                <span class="tool-label">Tẩy xóa</span>
            </button>
            <button class="tool-btn" id="t-line" onclick="selectTool('line')" title="Đường đo thẳng (Measurement Line)">
                <i class="material-icons">timeline</i>
                <span class="tool-label">Đo thẳng</span>
            </button>
            <button class="tool-btn" id="t-annotation" onclick="selectTool('annotation')" title="Ghi chú lâm sàng (Clinical Annotation)">
                <i class="material-icons">pin_drop</i>
                <span class="tool-label">Ghi chú</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-direct-distance" onclick="selectTool('direct-distance')" title="Thước đo thẳng ngắn nhất 3D (Khoảng cách đường thẳng trực tiếp giữa 2 điểm)">
                <i class="material-icons">straighten</i>
                <span class="tool-label">Thẳng</span>
            </button>
            <button class="tool-btn" id="t-distance" onclick="selectTool('distance')" title="Thước đo ôm sát bề mặt da (Khoảng cách uốn lượn ôm sát bề mặt 3D)">
                <i class="material-icons">gesture</i>
                <span class="tool-label">Ôm da</span>
            </button>
            <button class="tool-btn" id="t-angle" onclick="selectTool('angle')" title="Đo góc (Angle Measurement)">
                <i class="material-icons">architecture</i>
                <span class="tool-label">Đo góc</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-undo" onclick="undo()" title="Hoàn tác (Undo)">
                <i class="material-icons">undo</i>
                <span class="tool-label">Hoàn tác</span>
            </button>
            <button class="tool-btn" id="t-clear" onclick="clearAll()" title="Xóa tất cả đo đạc (Clear All)">
                <i class="material-icons">delete_outline</i>
                <span class="tool-label">Xóa hết</span>
            </button>
        </div>"""

# --- Navigation Flip & Rotate Buttons ---
NAV_BTNS_EN = """                <div style="display: flex; gap: 4px; justify-content: space-between;">
                    <button class="nav-btn" style="flex: 1; font-size: 10px; padding: 6px 2px; line-height: 1.2; display: flex; align-items: center; justify-content: center; gap: 3px;" onclick="flipModel('vertical')" title="Flip vertically 180° if model is inverted"><i class="material-icons" style="font-size: 13px;">swap_vert</i> Flip Vertical</button>
                    <button class="nav-btn" style="flex: 1; font-size: 10px; padding: 6px 2px; line-height: 1.2; display: flex; align-items: center; justify-content: center; gap: 3px;" onclick="flipModel('horizontal')" title="Rotate front/back 180°"><i class="material-icons" style="font-size: 13px;">sync</i> Rotate 180°</button>
                </div>"""

NAV_BTNS_VN = """                <div style="display: flex; gap: 4px; justify-content: space-between;">
                    <button class="nav-btn" style="flex: 1; font-size: 10px; padding: 6px 2px; line-height: 1.2; display: flex; align-items: center; justify-content: center; gap: 3px;" onclick="flipModel('vertical')" title="Lật đứng 180° nếu khuôn mặt bị ngược đầu"><i class="material-icons" style="font-size: 13px;">swap_vert</i> Lật Đứng</button>
                    <button class="nav-btn" style="flex: 1; font-size: 10px; padding: 6px 2px; line-height: 1.2; display: flex; align-items: center; justify-content: center; gap: 3px;" onclick="flipModel('horizontal')" title="Xoay trước/sau 180°"><i class="material-icons" style="font-size: 13px;">sync</i> Xoay 180°</button>
                </div>"""


def process_file(file_path: Path, is_en: bool):
    print(f"Processing {file_path} (is_en={is_en})...")
    raw = file_path.read_bytes()
    # Normalize double linebreaks
    if b'\r\r\n' in raw:
        raw = raw.replace(b'\r\r\n', b'\r\n')
    if b'\r\n\r\n' in raw:
        raw = raw.replace(b'\r\n\r\n', b'\r\n')

    text = raw.decode('utf-8')

    # 1. Replace Toolbar CSS
    css_start = text.find('/* EXECUTIVE SURGICAL 3D TOOLBAR */')
    css_end = text.find('/* LIGHTING & DISPLAY STUDIO PANEL */')
    if css_start == -1 or css_end == -1:
        raise ValueError(f"Could not find toolbar CSS markers in {file_path}")
    
    # Keep indentation before /* LIGHTING & DISPLAY STUDIO PANEL */
    text = text[:css_start] + NEW_TOOLBAR_CSS + "\n\n" + text[css_end:]

    # 2. Update panel left: 74px -> left: 76px
    for panel_class in ['.lighting-panel {{', '.crop-panel {{', '.heal-panel {{', '.settings-panel {{']:
        idx = text.find(panel_class)
        if idx != -1:
            idx_left = text.find('left: 74px;', idx)
            if idx_left != -1 and idx_left - idx < 200:
                text = text[:idx_left] + 'left: 76px;' + text[idx_left + len('left: 74px;'):]

    # 3. Replace Toolbar HTML
    tb_start = text.find('<!-- TOOLBAR -->')
    tb_end = text.find('<!-- LIGHTING & DISPLAY STUDIO PANEL -->')
    if tb_start == -1 or tb_end == -1:
        raise ValueError(f"Could not find toolbar HTML markers in {file_path}")
    
    new_tb_html = TOOLBAR_HTML_EN if is_en else TOOLBAR_HTML_VN
    text = text[:tb_start] + new_tb_html + "\n\n        " + text[tb_end:]

    # 4. Replace Navigation Flip & Rotate buttons
    nav_pattern = re.compile(
        r'<div style="display:\s*flex;\s*gap:\s*4px;\s*justify-content:\s*space-between;">\s*'
        r'<button class="nav-btn"[^>]*onclick="flipModel\(\'vertical\'\)"[^>]*>.*?</button>\s*'
        r'<button class="nav-btn"[^>]*onclick="flipModel\(\'horizontal\'\)"[^>]*>.*?</button>\s*'
        r'</div>',
        re.DOTALL
    )
    new_nav = NAV_BTNS_EN if is_en else NAV_BTNS_VN
    if not nav_pattern.search(text):
        raise ValueError(f"Could not find navigation flip buttons pattern in {file_path}")
    text = nav_pattern.sub(new_nav, text, count=1)

    # Convert to CRLF
    text = text.replace('\r\n', '\n').replace('\n', '\r\n')
    file_path.write_bytes(text.encode('utf-8'))
    print(f"  Successfully wrote updated {file_path} ({len(text)} chars)")

    # Verify compilation
    py_compile.compile(str(file_path), doraise=True)
    print(f"  py_compile check passed for {file_path}")

    # Check for Vietnamese in EN
    if is_en:
        vn_pattern = re.compile(r'[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]')
        matches = [line for line in text.splitlines() if vn_pattern.search(line)]
        if matches:
            print(f"  WARNING: Found {len(matches)} Vietnamese lines in {file_path}:")
            for m in matches[:5]:
                print("    ", m.strip())
            raise AssertionError(f"Vietnamese characters found in {file_path}")
        else:
            print(f"  ZERO Vietnamese characters verified in {file_path}")


def main():
    root = Path(__file__).resolve().parent.parent
    files = [
        (root / "aruco_face_3d_cpu" / "app_3d.py", False),
        (root / "aruco_face_3d_gpu" / "app_3d.py", False),
        (root / "aruco_face_3d_en" / "app_3d.py", True),
    ]

    for p, is_en in files:
        process_file(p, is_en)
    print("\nALL 3 EDITIONS SUCCESSFULLY UPDATED!")


if __name__ == "__main__":
    main()
