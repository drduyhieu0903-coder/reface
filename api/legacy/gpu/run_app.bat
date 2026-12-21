@echo off
chcp 65001 > nul
title ArUco 3D Craniofacial VSP Studio - GPU Edition
echo ==============================================================================
echo   3D CRANIOFACIAL DENSE RECONSTRUCTION STUDIO (GPU ACCELERATED EDITION)
echo ==============================================================================
echo [*] Giai phong cong 8503 neu dang bi chiem dung...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8503 ^| findstr LISTENING') do taskkill /f /pid %%a >nul 2>&1
echo [*] Dang khoi dong Streamlit GPU Dense Studio tren cong 8503...
echo [*] Gioi han upload video: 4096 MB (4.0 GB).
echo [*] Trinh duyet se tu dong mo ngay khi he thong san sang.
echo ==============================================================================
echo.
cd /d "%~dp0"
set STREAMLIT_SERVER_MAX_UPLOAD_SIZE=4096
python -m streamlit run app.py --server.port 8503 --server.headless false --server.maxUploadSize 4096 --browser.gatherUsageStats false
pause
