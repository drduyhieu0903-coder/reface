@echo off
chcp 65001 > nul
title ArUco 3D Craniofacial VSP Studio - CPU App (Tiếng Việt)
echo ==============================================================================
echo   HE THONG PHUC DUNG 3D SO MAT ARUCO VSP STUDIO (PHIEN BAN CPU TIENG VIET)
echo ==============================================================================
echo [*] Giai phong cong 8501 neu dang bi chiem dung...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8501 ^| findstr LISTENING') do taskkill /f /pid %%a >nul 2>&1
echo [*] Dang khoi dong Streamlit Web App tren cong 8501...
echo [*] Gioi han upload video: 4096 MB (4.0 GB).
echo [*] Trinh duyet se tu dong mo ngay khi he thong san sang.
echo ==============================================================================
echo.
cd /d "%~dp0"
set OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set STREAMLIT_SERVER_MAX_UPLOAD_SIZE=4096
python -m streamlit run app.py --server.port 8501 --server.headless false --server.maxUploadSize 4096 --browser.gatherUsageStats false
pause
