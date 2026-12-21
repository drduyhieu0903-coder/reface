@echo off
chcp 65001 > nul
echo ==============================================================================
echo   HỆ THỐNG PHỤC DỰNG 3D SỌ MẶT METRIC MULTI-VIEW (ZERO 0.52 ASSUMPTION)
echo   Phiên bản Nghiên Cứu Định Lượng Lâm Sàng 100%% CPU - Cổng 8503
echo ==============================================================================
echo Đang khởi động Streamlit Metric Studio tại http://localhost:8503 ...
cd /d "%~dp0"
set OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set OPENBLAS_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set NUMEXPR_NUM_THREADS=%NUMBER_OF_PROCESSORS%
python -m streamlit run app.py --server.port 8503
pause
