@echo off
chcp 65001 > nul
echo ==============================================================================
echo   HE THONG TAI TAO 3D KHUON MAT SIEU NET (GPU DENSE EDITION - SUBDIVISION 3)
echo ==============================================================================
cd /d "%~dp0"
python run_gpu_pipeline.py --video "data/ar uco.mp4" --output "output_3d_gpu" --subdivision 3 --texture_size 2048 --enable_dense
pause
