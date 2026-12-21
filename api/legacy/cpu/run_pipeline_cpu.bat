@echo off
chcp 65001 > nul
echo ==============================================================================
echo   HE THONG TAI TAO 3D KHUON MAT SIEU NET (CPU EDITION - SUBDIVISION 2)
echo ==============================================================================
cd /d "%~dp0"
set OMP_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set MKL_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set OPENBLAS_NUM_THREADS=%NUMBER_OF_PROCESSORS%
set NUMEXPR_NUM_THREADS=%NUMBER_OF_PROCESSORS%
python run_cpu_pipeline.py --video "data/ar uco.mp4" --output "output_3d_cpu" --subdivision 2 --texture_size 2048 --pose_binning
pause
