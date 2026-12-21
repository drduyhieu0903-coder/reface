# NVIDIA CUDA scientific engine

Migrated computational engine; no Streamlit runtime. Select `options.engine="gpu"`
through FastAPI. The callable interface is `default_args(video, output)` and
`run_reconstruction(args, progress_cb)` in `api.engines.gpu.run_gpu_pipeline`.

Requirements: CPU scientific dependencies plus an NVIDIA CUDA device/drivers and
CUDA-enabled COLMAP PatchMatch through pycolmap or the COLMAP CLI. A standard
CPU-only pycolmap wheel plus PyTorch is not sufficient. See
`api/requirements-gpu.txt` for optional dependencies.

A GPU job fails explicitly with `engine_unavailable` or `gpu_execution_failed`
when CUDA is missing, dense processing fails, or no usable dense cloud is written.
It never reports CPU fallback as GPU success. Check `/api/v1/capabilities` first.

CLI from repository root:

```bash
python -m api.engines.gpu.run_gpu_pipeline --video /absolute/scan.mp4 --output /absolute/output
```

Geometry, reports, marker assets and scientific tests are retained here. Old
Streamlit UI, launchers and cloud notebooks live under `api/legacy/gpu`, excluded
from production runtime. Scientific accuracy still requires external validation;
marker consistency does not establish soft-tissue surface accuracy.
