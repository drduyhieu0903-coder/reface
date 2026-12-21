# CPU scientific engine

This is the migrated computational engine, not a Streamlit application.
Production entry point: `api.main:app`, jobs selected with `options.engine="cpu"`.
The worker imports `default_args(video, output)` and `run_reconstruction(args,
progress_cb)` from `api.engines.cpu.run_cpu_pipeline` in an isolated child.

CLI from the repository root:

```bash
python -m api.engines.cpu.run_cpu_pipeline --video /absolute/scan.mp4 --output /absolute/output
```

Dependencies: `api/requirements.txt`. Models belong in this engine's `models/`
directory and `face_landmarker.task` alongside the runner. Marker PDF/PNG assets,
geometry, calibration, clinical reports and scientific tests remain here. The old
UI and launchers are archived in `api/legacy/cpu` and are not production imports.

## Scientific interpretation

- Marker RMSE measures physical marker consistency, not facial soft-tissue surface accuracy.
- CPU densification is geometric interpolation, not optical PatchMatch MVS.
- Measurement mode preserves landmarks; aesthetic display transformations must not be interpreted as measurements.
- `extract_and_filter_frames(..., max_image_dimension=None)` preserves native
  resolution before applying `scale_factor`; default `1920` limits memory.
