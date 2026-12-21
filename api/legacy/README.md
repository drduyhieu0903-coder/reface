# Archived interfaces — not backend runtime

The former CPU/GPU Streamlit applications, browser-side VSP/Three.js code,
interactive sculpting widgets, launchers and notebooks are retained here as
migration/reference assets. They are not imported by production backend code and
are not runnable application entry points in the new deployment. Streamlit is not
a backend dependency. Computational pipelines, geometry, reports, marker assets
and scientific tests live under `api/engines/cpu` and `api/engines/gpu`.

The React workspace does not yet have full parity with every specialized surgical
planning widget. These files preserve specialized visual logic and functional
code until those interactions have a reviewed frontend/backend replacement.
Do not silently delete them on the assumption that every workflow was ported.
