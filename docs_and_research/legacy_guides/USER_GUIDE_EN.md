# 🩺 USER MANUAL: 3D FACIAL RECONSTRUCTION & VIRTUAL SURGICAL PLANNING (VSP)
### ArUco Marker-Assisted 3D Craniofacial Reconstruction & Cleft VSP Studio
*Version: 2.0 (CPU & GPU Edition) — Standardized 1:1 Metric Scale (mm)*

---

## 📑 TABLE OF CONTENTS
1. [System Overview & Clinical Purpose](#1-system-overview--clinical-purpose)
2. [Hardware Requirements & Environment](#2-hardware-requirements--environment)
3. [Preoperative Clinical Protocol & Data Capture](#3-preoperative-clinical-protocol--data-capture)
   - [ArUco Metrology Marker Printing & Placement](#a-aruco-metrology-marker-printing--placement)
   - [Smartphone Video Recording Protocol](#b-smartphone-video-recording-protocol)
4. [Quick Start & Launch Guide](#4-quick-start--launch-guide)
5. [Tab-by-Tab User Interface Guide](#5-tab-by-tab-user-interface-guide)
   - [Tab 1: Reconstruction (3D Pipeline & Visualization)](#tab-1-reconstruction-3d-pipeline--visualization)
   - [Tab 2: Cleft Landmarks (18 Farkas Landmarks & 8 VSP Metrics)](#tab-2-cleft-landmarks-18-farkas-landmarks--8-vsp-metrics)
   - [Tab 3: Asymmetry (DMFR Mirror-Plane ICP Heatmap)](#tab-3-asymmetry-dmfr-mirror-plane-icp-heatmap)
   - [Tab 4: Configuration (Pipeline Parameters & Gemini AI)](#tab-4-configuration-pipeline-parameters--gemini-ai)
   - [Tab 5: 3D Studio (Virtual Flap Planning & Calipers)](#tab-5-3d-studio-virtual-flap-planning--calipers)
   - [Tab 6: Frame Library (Keyframe & ArUco Inspector)](#tab-6-frame-library-keyframe--aruco-inspector)
   - [Tab 7: Standards (Metrology Verification & Camera Matrix)](#tab-7-standards-metrology-verification--camera-matrix)
   - [Tab 8: Details (Performance Profiler & Diagnostics)](#tab-8-details-performance-profiler--diagnostics)
6. [Data Export & Clinical Documentation](#6-data-export--clinical-documentation)
7. [Troubleshooting & Frequently Asked Questions (FAQ)](#7-troubleshooting--frequently-asked-questions-faq)

---

## 1. System Overview & Clinical Purpose

**ArUco 3D Craniofacial VSP Studio** is an advanced clinical-grade software system engineered to reconstruct photorealistic, geometrically accurate 3D craniofacial models from everyday smartphone videos. By integrating optical fiducial **ArUco Markers**, the platform autonomously establishes an **absolute 1:1 metric scale (in millimeters)**, eliminating the reliance on bulky and expensive 3D laser scanners or ionizing CBCT scans.

### Primary Clinical Applications:
* **Cleft Lip & Palate Repair (Cheilorhinoplasty):** Objective quantification of cleft width ($CW$), columellar deviation ($\theta_{col}$), and vertical philtral deficit ($\Delta h$) to assist surgical flap planning (Delaire, Millard, Fisher).
* **Craniofacial Asymmetry Quantification:** Automated mid-sagittal plane computation ($N-Sn$), 3D mirrored ICP registration, and signed distance surface heatmaps.
* **Presurgical Orthopedic Monitoring (NAM / PNAM):** Longitudinal tracking of alveolar gap reduction and nasal symmetry improvement across clinical visits.

---

## 2. Hardware Requirements & Environment

### Recommended Workstation Specifications (CPU Edition):
* **Operating System:** Windows 10 or Windows 11 (64-bit).
* **Processor (CPU):** Intel Core i5 / AMD Ryzen 5 (8th Gen or newer, minimum 4 cores / 8 threads).
* **System Memory (RAM):** 8 GB minimum (16 GB strongly recommended for dense meshing).
* **Graphics Processing Unit (GPU):** Not required (CPU pipeline is 100% vectorized via OpenMP, NumPy, and Open3D CPU multi-threading).
* **Python Environment:** Python 3.10 or 3.11.

---

## 3. Preoperative Clinical Protocol & Data Capture

### A. ArUco Metrology Marker Printing & Placement
1. **Download Vector PDF Marker Sheet:**
   - In the app under the **Standards** or **Cleft Landmarks** tab, download:
     - `ARUCO_A4_8x30mm_8x15mm_HQ.pdf` (Recommended).
     - Or `ARUCO_A4_6x30mm_6x15mm_HQ.pdf`.
2. **Printing Instructions:**
   - Print onto matte medical adhesive paper or non-reflective vinyl sticker paper to avoid specular highlights under operating room lamps.
   - **MANDATORY:** Set printer scaling to **`Actual Size`** or **`100% Scale`** (*Never use "Fit to Printable Area"*).
3. **Marker Application on Patient:**
   - **Forehead Marker (ID 0):** Exact dimension **$30.0 \times 30.0\text{ mm}$**, affixed horizontally on the central forehead (Glabella / Trichion).
   - **Chin Marker (ID 1):** Exact dimension **$15.0 \times 15.0\text{ mm}$**, affixed on the central mental symphysis (Pogonion / Gnathion).
   - *Clinical Tip:* Utilize hypoallergenic medical adhesive tape approved for pediatric dermatology.

> **CRITICAL NOTE:** The dual ArUco markers serve as the physical ground-truth reference for the metric scale. Printing accuracy within $0.1\text{ mm}$ guarantees surgical-grade reconstruction precision ($0.22 \pm 1.29\text{ mm}$).

---

### B. Smartphone Video Recording Protocol
* **Camera Specifications:** Standard smartphone rear camera at Full HD (1080p) or 4K resolution, 30fps or 60fps.
* **Lighting Environment:** Diffuse, uniform white lighting; prevent deep cast shadows beneath the alar base or mental crease.
* **Patient Posture & Expression:**
  - Adults & older children: Sitting upright, neutral gaze, relaxed facial musculature, mouth naturally closed in repose.
  - Infants / Pediatric patients: Record during sleep or calm feeding. The integrated **Pediatric Expression Gate** automatically discards crying, yawning, or blinking frames.
* **Camera Trajectory & Dynamics:**
  - Maintain a constant working distance of $35 - 50\text{ cm}$ from the patient's face.
  - Perform a smooth semi-circular sweep across a $120^\circ - 180^\circ$ arc from left ear, through frontal view, to right ear.
  - Optimal video duration: **5 to 12 seconds** (approx. 150 to 350 frames).
  - Ensure at least one marker remains fully unobstructed in key frames throughout the capture.

---

## 4. Quick Start & Launch Guide

### Windows Quick Launch:
1. Open the project folder `d:\Desktop\ar uco\`.
2. **English Edition:** Double-click **`run_en_app.bat`** (or `aruco_face_3d_en\run_app.bat`).
3. **Vietnamese Edition:** Double-click **`run_cpu_app.bat`** (or `aruco_face_3d_cpu\run_app.bat`).
4. The launcher script will automatically configure the environment and start the Streamlit server.
5. Your default browser will launch:
   ```
   http://localhost:8502
   ```

---

## 5. Tab-by-Tab User Interface Guide

---

### Tab 1: Reconstruction (3D Pipeline & Visualization)

The command center for the end-to-end 3D reconstruction process:
1. **Left Sidebar - Data Acquisition:**
   - **Upload Video:** Choose a `.mp4` or `.mov` file from local disk.
   - **Sample Video:** Select preloaded `ar uco.mp4` for instant testing.
2. **Pediatric Motion & Expression Filter Settings:**
   - *Clinical Standard (Balanced - Recommended):* Mouth Aspect Ratio $\text{MAR} = 0.28$, Eye Aspect Ratio $\text{EAR} = 0.18$.
   - *Strict Neutral:* Filters any subtle muscle activation ($\text{MAR} = 0.22$).
   - *Off:* Processes all keyframes without expression gating.
3. **Execution Pipeline:**
   - Click **🚀 START RECONSTRUCTION**.
   - Watch real-time progress across 7 automated stages:
     - `Stage 1`: Sharpness-driven keyframe extraction with pediatric expression filtering.
     - `Stage 2`: AI facial parsing & background mask isolation.
     - `Stage 3`: Sub-pixel ArUco detection & 1:1 metric scale factor derivation ($S_{scale}$).
     - `Stage 4`: 468-point 3D dense landmark cloud generation.
     - `Stage 5`: Screened Poisson Surface Reconstruction with confidence weighting.
     - `Stage 6`: High-fidelity photographic UV texture projection & atlas baking.
     - `Stage 7`: 3D quality audit certification & Gemini AI clinical consultation generation.
4. **Interactive 3D Viewport:**
   - Rotate (Left click), Zoom (Scroll wheel), Pan (Right click).
   - View Modes: *Textured Mesh*, *Wireframe*, *Dense Point Cloud*.

---

### Tab 2: Cleft Landmarks (18 Farkas Landmarks & 8 VSP Metrics)

Dedicated workspace for craniofacial and cleft surgeons:

#### Subtab 1: 18 Craniofacial Oro-Nasal Landmarks Map
* **Dynamic Vector SVG Diagram:** Real-time geometric mapping of unilateral cleft deformity (alar slump, columellar tilt, shortened philtrum).
* **18 Farkas Standard Anthropometric Landmarks:**
  - $Prn$ (Pronasale), $Sn$ (Subnasale), $Cm$ (Columella Midpoint).
  - $Cph_R / Cph_L$ (Crista Philtri Right/Left), $Ls$ (Labiale Superius).
  - $Sbal_R / Sbal_L$ (Subalare Right/Left), $Al_R / Al_L$ (Alare Right/Left).
  - $Sto$ (Stomion), $Li$ (Labiale Inferius), $Ch_R / Ch_L$ (Cheilion), $En_R / En_L$ (Endocanthion), $N$ (Nasion), $Pog$ (Pogonion).
* **Evidence-Based Preoperative Surgical Markings & Subunit Protocol:**
  - **Fisher Anatomical Subunit Technique (Unilateral Gold Standard):** Incisions follow natural subunit boundaries. Philtral deficiency is mathematically equalized using a back-cut triangle ($h_\Delta = \Delta h = h_{non-cleft} - h_{cleft}$) and Noordhoff mucosal triangle to prevent whistle deformities.
  - **Millard Rotation-Advancement Technique (Classical Standard):** Medial rotation flap ($M$), columellar lengthening flap ($C$), lateral advancement flap ($L$), and primary Tajima alar suspension.
  - **Mulliken Bilateral Repair Protocol (Bilateral Gold Standard):** Micro-prolabial design ($4.0 - 5.5\text{ mm}$), end-to-end orbicularis oris muscle sphincter restoration behind the prolabium, central vermilion tubercle reconstructed from lateral mucosal flaps, and primary retrograde tip suspension.
  - **4 Pillars of Cleft Cheilorhinoplasty:** Anatomical Subunit Seams $\to$ Tension-Free Muscular Sphincter Reconstitution $\to$ Primary Tip & Alar Repositioning $\to$ 3D VSP Metric Orthopedics.

#### Subtab 2: 8 Core Cleft Morphometric Parameters (VSP Framework)
Automated quantitative geometry:
1. **$CW$ (Cleft Gap Width):** Metric distance $Cph_c \leftrightarrow Cph_{nc}$. If $> 10\text{ mm}$, pre-surgical infant orthopedics (NAM) indicated.
2. **$\Delta h$ (Philtral Deficit):** Governs rotation flap descent distance.
3. **$\theta_{col}$ (Columella Tilt):** Angular deviation from mid-sagittal vertical axis $N-Sn$.
4. **$R_{alar}$ (Alar Width Ratio):** Degree of alar rim flattening/flare.
5. **$CL$ (Columellar Length)**.
6. **$NTP$ (Nasal Tip Projection)**.
7. **$\Delta v$ (Vermilion Mismatch)**.
8. **$\alpha_{bow}$ (Cupid's Bow Canting)**.
* Automatic grading: **Mild**, **Moderate**, or **Severe (Complete)**.

#### Subtab 3: Surgical Flap Planning Guide
* Procedural breakdown of **Millard Rotation-Advancement**.
* **Fisher Anatomical Subunit Approximation** technique.
* **Delaire Functional Cheilorhinoplasty** biomechanics.

#### Subtab 4: Metrology Standards & Literature
* Download vector PDF calibration targets.
* International bibliography: Grabb & Smith 7th Ed, McCarthy Vol. 6, Farkas 2nd Ed, UPV Valencia *Sensors 2024*.

---

### Tab 3: Asymmetry (DMFR Mirror-Plane ICP Heatmap)

1. **Analytical Engine:**
   - Automatically computes mid-sagittal plane ($N-Sn$).
   - Generates mirrored 3D mesh and performs **Iterative Closest Point (ICP)** registration.
2. **Signed Distance Surface Heatmap:**
   - 🔴 **Red / Orange:** Soft tissue protrusion / hypertrophy relative to contralateral side ($+1.0\text{ mm}$ to $+5.0\text{ mm}$).
   - 🔵 **Blue / Purple:** Soft tissue retrusion / defect ($-1.0\text{ mm}$ to $-5.0\text{ mm}$).
   - 🟢 **Green:** Ideal anatomical symmetry (deviation $\le \pm 0.5\text{ mm}$).
3. **Summary Metrics:** Root Mean Square Deviation (RMSD), Mean Absolute Error (MAE), and 90th percentile deviation (P90 mm).

---

### Tab 4: Configuration (Pipeline Parameters & Gemini AI)

* **Keyframe Sampling Density:** Configurable step size (2-5 frames).
* **Laplacian Blur Threshold:** Filters handheld motion artifacts.
* **Physical Marker Dimensions:** Forehead ($30.0\text{ mm}$) and Chin ($15.0\text{ mm}$).
* **Gemini AI Integration:** Add Google API Key to enable automated AI surgical consultations (`gemini-1.5-pro` or `gemini-1.5-flash`).
* **Profile Management:** Save, reset, or export/import configuration files (`user_settings.json`).

---

### Tab 5: 3D Studio (Virtual Flap Planning & Calipers)

Browser-based Three.js WebGL studio:
* **3D Calipers:** Point-to-point Euclidean metric measurements across the surface mesh.
* **Angular Caliper:** Measure nasolabial angle, columellar inclination, facial convexity.
* **Virtual Flap Incision Tool:** Interactive polygon lasso to delineate and translate virtual advancement flaps.

---

### Tab 6: Frame Library (Keyframe & ArUco Inspector)

* Full gallery of extracted sharp keyframes.
* Green sub-pixel bounding boxes with detected marker IDs and corner coordinates.
* Laplacian sharpness score and pediatric expression classification per frame.

---

### Tab 7: Standards (Metrology Verification & Camera Matrix)

* Estimated Camera Intrinsic Matrix $K$ (focal length $f_x, f_y$, principal point $c_x, c_y$).
* Lens distortion coefficients ($k_1, k_2, p_1, p_2$).
* Formal ArUco metric scale verification certificates.

---

### Tab 8: Details (Performance Profiler & Diagnostics)

* Granular execution timing per pipeline module (Benchmarking Breakdown).
* Multi-core CPU thread pool and system memory allocation telemetry.

---

## 6. Data Export & Clinical Documentation

Downloadable outputs after reconstruction:
1. **Complete 3D Mesh Package (`.ZIP`):**
   - `model.obj`: 3D polygonal surface mesh.
   - `model.mtl`: Optical material definition.
   - `texture.png`: Baked high-resolution photographic texture atlas.
2. **3D Printable Formats (`.STL` / `.PLY`):** Ready for medical 3D printers to produce physical splints or surgical models.
3. **Clinical Diagnostic Report (PDF):** Comprehensive summary containing patient ID, 3D orthographic views, asymmetry heatmap, and 8 VSP metrics.
4. **Research Datasets (`.CSV` / `.JSON`):** Full 468 landmark coordinates and computed metrics for clinical trials.

---

## 7. Troubleshooting & Frequently Asked Questions (FAQ)

| Issue | Probable Cause | Recommended Resolution |
|:---|:---|:---|
| **ArUco Marker not detected** | Glare/specular reflections on sticker, finger obstruction, or camera too far away. | Re-print on matte adhesive paper. Ensure markers are flat and camera is within $35-50\text{ cm}$. |
| **Incorrect model dimensions** | Marker dimension mismatch in settings, or printed with "Fit to Page". | Verify PDF was printed at $100\%$ actual scale. Measure marker physically with ruler to confirm $30\text{ mm}$ and $15\text{ mm}$. |
| **Noisy or deformed mesh** | Fast video pan or sudden patient head rotation. | Re-record smoothly over 8-10 seconds. Set Expression Filter to *Strict Neutral*. |
| **Port already in use error** | A previous Streamlit session is still running on port 8502. | Close obsolete command prompt windows, or the launcher will automatically pick port 8503/8504. |
| **Missing modules / ImportError** | Python virtual environment not properly initialized. | Ensure dependencies are installed or launch via the provided `.bat` files. |

---
*Copyright © 2026 ArUco Facial 3D VSP Research Team. Engineered for academic research and clinical virtual planning.*
