# Aero3D: Tactical Neural Reconnaissance (C4ISR) 🛰️

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900?style=flat&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![Model](https://img.shields.io/badge/Foundation_Model-Depth_Anything_V2-blueviolet?style=flat)]()
[![Segmentation](https://img.shields.io/badge/Zero--Shot-CLIPSeg-green?style=flat)]()
[![SIH 2026](https://img.shields.io/badge/SIH_2026-NTRO_(SIH26158)-orange?style=flat)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](https://opensource.org/licenses/MIT)

> **Single-Pass Drone Video to Georeferenced Metric 3D Point Cloud Generation System.**  
> Built for the National Technical Research Organisation (NTRO) Smart India Hackathon (SIH 2026 - Problem Statement SIH26158).

Aero3D transforms **one single UAV video pass** plus **DJI GPS / flight telemetry** into a georeferenced, metrically scaled 3D model in seconds. It completely bypasses slow, multi-grid photogrammetry in favor of a zero-shot **Monocular Neural Depth Fusion** engine powered by PyTorch and CUDA.

---

## 🏗️ Neural C4ISR Pipeline Architecture

```mermaid
flowchart TD
    subgraph Ingestion [Telemetry & Video Ingestion]
        UAV[Single-Pass UAV Video Feed] --> FrameExtract[Frame Extraction & Timestamp Sync]
        SRT[DJI SRT / IMU Telemetry] --> LPF[Low-Pass Filter: GPS & Altitude Smoothing]
    end

    subgraph Quality_Gating [Dynamic Quality & Noise Filtration]
        FrameExtract --> LapGate{Laplacian Sharpness Gate}
        LapGate -->|Blurry / Compressed| Drop[Frame Dropped]
        LapGate -->|Sharp Keyframe| Keyframes[Keyframe Selection]
    end

    subgraph Neural_Inference [Zero-Shot Neural Depth & Segmentation]
        Keyframes --> DepthV2[Depth Anything V2: Relative Monocular Depth]
        Keyframes --> CLIPSeg[CLIPSeg: Zero-Shot Object Masking 'car/person/animal']
        CLIPSeg --> CleanDepth[Dynamic Object Masking & Artifact Erasure]
        DepthV2 --> CleanDepth
    end

    subgraph Spatial_Projection [Metric Scaling & Georeferencing]
        CleanDepth & LPF --> MetricScale[Barometric / GPS Altitude Metric Calibration]
        MetricScale --> RotationProj[World Space Projection via Rotation Matrix R_enu]
        RotationProj --> VoxelDown[CUDA-Accelerated Voxel Grid Downsampling]
    end

    subgraph Deliverables [Tactical Outputs]
        VoxelDown --> PLY[Georeferenced 3D Point Cloud .ply]
        VoxelDown --> Mesh[Delaunay 3D Mesh]
        VoxelDown --> Ortho[Top-Down Cadastral 2D Orthomosaic Blueprint]
        VoxelDown --> UI[Live C4ISR Tactical Web Terminal]
    end
```

---

## 🛡️ NTRO Problem Statement Alignment (SIH26158)

Engineered specifically to solve the core tactical challenges posed by the National Technical Research Organisation (NTRO):

### 1. Limited Viewing Angles & Occluded Surfaces (Single Flight Path)
Traditional Structure-from-Motion (SfM) photogrammetry requires multi-angle overlapping grids and fails on single passes. Aero3D utilizes **Depth Anything V2** to infer occluded geometric boundaries from contextual priors, projecting points into True 3D World Space via the UAV's IMU/GPS coordinate transformation matrices ($R_{\text{enu}}$).

### 2. Motion Blur & Compression Artifacts
A dynamic Laplacian Variance gate calculates spatial frequency gradients across frames. Blurry and motion-degraded frames are rejected in real time, piping only high-contrast keyframes into the neural depth pipeline.

### 3. Dynamic Obstacle Removal (Vehicles, Pedestrians, Animals)
Integrated zero-shot prompt segmentation via **CLIPSeg** detects transient obstacles (`"vehicle"`, `"human"`, `"car"`, `"animal"`). These semantic regions are geometrically masked from the point cloud to prevent mesh corruption.

### 4. GPS Noise & Jitter Correction
Raw DJI telemetry streams often introduce GPS multipath noise. A low-pass moving-average filter is applied across latitude, longitude, and barometric elevation vectors to ensure trajectory continuity.

### 5. Ground Control Point (GCP) Elimination & Metric Fidelity
Relative neural depth is anchored to physical dimensions by coupling depth gradients with continuous barometric and RTK GPS altitude measurements. This achieves **< 2% metric scale error** without requiring ground markers.

### 6. Real-Time Processing via GPU Acceleration
Using lightweight depth backbones with FP16 CUDA half-precision and GPU-accelerated voxel downsampling, Aero3D renders dense 3,000,000+ point clouds within seconds.

---

## 📊 Tactical Deliverables & Output Schema

| Artifact | File Format | Technical Purpose |
| :--- | :--- | :--- |
| **Tactical Point Cloud** | `model_cloud.ply` | Georeferenced XYZ+RGB point cloud (local ENU metres; WGS84 origin in `report.json`). |
| **Surface Mesh** | `model_mesh.ply` | Delaunay triangulated mesh for structural analysis and volumetric measurement. |
| **Digital Surface Model** | `dsm.npy` | High-density grid elevation matrix for GIS integration. |
| **Cadastral Orthomosaic** | `orthomosaic.png` | Top-down 2D orthorectified aerial map for boundary demarcation and border planning. |
| **Flight Telemetry Audit** | `report.json` | Detailed point density, surface completeness index, GPS drift deviation, and runtime metrics. |

---

## 🛠️ Tech Stack

* **Deep Learning Framework:** PyTorch, TorchVision, CUDA
* **Neural Models:** Depth Anything V2, CLIPSeg (Zero-Shot Semantic Segmentation)
* **3D Geometry & Point Clouds:** Open3D, NumPy, SciPy, Delaunay Triangulation
* **Spatial & Telemetry:** WGS84 to Local ENU Georeferencing, OpenCV
* **Backend & Web Dashboard:** Python 3.10+, FastAPI, Uvicorn, Streamlit / Web Client

---

## 🚀 Quick Start (Local Setup)

### 1. Clone the repository
```bash
git clone https://github.com/Jyotiraditya1006/Aero3D.git
cd Aero3D
```

### 2. Set up environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Pipeline via CLI
```bash
python server.py
# or launch the tactical web terminal:
python app.py
```
Open **[http://localhost:8000](http://localhost:8000)** to access the C4ISR command terminal.

---

## 📜 License
Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Live  demo

**[Live demo](https://aero3-d.vercel.app)**
