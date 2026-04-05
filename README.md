# UrbanEye

Vision-Based Automated Traffic Optimization Using Computer Vision

## Overview
UrbanEye is a vision-based automated traffic optimization system that uses real-time vehicle 
detection and tracking to dynamically adjust traffic signal timings. By estimating traffic 
density in each lane using Passenger Car Unit (PCU) weights, the system allocates green time 
more efficiently compared to fixed-time signals.

## Features
- Real-time vehicle detection using YOLOv8
- Multi-class tracking for cars, bikes, buses, trucks, and bicycles
- PCU-based density estimation for each lane/approach
- Adaptive green signal timing based on live traffic conditions
- Configurable thresholds, colors, and timing parameters via `config.py`

## Project Structure
```text
Source Code/
├── backend/               # (Optional) server / API, integration layer
├── detection/             # Core vehicle detection and tracking logic
├── models/                # YOLOv8 model weights and related files
├── traffic_signal/        # Signal timing and phase control logic
├── videos/                # Sample / test traffic videos
├── config.py              # Global configuration and constants
├── main.py                # Entry point for running detection on a video
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Installation
1. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Make sure the YOLOv8 model file exists at the path configured in `config.py`:
   ```text
   models/yolov8s.pt
   ```

## Usage
Run vehicle detection on a video file:

```bash
python main.py PATH_TO_VIDEO
```

Example:
```bash
python main.py videos/traffic.mp4
```

## Configuration
All global settings are defined in `config.py`, including:
- `MODEL_PATH` – path to the YOLOv8 weights file
- `DEVICE` – CUDA GPU index or `"cpu"`
- `TARGET_CLASSES` – COCO class IDs to track
- `CLASS_COLORS` – BGR colors for drawing boxes
- `CONFIDENCE_THRESHOLDS` – per-class detection confidence
- `PCU_WEIGHTS` – Passenger Car Unit weights per vehicle type
- Signal timing parameters: `T_BASE`, `K`, `MIN_GREEN_TIME`, `MAX_GREEN_TIME`, `PRINT_INTERVAL`

Adjust these to match your deployment environment and traffic scenario.


