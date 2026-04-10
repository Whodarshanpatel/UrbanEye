# UrbanEye

Vision-Based Automated Traffic Optimization Using Computer Vision

## Overview
UrbanEye is a vision-based automated traffic optimization system that uses real-time vehicle detection and tracking to dynamically adjust traffic signal timings. By estimating traffic density in each lane using Passenger Car Unit (PCU) weights, the system allocates green time more efficiently compared to fixed-time signals.

The system supports both single-camera and multi-camera (up to 4 simultaneous streams) modes. In multi-stream mode, each camera runs detection in its own thread and results are displayed in a 2×2 grid. Signal timing is computed independently per camera and printed to the console at a configurable interval.

Green time is only counted when at least one vehicle is present. If a lane has zero vehicles, the base time (`T_BASE`) is not added — the green time stays at 0.

## Features
- Real-time vehicle detection and tracking using YOLOv8 + ByteTrack
- Detects 5 vehicle classes: Car, Bike, Bicycle, Bus, Truck
- PCU-based traffic density estimation per lane
- Adaptive green signal timing: `GreenTime = T_BASE + (K × Density)`
- Green time is 0 when no vehicles are detected (T_BASE not applied)
- Interactive polygonal ROI selection per camera at startup
- Per-track majority-vote label smoothing to reduce class flicker
- Single-stream and multi-stream (2×2 grid) modes
- Configurable confidence thresholds, PCU weights, colors, and timing via `config.py`
- Clean ASCII signal table printed every `PRINT_INTERVAL` seconds
- Full detection summary printed at end of session

## Signal Timing Formula
```
Density   = sum(vehicle_count * PCU_weight)
GreenTime = T_BASE + (K * Density)   [only when Density > 0]
GreenTime = 0                          [when no vehicles present]
GreenTime = clamped to [MIN_GREEN_TIME, MAX_GREEN_TIME]
```

Default values (`config.py`):

| Parameter       | Value | Description                        |
|-----------------|-------|------------------------------------|
| T_BASE          | 2 s   | Base green time per cycle          |
| K               | 1.5   | Extra seconds per PCU density unit |
| MIN_GREEN_TIME  | 0 s   | Minimum allowed green time         |
| MAX_GREEN_TIME  | 90 s  | Maximum allowed green time         |
| PRINT_INTERVAL  | 3 s   | Console output interval            |

## PCU Weights

| Vehicle  | PCU Weight |
|----------|------------|
| Bike     | 0.75       |
| Bicycle  | 0.75       |
| Car      | 2.00       |
| Bus      | 4.00       |
| Truck    | 4.00       |

## Project Structure
```text
Source Code/
├── backend/               # API / server integration layer (routes, streaming)
├── detection/             # Core vehicle detection and tracking logic
│   ├── vehicle_detection.py   # Main detection engine (single + multi-stream)
│   └── detector_api.py        # Public API facade for backend integration
├── models/                # YOLOv8 model weights (.pt files)
├── traffic_signal/        # Signal timing calculation
│   └── signal_calculator.py   # Density to green time computation
├── videos/                # Sample / test traffic videos
├── config.py              # All global settings and constants
├── main.py                # Entry point
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Installation

1. **Python version:** 3.9 or higher recommended.

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv

   # Windows
   .venv\Scripts\activate

   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Place the YOLOv8 model weights at:
   ```text
   models/yolov8s.pt
   ```
   The model will be auto-downloaded by Ultralytics on first run if the file is missing.

5. *(Optional)* For GPU acceleration, install the CUDA-compatible version of PyTorch from [pytorch.org](https://pytorch.org) before installing requirements.

## Usage

**Single video:**
```bash
python main.py videos/traffic.mp4
```

**Multiple videos (2–4 cameras, 2×2 grid):**
```bash
python main.py videos/cam1.mp4 videos/cam2.mp4 videos/cam3.mp4 videos/cam4.mp4
```

> Wrap paths containing spaces in double-quotes.

**ROI Selection (shown at startup):**
- Left-click to add polygon points
- Right-click to undo last point
- Press **ENTER** to confirm the ROI
- Press **ESC** to skip (full frame is used)

**During detection:**
- Press **Q** to quit

## Configuration
All settings are in `config.py`:

| Setting                  | Description                                      |
|--------------------------|--------------------------------------------------|
| `MODEL_PATH`             | Path to the YOLOv8 `.pt` weights file            |
| `DEVICE`                 | `0` for GPU, `"cpu"` for CPU                     |
| `TARGET_CLASSES`         | COCO class IDs mapped to display labels          |
| `CLASS_COLORS`           | BGR bounding box colors per class                |
| `CONFIDENCE_THRESHOLDS`  | Per-class minimum detection confidence           |
| `PCU_WEIGHTS`            | Passenger Car Unit weight per vehicle type       |
| `T_BASE`                 | Base green time in seconds                       |
| `K`                      | Density multiplier for green time                |
| `MIN_GREEN_TIME`         | Minimum green time (seconds)                     |
| `MAX_GREEN_TIME`         | Maximum green time (seconds)                     |
| `PRINT_INTERVAL`         | How often signal data is printed (seconds)       |
