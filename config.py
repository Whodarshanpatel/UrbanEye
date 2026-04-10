"""
Urban Eye - Configuration
All project-wide settings and constants.
"""

import os
import torch

# ─── Device ───────────────────────────────────────────────────────
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# ─── Model ────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "yolov8s.pt")

# ─── Display ──────────────────────────────────────────────────────
DISPLAY_WIDTH = 1280
WINDOW_TITLE = "Urban Eye - Vehicle Detection"

# ─── Vehicle Classes (COCO IDs → Display Labels) ─────────────────
TARGET_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Bike",
    5: "Bus",
    7: "Truck",
}

# ─── Class Colors (BGR) ──────────────────────────────────────────
CLASS_COLORS = {
    1: (0, 255, 255),   # Bicycle  - Yellow
    2: (0, 255, 0),     # Car      - Green
    3: (255, 0, 255),   # Bike     - Magenta
    5: (0, 165, 255),   # Bus      - Orange
    7: (255, 0, 0),     # Truck    - Blue
}

# ─── Adaptive Confidence Thresholds ──────────────────────────────
CONFIDENCE_THRESHOLDS = {
    1: 0.25,   # Bicycle  
    2: 0.40,   # Car      
    3: 0.25,   # Bike     
    5: 0.35,   # Bus     
    7: 0.35,   # Truck    
}
MIN_CONFIDENCE = min(CONFIDENCE_THRESHOLDS.values())

# ─── Tracker ──────────────────────────────────────────────────────
TRACKER_CONFIG = "bytetrack.yaml"

# ─── PCU Weights (Passenger Car Unit) ─────────────────────────────
PCU_WEIGHTS = {
    "Bike":    0.75,
    "Bicycle": 0.75,
    "Car":     2,
    "Bus":     4,
    "Truck":   4,
}

# ─── Signal Timing Parameters ────────────────────────────────────
# GreenTime = T_BASE + (K × Density)
T_BASE = 2            # Base green time (seconds)
K      = 1.5          # Extra seconds per PCU density unit
MIN_GREEN_TIME = 0    # seconds
MAX_GREEN_TIME = 90   # seconds
PRINT_INTERVAL = 3    # Signal output interval (seconds)
