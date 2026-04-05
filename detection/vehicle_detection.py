"""
Vehicle Detection Module - Urban Eye
Supports single video (run_detection) and multi-video 2x2 grid (run_detection_multi).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import threading
from collections import defaultdict
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DEVICE, MODEL_PATH, DISPLAY_WIDTH, WINDOW_TITLE,
    TARGET_CLASSES, CLASS_COLORS,
    CONFIDENCE_THRESHOLDS, MIN_CONFIDENCE, TRACKER_CONFIG,
    PRINT_INTERVAL,
)
from traffic_signal.signal_calculator import SignalCalculator


# ──────────────────────────────────────────────────────────────────────────────
# ROI selection
# ──────────────────────────────────────────────────────────────────────────────

roi_points = []


def _roi_mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and roi_points:
        roi_points.pop()


def select_roi(frame, display_w, display_h):
    """Interactively select a polygonal ROI. Returns np.array or None."""
    roi_points.clear()
    display_frame = cv2.resize(frame, (display_w, display_h))
    scale_x = frame.shape[1] / display_w
    scale_y = frame.shape[0] / display_h

    win = "Draw ROI - click points, RIGHT-click to undo, ENTER to confirm"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, display_w, display_h)
    cv2.setMouseCallback(win, _roi_mouse_callback)

    while True:
        img = display_frame.copy()
        for i, pt in enumerate(roi_points):
            cv2.circle(img, pt, 5, (0, 255, 0), -1)
            if i > 0:
                cv2.line(img, roi_points[i - 1], pt, (0, 255, 0), 2)
        if len(roi_points) > 2:
            cv2.line(img, roi_points[-1], roi_points[0], (0, 255, 0), 2)

        cv2.imshow(win, img)
        key = cv2.waitKey(30) & 0xFF
        if key == 13:    # ENTER — confirm
            break
        elif key == 27:  # ESC — skip ROI
            roi_points.clear()
            break

    cv2.destroyWindow(win)

    if len(roi_points) < 3:
        return None

    return np.array(
        [(int(x * scale_x), int(y * scale_y)) for x, y in roi_points],
        dtype=np.int32,
    )


def is_inside_roi(cx, cy, roi_polygon):
    return cv2.pointPolygonTest(roi_polygon, (float(cx), float(cy)), False) >= 0


# ──────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ──────────────────────────────────────────────────────────────────────────────

# Fixed box width used everywhere — wide enough for long filenames
W = 66
INNER = W - 2           # content width between the border chars
BAR_AREA = INNER - 28   # space available for █ bars (label=14, count=8, 2 spaces)
BAR_MAX  = BAR_AREA     # max bars = available space


def _trunc(s, maxlen):
    return s if len(s) <= maxlen else s[:maxlen - 3] + "..."


def _bar(count):
    """Scale a bar so that large counts still fit inside the box."""
    if count <= 0:
        return ""
    filled = max(1, min(count, BAR_MAX))
    return "█" * filled


def _data_row(label, count, show_bar=True):
    bar = _bar(count) if show_bar else ""
    return f"║  {label:<14}{count:>8}  {bar:<{BAR_AREA}}║"


def _print_summary_single(source, unique_counts, unique_total):
    """Final detection summary — single stream."""
    name = _trunc(os.path.basename(source), INNER - 14)
    print()
    print("╔" + "═" * INNER + "╗")
    print(f"║{'  DETECTION SUMMARY':^{INNER}}║")
    print("╠" + "═" * INNER + "╣")
    print(f"║  Source : {name:<{INNER - 12}}║")
    print("╟" + "─" * INNER + "╢")
    print(f"║  {'Vehicle':<14}{'Count':>8}  {'':>{BAR_AREA}}║")
    print("╟" + "─" * INNER + "╢")
    for vname, count in unique_counts.items():
        print(_data_row(vname, count))
    print("╟" + "─" * INNER + "╢")
    print(_data_row("TOTAL", unique_total, show_bar=False))
    print("╚" + "═" * INNER + "╝")
    print()


def _print_signal_table_multi(active_states):
    """
    Print the 'ALL CAMERAS' signal table.
    Called only from the main thread every PRINT_INTERVAL seconds.
    """
    print()
    print("┌" + "─" * INNER + "┐")
    print(f"│{'  \U0001f6a6  SIGNAL UPDATE — ALL CAMERAS':^{INNER}}│")
    print("├" + "─" * INNER + "┤")
    # Column header — fixed widths: Cam=8 Vehicles=10 Density=11 GreenTime=11 Breakdown=rest
    BD_W = INNER - 44   # width for breakdown column
    print(f"│  {'Cam':<8}{'Vehicles':>10}{'Density':>11}{'Green Time':>11}  {'Breakdown':<{BD_W}}│")
    print("├" + "─" * INNER + "┤")
    for st in active_states:
        total, density, green_time = st.signal_calc.get_signal_data(st.live_counts)
        bd = " ".join(f"{k[0]}:{v}" for k, v in st.live_counts.items() if v > 0) or "—"
        bd = _trunc(bd, BD_W)
        gt_str = f"{green_time}s"
        cam_label = f"Cam {st.idx + 1}"
        print(f"│  {cam_label:<8}{total:>10}{density:>11}{gt_str:>11}  {bd:<{BD_W}}│")
    print("└" + "─" * INNER + "┘")


def _print_summary_multi(active_states):
    """Final detection summary — one section per camera + combined totals."""
    all_totals  = {name: 0 for name in TARGET_CLASSES.values()}
    grand_total = 0

    print()
    print("╔" + "═" * INNER + "╗")
    print(f"║{'  DETECTION SUMMARY — ALL CAMERAS':^{INNER}}║")

    for i, st in enumerate(active_states):
        name = _trunc(os.path.basename(st.source), INNER - 16)
        cam_line = f"  Camera {st.idx + 1}  ·  {name}"

        print("╠" + "═" * INNER + "╣")
        print(f"║{cam_line:<{INNER}}║")
        print("╟" + "─" * INNER + "╢")
        print(f"║  {'Vehicle':<14}{'Count':>8}  {'':>{BAR_AREA}}║")
        print("╟" + "─" * INNER + "╢")

        for vname, count in st.unique_counts.items():
            print(_data_row(vname, count))
            all_totals[vname] += count

        grand_total += st.unique_total
        print("╟" + "─" * INNER + "╢")
        print(_data_row("TOTAL", st.unique_total, show_bar=False))

    # Combined totals
    print("╠" + "═" * INNER + "╣")
    print(f"║{'  COMBINED TOTAL — ALL CAMERAS':^{INNER}}║")
    print("╟" + "─" * INNER + "╢")
    print(f"║  {'Vehicle':<14}{'Count':>8}  {'':>{BAR_AREA}}║")
    print("╟" + "─" * INNER + "╢")
    for vname, count in all_totals.items():
        print(_data_row(vname, count))
    print("╟" + "─" * INNER + "╢")
    print(_data_row("GRAND TOTAL", grand_total, show_bar=False))
    print("╚" + "═" * INNER + "╝")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Single-stream detection (original behaviour, unchanged)
# ──────────────────────────────────────────────────────────────────────────────

def run_detection(source):
    """Run vehicle detection and tracking on a single video source."""
    print(f"  Device: {'GPU (' + torch.cuda.get_device_name(0) + ')' if DEVICE == 0 else 'CPU'}")
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        sys.exit(1)

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale     = DISPLAY_WIDTH / orig_w
    display_h = int(orig_h * scale)

    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Cannot read first frame.")
        sys.exit(1)

    roi_polygon = select_roi(first_frame, DISPLAY_WIDTH, display_h)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH, display_h)

    track_class_history = defaultdict(lambda: defaultdict(int))
    track_majority  = {}
    unique_counts   = {name: 0 for name in TARGET_CLASSES.values()}
    unique_total    = 0
    signal_calc     = SignalCalculator(silent=False)   # prints every PRINT_INTERVAL s

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream.")
            break

        results = model.track(
            frame,
            classes=list(TARGET_CLASSES.keys()),
            conf=MIN_CONFIDENCE,
            tracker=TRACKER_CONFIG,
            persist=True,
            verbose=False,
            device=DEVICE,
        )

        live_counts = {name: 0 for name in TARGET_CLASSES.values()}
        font_scale  = min(0.8, max(0.35, (orig_w / 1280) * 0.4))
        thickness   = max(1, int(round(font_scale * 2)))

        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
            for box in boxes:
                cls_id    = int(box.cls[0])
                conf      = float(box.conf[0])
                track_id  = int(box.id[0])
                raw_label = TARGET_CLASSES.get(cls_id)
                if raw_label is None:
                    continue
                if conf < CONFIDENCE_THRESHOLDS.get(cls_id, MIN_CONFIDENCE):
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if roi_polygon is not None and not is_inside_roi(cx, cy, roi_polygon):
                    continue

                track_class_history[track_id][raw_label] += 1
                voted_label   = max(track_class_history[track_id], key=track_class_history[track_id].get)
                voted_cls_id  = next(k for k, v in TARGET_CLASSES.items() if v == voted_label)

                prev_label = track_majority.get(track_id)
                if prev_label is None:
                    track_majority[track_id] = voted_label
                    unique_counts[voted_label] += 1
                    unique_total += 1
                elif prev_label != voted_label:
                    unique_counts[prev_label] -= 1
                    unique_counts[voted_label] += 1
                    track_majority[track_id] = voted_label

                live_counts[voted_label] += 1

                color = CLASS_COLORS[voted_cls_id]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"ID:{track_id} {voted_label} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                cv2.putText(frame, text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

        frame_str = " | ".join(f"{k}: {v}" for k, v in live_counts.items())
        print(f"\r[LIVE] {frame_str} | Unique: {unique_total}    ", end="", flush=True)

        signal_calc.update(live_counts)   # prints signal box every PRINT_INTERVAL s

        if roi_polygon is not None:
            cv2.polylines(frame, [roi_polygon], True, (0, 255, 0), 2)

        display_frame = cv2.resize(frame, (DISPLAY_WIDTH, display_h))
        cv2.imshow(WINDOW_TITLE, display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    print()
    cap.release()
    cv2.destroyAllWindows()
    _print_summary_single(source, unique_counts, unique_total)


# ──────────────────────────────────────────────────────────────────────────────
# Multi-stream detection — 4 videos, 2×2 grid
# ──────────────────────────────────────────────────────────────────────────────

CELL_W = 640
CELL_H = 360


class _StreamState:
    """All mutable state for one video stream."""

    def __init__(self, idx, source, roi_polygon):
        self.idx         = idx
        self.source      = source
        self.roi_polygon = roi_polygon
        self.model       = YOLO(MODEL_PATH)

        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"[ERROR] Cannot open: {source}")

        self.orig_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.orig_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.track_class_history = defaultdict(lambda: defaultdict(int))
        self.track_majority = {}
        self.unique_counts  = {name: 0 for name in TARGET_CLASSES.values()}
        self.unique_total   = 0
        self.live_counts    = {name: 0 for name in TARGET_CLASSES.values()}

        # silent=True → worker thread NEVER prints; main thread owns all output
        self.signal_calc = SignalCalculator(silent=True)

        self.latest_frame = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        self.frame_lock   = threading.Lock()
        self.done         = False


def _stream_worker(state: _StreamState, stop_event: threading.Event):
    """Worker thread: detection + tracking for one stream. No printing allowed."""
    font_scale = min(0.8, max(0.35, (state.orig_w / 1280) * 0.4))
    thickness  = max(1, int(round(font_scale * 2)))

    while not stop_event.is_set():
        ret, frame = state.cap.read()
        if not ret:
            state.done = True
            break

        results = state.model.track(
            frame,
            classes=list(TARGET_CLASSES.keys()),
            conf=MIN_CONFIDENCE,
            tracker=TRACKER_CONFIG,
            persist=True,
            verbose=False,
            device=DEVICE,
        )

        live_counts = {name: 0 for name in TARGET_CLASSES.values()}

        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
            for box in boxes:
                cls_id    = int(box.cls[0])
                conf      = float(box.conf[0])
                track_id  = int(box.id[0])
                raw_label = TARGET_CLASSES.get(cls_id)
                if raw_label is None:
                    continue
                if conf < CONFIDENCE_THRESHOLDS.get(cls_id, MIN_CONFIDENCE):
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if state.roi_polygon is not None and not is_inside_roi(cx, cy, state.roi_polygon):
                    continue

                state.track_class_history[track_id][raw_label] += 1
                voted_label  = max(state.track_class_history[track_id],
                                   key=state.track_class_history[track_id].get)
                voted_cls_id = next(k for k, v in TARGET_CLASSES.items() if v == voted_label)

                prev_label = state.track_majority.get(track_id)
                if prev_label is None:
                    state.track_majority[track_id] = voted_label
                    state.unique_counts[voted_label] += 1
                    state.unique_total += 1
                elif prev_label != voted_label:
                    state.unique_counts[prev_label] -= 1
                    state.unique_counts[voted_label] += 1
                    state.track_majority[track_id] = voted_label

                live_counts[voted_label] += 1

                color = CLASS_COLORS[voted_cls_id]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"ID:{track_id} {voted_label} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                cv2.putText(frame, text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

        state.live_counts = live_counts
        # update internal timer only — silent=True means no printing
        state.signal_calc.update(live_counts)

        if state.roi_polygon is not None:
            cv2.polylines(frame, [state.roi_polygon], True, (0, 255, 0), 2)

        cv2.putText(frame, f"Cam {state.idx + 1}", (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        cell = cv2.resize(frame, (CELL_W, CELL_H))
        with state.frame_lock:
            state.latest_frame = cell


def _build_grid(states):
    """Stitch 4 cell frames into a 2×2 grid."""
    cells = []
    for st in states:
        with st.frame_lock:
            cells.append(st.latest_frame.copy())
    top = np.hstack([cells[0], cells[1]])
    bot = np.hstack([cells[2], cells[3]])
    return np.vstack([top, bot])


def run_detection_multi(sources):
    """
    Run vehicle detection on 2–4 video sources simultaneously.
    Phase 1 — ROI selection: each video fullscreen, one by one.
    Phase 2 — Detection:     parallel worker threads, one per stream.
    Phase 3 — Display:       main thread shows live 2×2 grid + signal table.
    """
    n = len(sources)
    if n < 1 or n > 4:
        print(f"[ERROR] Expected 2–4 video paths, but received {n}: {sources}")
        print("        TIP: Wrap paths containing spaces in double-quotes.")
        sys.exit(1)

    # Pad to exactly 4 cells by repeating the last real source
    padded = list(sources)
    while len(padded) < 4:
        padded.append(padded[-1])

    print(f"  Device: {'GPU (' + torch.cuda.get_device_name(0) + ')' if DEVICE == 0 else 'CPU'}")
    print(f"  {n} video(s) — 2×2 grid mode\n")

    # ── Phase 1: Sequential fullscreen ROI selection ──────────────────────────
    rois = []
    for idx in range(n):
        src = padded[idx]
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open: {src}")
            sys.exit(1)

        orig_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        display_h = int(orig_h * (DISPLAY_WIDTH / orig_w))

        ret, first_frame = cap.read()
        cap.release()
        if not ret:
            print(f"[ERROR] Cannot read first frame: {src}")
            sys.exit(1)

        print(f"[ROI] Camera {idx + 1} of {n}: {src}")
        print("      Left-click: add point | Right-click: undo | ENTER: confirm | ESC: skip\n")

        banner = first_frame.copy()
        cv2.putText(banner,
                    f"Camera {idx + 1} / {n}  -  ENTER to confirm  |  ESC to skip ROI",
                    (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)

        roi = select_roi(banner, DISPLAY_WIDTH, display_h)
        rois.append(roi)
        print(f"      Camera {idx + 1} ROI {'set' if roi is not None else 'skipped (full frame)'}\n")

    # Duplicate last ROI for any padded cells
    while len(rois) < 4:
        rois.append(rois[-1])

    # ── Phase 2: Init states & launch threads ─────────────────────────────────
    states = [_StreamState(idx, padded[idx], rois[idx]) for idx in range(4)]

    stop_event = threading.Event()
    threads = [
        threading.Thread(target=_stream_worker, args=(st, stop_event), daemon=True)
        for st in states
    ]
    for t in threads:
        t.start()

    # ── Phase 3: Main thread — grid display + signal table ────────────────────
    grid_title = "Urban Eye - Live 2x2 Grid  (Q to quit)"
    cv2.namedWindow(grid_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(grid_title, CELL_W * 2, CELL_H * 2)

    last_signal_print = time.time()

    try:
        while True:
            cv2.imshow(grid_title, _build_grid(states))

            parts = [f"Cam{st.idx+1}:{sum(st.live_counts.values())}v"
                     for st in states[:n]]
            print(f"\r[LIVE] {' | '.join(parts)}    ", end="", flush=True)

            # Signal table — main thread only, every PRINT_INTERVAL seconds
            now = time.time()
            if now - last_signal_print >= PRINT_INTERVAL:
                last_signal_print = now
                print()   # newline after the \r LIVE line
                _print_signal_table_multi(states[:n])

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # Stop when all *real* streams (not padded duplicates) are done
            if all(states[i].done for i in range(n)):
                print("\n[INFO] All streams finished.")
                break

    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=5)
        for st in states:
            st.cap.release()
        cv2.destroyAllWindows()

    # ── Final summary — only the n real streams ────────────────────────────────
    _print_summary_multi(states[:n])


# ──────────────────────────────────────────────────────────────────────────────
# Direct script entry
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vehicle_detection.py <video1> [video2 video3 video4]")
        sys.exit(1)
    srcs = sys.argv[1:]
    if len(srcs) == 1:
        run_detection(srcs[0])
    else:
        run_detection_multi(srcs)
