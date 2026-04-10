"""
Urban Eye — Vision-Based Automated Traffic Optimization

Usage:
  Single video : python main.py <video_path>
  Multi  video : python main.py <video1> <video2> <video3> <video4>
"""

import sys
from detection.vehicle_detection import run_detection, run_detection_multi


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <video_path> [video2 video3 video4]")
        print("NOTE: Wrap any path that contains spaces in double-quotes.")
        sys.exit(1)

    sources = sys.argv[1:]

    if len(sources) == 1:
        run_detection(sources[0])
    else:
        run_detection_multi(sources)


if __name__ == "__main__":
    main()
