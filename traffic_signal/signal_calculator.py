"""
Signal Calculator — computes adaptive green time from weighted traffic density.
Formula:  Density   = Σ (vehicle_count × PCU weight)
          GreenTime = T_base + (k × Density)
"""

import math
import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    T_BASE, K, MIN_GREEN_TIME, MAX_GREEN_TIME, PRINT_INTERVAL,
    PCU_WEIGHTS,
)


class SignalCalculator:
    """Calculates and periodically prints recommended green signal time."""

    def __init__(self, silent=False):
        self._last_print_time = time.time()
        # silent=True  → never print; used by multi-stream worker threads
        # silent=False → print every PRINT_INTERVAL seconds (single-stream)
        self._silent = silent

    def calculate_density(self, live_counts):
        """Density = Σ (count × PCU weight) for each vehicle type."""
        density = 0
        for vehicle_type, count in live_counts.items():
            weight = PCU_WEIGHTS.get(vehicle_type, 2)
            density += count * weight
        return density

    def calculate_green_time(self, density):
        """GreenTime = T_base + (k × Density), clamped to [MIN, MAX]."""
        raw = T_BASE + (K * density)
        return max(MIN_GREEN_TIME, min(math.ceil(raw), MAX_GREEN_TIME))

    def get_signal_data(self, live_counts):
        """Return (total_vehicles, density, green_time) — no side effects."""
        total_vehicles = sum(live_counts.values())
        density        = self.calculate_density(live_counts)
        green_time     = self.calculate_green_time(density)
        return total_vehicles, density, green_time

    def update(self, live_counts):
        """
        Call every frame.
        - If silent: only updates the internal timer (no output).
        - Otherwise: every PRINT_INTERVAL seconds, prints a signal box.
        """
        now = time.time()
        if now - self._last_print_time < PRINT_INTERVAL:
            return
        self._last_print_time = now

        if self._silent:
            return   # multi-stream workers never print; main thread handles output

        total_vehicles, density, green_time = self.get_signal_data(live_counts)
        breakdown = "  ".join(f"{k}:{v}" for k, v in live_counts.items() if v > 0)

        W = 55
        print()
        print("\u250c" + "\u2500" * (W - 2) + "\u2510")
        print(f"\u2502{'  \U0001f6a6  SIGNAL UPDATE':^{W-2}}\u2502")
        print("\u251c" + "\u2500" * (W - 2) + "\u2524")
        print(f"\u2502  Vehicles : {str(total_vehicles):<{W-16}}\u2502")
        print(f"\u2502  Density  : {str(density) + ' PCU':<{W-16}}\u2502")
        if breakdown:
            print(f"\u2502  Counts   : {breakdown:<{W-16}}\u2502")
        print("\u251c" + "\u2500" * (W - 2) + "\u2524")
        print(f"\u2502  \u279c  Green Time : {str(green_time) + 's':<{W-21}}\u2502")
        print("\u2514" + "\u2500" * (W - 2) + "\u2518")
