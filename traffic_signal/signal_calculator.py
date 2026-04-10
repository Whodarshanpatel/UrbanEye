"""
Signal Calculator - computes adaptive green time from weighted traffic density.
Formula:  Density   = sum(vehicle_count * PCU weight)
          GreenTime = T_base + (k * Density)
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

_W = 55
_I = _W - 2  


class SignalCalculator:
    """Calculates and periodically prints recommended green signal time."""

    def __init__(self, silent=False):
        self._last_print_time = time.time()
        self._silent = silent

    def calculate_density(self, live_counts):
        """Density = sum(count * PCU weight) for each vehicle type."""
        density = 0
        for vehicle_type, count in live_counts.items():
            weight = PCU_WEIGHTS.get(vehicle_type, 2)
            density += count * weight
        return density

    def calculate_green_time(self, density):
        """GreenTime = T_base + (k * Density), clamped to [MIN, MAX]."""
        if density == 0:
            return MIN_GREEN_TIME
        raw = T_BASE + (K * density)
        return max(MIN_GREEN_TIME, min(math.ceil(raw), MAX_GREEN_TIME))

    def get_signal_data(self, live_counts):
        """Return (total_vehicles, density, green_time) - no side effects."""
        total_vehicles = sum(live_counts.values())
        density        = self.calculate_density(live_counts)
        green_time     = self.calculate_green_time(density)
        return total_vehicles, density, green_time

    def update(self, live_counts):
        """
        Call every frame.
        """
        now = time.time()
        if now - self._last_print_time < PRINT_INTERVAL:
            return
        self._last_print_time = now

        if self._silent:
            return  

        total_vehicles, density, green_time = self.get_signal_data(live_counts)
        breakdown = "  ".join(
            f"{k}: {v}" for k, v in live_counts.items() if v > 0
        )

        print()
        print("+" + "-" * _I + "+")
        print("|" + " [SIGNAL UPDATE]".center(_I) + "|")
        print("+" + "-" * _I + "+")
        print(f"|  {'Vehicles':<12}: {str(total_vehicles):<{_I - 17}}|")
        print(f"|  {'Density':<12}: {str(density) + ' PCU':<{_I - 17}}|")
        if breakdown:
            bd = breakdown if len(breakdown) <= _I - 17 else breakdown[:_I - 20] + "..."
            print(f"|  {'Counts':<12}: {bd:<{_I - 17}}|")
        print("+" + "-" * _I + "+")
        gt_str = str(green_time) + "s"
        print(f"|  {'>> Green Time':<12}: {gt_str:<{_I - 17}}|")
        print("+" + "-" * _I + "+")
