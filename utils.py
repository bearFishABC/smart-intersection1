"""Small shared utilities (FPS counter, formatting helpers)."""

from __future__ import annotations

import time
from typing import Optional


class FPSCounter:
    """Compute a smoothed FPS estimate over a moving time window."""

    def __init__(self, averaging_window: float = 1.0) -> None:
        self.averaging_window = averaging_window
        self._window_start = time.perf_counter()
        self._frame_count = 0
        self._fps = 0.0

    def update(self) -> float:
        """Update the counter and return the current FPS estimate."""

        self._frame_count += 1
        now = time.perf_counter()
        elapsed = now - self._window_start

        if elapsed >= self.averaging_window:
            self._fps = self._frame_count / max(elapsed, 1e-6)
            self._frame_count = 0
            self._window_start = now

        return self._fps


def format_distance(distance_cm: Optional[float]) -> str:
    """Format an optional distance in cm for UI/console output."""

    if distance_cm is None:
        return "N/A"
    return f"{distance_cm:.1f} cm"
