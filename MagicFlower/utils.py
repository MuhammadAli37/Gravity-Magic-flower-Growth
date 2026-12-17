"""General utility functions used across MagicFlower."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


def distance(point_a: tuple[int, int], point_b: tuple[int, int]) -> float:
    """Return Euclidean distance between two screen-space points."""
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def normalize_distance(value: float, minimum: float = 20.0, maximum: float = 220.0) -> float:
    """Map thumb-index distance into a normalized 0..1 animation control value."""
    if maximum <= minimum:
        return 0.0
    normalized = (value - minimum) / (maximum - minimum)
    return max(0.0, min(1.0, normalized))


@dataclass
class FPSCounter:
    """Tracks frames per second using a smoothed rolling estimate."""

    fps: float = 0.0
    _last_time: float = time.perf_counter()

    def update(self) -> float:
        """Update and return the current smoothed FPS value."""
        now = time.perf_counter()
        elapsed = max(1e-6, now - self._last_time)
        self._last_time = now
        instant_fps = 1.0 / elapsed
        self.fps = instant_fps if self.fps == 0.0 else self.fps * 0.9 + instant_fps * 0.1
        return self.fps
