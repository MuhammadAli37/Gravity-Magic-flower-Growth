"""Interpolation helpers for smooth MagicFlower animations."""

from __future__ import annotations

from dataclasses import dataclass


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    """Clamp a number into the requested range."""
    return max(minimum, min(maximum, value))


def lerp(current: float, target: float, amount: float) -> float:
    """Linearly interpolate from current to target by amount."""
    amount = clamp(amount)
    return current + (target - current) * amount


@dataclass
class SmoothValue:
    """A value that follows a target smoothly over time."""

    value: float = 0.0
    speed: float = 10.0

    def update(self, target: float, dt: float) -> float:
        """Move toward target with frame-rate-independent interpolation."""
        target = clamp(target)
        dt = max(0.0, dt)
        factor = 1.0 - pow(2.718281828, -self.speed * dt)
        self.value = lerp(self.value, target, factor)
        return self.value
