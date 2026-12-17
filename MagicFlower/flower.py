"""Flower animation state and drawing logic."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from animation import SmoothValue


@dataclass
class Flower:
    """Animated flower whose bloom and growth are controlled independently."""

    origin: tuple[int, int] = (640, 690)
    max_stem_height: int = 360
    petal_count: int = 10
    bloom: SmoothValue = field(default_factory=lambda: SmoothValue(0.25, speed=9.0))
    growth: SmoothValue = field(default_factory=lambda: SmoothValue(0.4, speed=7.5))

    def update(self, bloom_target: float, growth_target: float, dt: float) -> None:
        """Smoothly update bloom and growth animation values."""
        self.bloom.update(bloom_target, dt)
        self.growth.update(growth_target, dt)

    def draw(self, frame: cv2.typing.MatLike) -> None:
        """Draw the animated stem, petals, and center onto the frame."""
        frame_height, frame_width = frame.shape[:2]
        base_x = frame_width // 2
        base_y = frame_height - 30
        self.origin = (base_x, base_y)

        stem_height = int(100 + self.max_stem_height * self.growth.value)
        center = (base_x, max(80, base_y - stem_height))

        self._draw_stem(frame, self.origin, center)
        self._draw_leaves(frame, self.origin, center)
        self._draw_petals(frame, center)
        self._draw_center(frame, center)

    def _draw_stem(self, frame: cv2.typing.MatLike, base: tuple[int, int], top: tuple[int, int]) -> None:
        """Draw a green animated curved stem."""
        growth = self.growth.value
        sway = math.sin(growth * math.pi) * 28
        control = ((base[0] + top[0]) // 2 + int(sway), (base[1] + top[1]) // 2)

        points: list[tuple[int, int]] = []
        for index in range(24):
            t = index / 23.0
            x = int((1 - t) ** 2 * base[0] + 2 * (1 - t) * t * control[0] + t**2 * top[0])
            y = int((1 - t) ** 2 * base[1] + 2 * (1 - t) * t * control[1] + t**2 * top[1])
            points.append((x, y))

        thickness = max(6, int(10 + growth * 10))
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, (35, 150, 55), thickness, cv2.LINE_AA)
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, (75, 210, 95), max(2, thickness // 3), cv2.LINE_AA)

    def _draw_leaves(self, frame: cv2.typing.MatLike, base: tuple[int, int], top: tuple[int, int]) -> None:
        """Draw two leaves that scale with the flower growth."""
        growth = self.growth.value
        if growth < 0.08:
            return

        stem_mid_y = int(base[1] - (base[1] - top[1]) * 0.45)
        leaf_scale = 0.45 + growth * 0.85
        for side in (-1, 1):
            anchor = (base[0] + side * 8, stem_mid_y + side * 12)
            tip = (int(anchor[0] + side * 95 * leaf_scale), int(anchor[1] - 35 * leaf_scale))
            upper = (int(anchor[0] + side * 42 * leaf_scale), int(anchor[1] - 55 * leaf_scale))
            lower = (int(anchor[0] + side * 50 * leaf_scale), int(anchor[1] + 22 * leaf_scale))
            leaf = np.array([anchor, upper, tip, lower], dtype=np.int32)
            cv2.fillPoly(frame, [leaf], (45, 170, 70), cv2.LINE_AA)
            cv2.polylines(frame, [leaf], True, (25, 120, 45), 2, cv2.LINE_AA)

    def _draw_petals(self, frame: cv2.typing.MatLike, center: tuple[int, int]) -> None:
        """Draw animated pink petals around the flower center."""
        bloom = self.bloom.value
        growth = self.growth.value
        petal_length = int(28 + 72 * bloom + 20 * growth)
        petal_width = int(12 + 26 * bloom)
        orbit_radius = int(10 + 28 * bloom)

        for index in range(self.petal_count):
            angle = (math.tau / self.petal_count) * index - math.pi / 2
            petal_center = (
                int(center[0] + math.cos(angle) * orbit_radius),
                int(center[1] + math.sin(angle) * orbit_radius),
            )

            axes = (max(4, petal_width), max(8, petal_length))
            rotation = math.degrees(angle) + 90
            color_shift = int(30 * math.sin(index * 1.7))
            color = (185 + color_shift // 3, 95, 245)
            cv2.ellipse(frame, petal_center, axes, rotation, 0, 360, color, -1, cv2.LINE_AA)
            cv2.ellipse(frame, petal_center, axes, rotation, 0, 360, (155, 65, 210), 2, cv2.LINE_AA)

    def _draw_center(self, frame: cv2.typing.MatLike, center: tuple[int, int]) -> None:
        """Draw the yellow center of the flower."""
        radius = int(18 + 16 * self.bloom.value + 6 * self.growth.value)
        cv2.circle(frame, center, radius, (35, 190, 245), -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius, (20, 135, 215), 2, cv2.LINE_AA)
        cv2.circle(frame, (center[0] - radius // 4, center[1] - radius // 4), max(3, radius // 5), (120, 235, 255), -1, cv2.LINE_AA)
