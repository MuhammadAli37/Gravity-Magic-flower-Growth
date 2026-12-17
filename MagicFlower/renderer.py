"""Rendering helpers for overlays, labels, and tracking visualization."""

from __future__ import annotations

import cv2

from hand_tracker import HandData


class Renderer:
    """Draws UI overlays and hand tracking annotations."""

    def __init__(self) -> None:
        """Configure reusable drawing colors."""
        self.left_color = (255, 120, 90)
        self.right_color = (90, 180, 255)
        self.text_color = (255, 255, 255)
        self.shadow_color = (30, 30, 30)

    def draw_hands(self, frame: cv2.typing.MatLike, hands: dict[str, HandData]) -> None:
        """Draw hand landmarks, pinch lines, and labels."""
        for hand in hands.values():
            color = self.left_color if hand.label == "Left" else self.right_color
            self._draw_landmarks(frame, hand, color)
            self._draw_hand_label(frame, hand, color)

    def draw_fps(self, frame: cv2.typing.MatLike, fps: float) -> None:
        """Draw FPS in the top-left corner."""
        text = f"FPS: {fps:04.1f}"
        self._draw_text(frame, text, (16, 34), scale=0.8, color=(80, 255, 120), thickness=2)

    def draw_controls(self, frame: cv2.typing.MatLike, bloom: float, growth: float) -> None:
        """Draw compact bloom and growth meters."""
        origin_x, origin_y = 16, 58
        self._draw_meter(frame, "Bloom", bloom, (origin_x, origin_y), (245, 95, 190))
        self._draw_meter(frame, "Grow", growth, (origin_x, origin_y + 34), (75, 215, 95))

    def _draw_landmarks(self, frame: cv2.typing.MatLike, hand: HandData, color: tuple[int, int, int]) -> None:
        """Draw simple landmark dots and a line between thumb and index fingertips."""
        cv2.line(frame, hand.thumb_tip, hand.index_tip, color, 3, cv2.LINE_AA)
        cv2.circle(frame, hand.thumb_tip, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, hand.index_tip, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, hand.thumb_tip, 4, color, -1, cv2.LINE_AA)
        cv2.circle(frame, hand.index_tip, 4, color, -1, cv2.LINE_AA)

        for point in hand.landmarks:
            cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)

    def _draw_hand_label(self, frame: cv2.typing.MatLike, hand: HandData, color: tuple[int, int, int]) -> None:
        """Draw the required label above each detected hand."""
        x_min, y_min, x_max, _ = hand.bounds
        role = "Bloom" if hand.label == "Left" else "Grow"
        text = f"{hand.label} Hand: {role}"
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        label_x = max(10, min(x_min, frame.shape[1] - text_size[0] - 10))
        label_y = max(32, y_min - 16)

        cv2.rectangle(
            frame,
            (label_x - 8, label_y - text_size[1] - 8),
            (label_x + text_size[0] + 8, label_y + 8),
            color,
            -1,
            cv2.LINE_AA,
        )
        self._draw_text(frame, text, (label_x, label_y), scale=0.7, color=(20, 20, 20), thickness=2, shadow=False)

    def _draw_meter(
        self,
        frame: cv2.typing.MatLike,
        label: str,
        value: float,
        position: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        """Draw one normalized control meter."""
        x, y = position
        width, height = 150, 12
        cv2.putText(frame, label, (x, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.text_color, 1, cv2.LINE_AA)
        bar_x = x + 62
        cv2.rectangle(frame, (bar_x, y), (bar_x + width, y + height), (45, 45, 45), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (bar_x, y), (bar_x + int(width * value), y + height), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (bar_x, y), (bar_x + width, y + height), (230, 230, 230), 1, cv2.LINE_AA)

    def _draw_text(
        self,
        frame: cv2.typing.MatLike,
        text: str,
        position: tuple[int, int],
        scale: float,
        color: tuple[int, int, int],
        thickness: int,
        shadow: bool = True,
    ) -> None:
        """Draw text with a subtle shadow for readability."""
        if shadow:
            cv2.putText(
                frame,
                text,
                (position[0] + 2, position[1] + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                self.shadow_color,
                thickness + 1,
                cv2.LINE_AA,
            )
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
