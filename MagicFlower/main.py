"""Main application loop for MagicFlower."""

from __future__ import annotations

import time

import cv2

from camera import Camera
from flower import Flower
from hand_tracker import HandTracker
from renderer import Renderer
from utils import FPSCounter


class MagicFlowerApp:
    """Coordinates camera capture, hand tracking, animation, and rendering."""

    def __init__(self) -> None:
        """Create all long-lived app objects."""
        self.camera = Camera(index=0, width=1280, height=720, fps=60)
        self.tracker = HandTracker()
        self.flower = Flower()
        self.renderer = Renderer()
        self.fps_counter = FPSCounter()
        self.previous_time = time.perf_counter()

    def run(self) -> None:
        """Run the real-time webcam application until the user quits."""
        window_name = "MagicFlower"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                success, frame = self.camera.read()
                if not success or frame is None:
                    break

                # Mirror the webcam feed so hand movement feels natural.
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                dt = now - self.previous_time
                self.previous_time = now

                hands = self.tracker.process(frame)
                bloom_target = hands["Left"].control_value if "Left" in hands else self.flower.bloom.value
                growth_target = hands["Right"].control_value if "Right" in hands else self.flower.growth.value

                self.flower.update(bloom_target, growth_target, dt)
                fps = self.fps_counter.update()

                # Draw the flower first, then overlays on top.
                self.flower.draw(frame)
                self.renderer.draw_hands(frame, hands)
                self.renderer.draw_fps(frame, fps)
                self.renderer.draw_controls(frame, self.flower.bloom.value, self.flower.growth.value)

                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        finally:
            self.close()
            cv2.destroyAllWindows()

    def close(self) -> None:
        """Release all external resources."""
        self.tracker.close()
        self.camera.release()


def main() -> None:
    """Application entry point."""
    app = MagicFlowerApp()
    app.run()


if __name__ == "__main__":
    main()
