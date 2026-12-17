"""Camera capture utilities for MagicFlower."""

from __future__ import annotations

import cv2


class Camera:
    """Small wrapper around OpenCV webcam capture."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 60) -> None:
        """Open the selected webcam and request a laptop-friendly capture mode."""
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.capture = cv2.VideoCapture(index)

        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open webcam at index {index}.")

        # Request common webcam settings. Cameras may ignore one or more of these.
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)

    def read(self) -> tuple[bool, cv2.typing.MatLike | None]:
        """Read one frame from the webcam."""
        return self.capture.read()

    def release(self) -> None:
        """Release the webcam device."""
        if self.capture is not None:
            self.capture.release()

    def __enter__(self) -> "Camera":
        """Support use in a context manager."""
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Always release the webcam when leaving a context manager."""
        self.release()
