"""MediaPipe hand tracking integration for MagicFlower."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp

from utils import distance, normalize_distance


@dataclass
class HandData:
    """Screen-space information for one tracked hand."""

    label: str
    landmarks: list[tuple[int, int]]
    thumb_tip: tuple[int, int]
    index_tip: tuple[int, int]
    pinch_distance: float
    control_value: float
    bounds: tuple[int, int, int, int]


class HandTracker:
    """Tracks left and right hands using MediaPipe Hands."""

    def __init__(
        self,
        max_num_hands: int = 2,
        detection_confidence: float = 0.65,
        tracking_confidence: float = 0.6,
    ) -> None:
        """Initialize MediaPipe Hands with settings tuned for real-time webcam use."""
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=0,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def process(self, frame_bgr: cv2.typing.MatLike) -> dict[str, HandData]:
        """Return detected hands keyed by 'Left' and 'Right'."""
        height, width = frame_bgr.shape[:2]

        # MediaPipe expects RGB frames. Marking the frame read-only can avoid a copy.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands.process(frame_rgb)

        hands: dict[str, HandData] = {}
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return hands

        for landmark_list, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            landmarks = [
                (int(landmark.x * width), int(landmark.y * height))
                for landmark in landmark_list.landmark
            ]

            thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
            index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
            pinch_distance = distance(thumb_tip, index_tip)
            control_value = normalize_distance(pinch_distance)

            xs = [point[0] for point in landmarks]
            ys = [point[1] for point in landmarks]
            bounds = (min(xs), min(ys), max(xs), max(ys))

            hands[label] = HandData(
                label=label,
                landmarks=landmarks,
                thumb_tip=thumb_tip,
                index_tip=index_tip,
                pinch_distance=pinch_distance,
                control_value=control_value,
                bounds=bounds,
            )

        return hands

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.hands.close()

    def __enter__(self) -> "HandTracker":
        """Support use in a context manager."""
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Always release MediaPipe resources when leaving a context manager."""
        self.close()
