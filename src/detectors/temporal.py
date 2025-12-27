import cv2
import numpy as np
from src.detectors.base import BaseDetector, DetectorOutput


class TemporalDetector(BaseDetector):
    def __init__(self, device="cpu"):
        super().__init__(device)

    def run(self, frames):
        if len(frames) < 8:
            return DetectorOutput(None, 0.0, "insufficient_frames")

        diffs = []
        for i in range(1, len(frames)):
            diff = cv2.absdiff(frames[i], frames[i - 1])
            diffs.append(np.mean(diff))

        variance = np.var(diffs)

        # low variance = suspicious (deepfake smoothness)
        prob = 1.0 if variance < 1.5 else 0.0
        confidence = min(1.0, variance / 5.0)

        return DetectorOutput(
            prob=round(prob, 3),
            confidence=round(confidence, 3),
            reason="temporal_motion_variance"
        )
