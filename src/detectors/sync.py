import cv2
import numpy as np
from typing import List
from src.detectors.base import BaseDetector, DetectorOutput


class LipSyncDetector(BaseDetector):
    def __init__(self, device="cpu"):
        self.device = device

    def run(self, frames: List[np.ndarray]) -> DetectorOutput:
        if len(frames) < 10:
            return DetectorOutput(None, 0.0, "insufficient_frames")

        diffs = []
        for i in range(1, len(frames)):
            mouth_prev = frames[i - 1][80:160, 60:160]
            mouth_curr = frames[i][80:160, 60:160]
            diff = cv2.absdiff(mouth_prev, mouth_curr)
            diffs.append(np.mean(diff))

        motion = float(np.var(diffs))

        # Deepfakes often show LOW mouth dynamics
        prob = 1.0 if motion < 1.5 else 0.0
        confidence = float(np.clip(len(frames) / 25.0, 0.4, 1.0))

        return DetectorOutput(
            prob=prob,
            confidence=confidence,
            reason="lip_motion_variance"
        )
