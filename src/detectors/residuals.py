'''import os
import joblib
import numpy as np
import cv2
from typing import List, Dict

MODEL_PATH = os.environ.get(
    "RESIDUALS_MODEL",
    "models/residuals_gb_demo.pkl"
)


def highpass_residual(img_bgr: np.ndarray) -> np.ndarray:
    """
    Extract high-frequency residuals to expose blending artifacts.
    """
    blur = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    return cv2.subtract(img_bgr, blur)


def dct_block_stats_fast(gray_img: np.ndarray) -> np.ndarray:
    """
    Fast DCT-based statistics capturing compression inconsistencies.
    """
    small = cv2.resize(gray_img, (32, 32))
    small = small.astype(np.float32)
    dct = cv2.dct(small)
    return np.array([dct.mean(), dct.std()])


class ResidualsDetector:
    """
    Residual-based detector to expose GAN blending & compression artifacts.
    """

    def __init__(self, device="cpu", model_path: str | None = None):
        self.device = device
        self.model_path = model_path or MODEL_PATH
        self.model = None

    def warmup(self):
        """
        Load pretrained gradient boosting model if available.
        """
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
        else:
            self.model = None

    def extract_feature(self, img: np.ndarray) -> np.ndarray:
        """
        Extract residual, DCT, and color histogram features.
        """
        # Ensure spatial consistency
        img = cv2.resize(img, (256, 256))

        residual = highpass_residual(img)
        gray = cv2.cvtColor(residual, cv2.COLOR_BGR2GRAY)

        # Energy of residuals
        energy = float(np.mean(np.abs(residual)))

        # DCT stats
        dct_feat = dct_block_stats_fast(gray)

        # Color histogram features
        hist_feats = []
        for channel in cv2.split(img):
            hist = cv2.calcHist([channel], [0], None, [16], [0, 256]).flatten()
            hist = hist / (hist.sum() + 1e-9)
            hist_feats.extend(hist.tolist())

        feature = np.concatenate(([energy], dct_feat, hist_feats))
        return feature

    def run(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Run residual analysis over multiple frames.
        """
        if self.model is None:
            self.warmup()

        # Require enough frames for stability
        if len(frames) < 5:
            return {
                "residual_fake_prob": None,
                "residual_energy": None
            }

        features = [self.extract_feature(f) for f in frames]
        features = np.vstack(features)

        if self.model is not None:
            # ML-based prediction
            probs = self.model.predict_proba(features)[:, 1]
            fake_prob = float(np.mean(probs))
        else:
            # Heuristic fallback (energy-based)
            energies = features[:, 0]
            fake_prob = float(np.clip(np.mean(energies) / 5.0, 0.0, 1.0))

        return {
            "residual_fake_prob": fake_prob,
            "residual_energy": float(np.mean(features[:, 0]))
        }
'''

import os
import cv2
import joblib
import numpy as np
from typing import List
from src.detectors.base import BaseDetector, DetectorOutput

MODEL_PATH = "models/residuals_gb.pkl"


class ResidualsDetector(BaseDetector):
    def __init__(self, device="cpu"):
        self.device = device
        self.model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

    def run(self, frames: List[np.ndarray]) -> DetectorOutput:
        if len(frames) < 5:
            return DetectorOutput(None, 0.0, "insufficient_frames")

        energies = []

        for img in frames:
            blur = cv2.GaussianBlur(img, (5, 5), 0)
            res = cv2.absdiff(img, blur)
            energies.append(np.mean(res))

        energy = float(np.mean(energies))

        if self.model:
            prob = float(self.model.predict_proba([[energy]])[0][1])
        else:
            # Calibrated fallback
            prob = np.clip((energy - 2.0) / 4.0, 0.0, 1.0)

        confidence = float(np.clip(len(frames) / 30.0, 0.3, 1.0))

        return DetectorOutput(
            prob=prob,
            confidence=confidence,
            reason="residual_energy_consistency"
        )
