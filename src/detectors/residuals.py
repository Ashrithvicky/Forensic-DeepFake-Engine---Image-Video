import os, joblib
import numpy as np
import cv2
from typing import List, Dict

MODEL_PATH = os.environ.get("RESIDUALS_MODEL", "models/residuals_gb_demo.pkl")


def highpass_residual(img_bgr):
    """Extract high-frequency residuals to expose blending artifacts."""
    blur = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    return cv2.subtract(img_bgr, blur)


def dct_block_stats_fast(gray_img):
    """Fast DCT features to capture compression differences."""
    small = cv2.resize(gray_img, (32, 32))
    small = small.astype(np.float32)
    d = cv2.dct(small)
    return np.array([d.mean(), d.std()])


class ResidualsDetector:
    def __init__(self, device="cpu", model_path=None):
        self.device = device
        self.model_path = model_path or MODEL_PATH
        self.model = None

    def warmup(self):
        """Load pretrained model if available."""
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
        else:
            self.model = None

    def extract_feature(self, img):
        """Extract DCT, energy, and histogram features."""
        res = highpass_residual(img)
        gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
        energy = float(np.mean(np.abs(res)))
        dct_feat = dct_block_stats_fast(gray)
        chans = cv2.split(img)
        hist_feats = []
        for c in chans:
            h = cv2.calcHist([c], [0], None, [16], [0, 256]).flatten()
            h = h / (h.sum() + 1e-9)
            hist_feats.extend(h.tolist())
        feat = np.concatenate(([energy], dct_feat, hist_feats))
        return feat

    def run(self, frames: List[np.ndarray]) -> Dict[str, float]:
        if self.model is None:
            self.warmup()
        feats = [self.extract_feature(f) for f in frames]
        feats = np.vstack(feats)

        # If model present, predict; else use heuristic energy normalization
        if self.model is not None:
            probs = self.model.predict_proba(feats)[:, 1]
            fake_prob = float(np.mean(probs))
        else:
            energies = feats[:, 0]
            # Normalize energy to [0,1] empirically (tuned scale factor)
            fake_prob = float(np.clip(np.mean(energies) / 5.0, 0, 1))

        return {
            "residual_fake_prob": fake_prob,
            "residual_energy": float(np.mean(feats[:, 0])),
        }
