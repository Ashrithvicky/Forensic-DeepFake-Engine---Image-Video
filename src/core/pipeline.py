import os
import numpy as np
from typing import List
from src.utils.video_utils import extract_frames
from src.utils.face_utils import FaceDetector
from src.core.detectors_registry import DETECTORS


class DeepFakePipeline:
    """Unified DeepFake detection pipeline combining all detectors."""

    def __init__(self, device="cpu"):
        self.device = device
        self.face_detector = FaceDetector(device=device)
        # Dynamically load all detectors
        self.detectors = {k: v(device=device) for k, v in DETECTORS.items()}

    def run_on_video(self, video_path: str, fps: int = 1) -> dict:
        tmp = os.path.join("tmp_frames")
        os.makedirs(tmp, exist_ok=True)

        frames_paths = extract_frames(video_path, tmp, fps=fps)
        per_frame_scores = []

        import cv2
        for p in frames_paths:
            f = cv2.imread(p)
            face = self.face_detector.detect_and_align(f)

            if face is None:
                per_frame_scores.append({})
                continue

            frame_scores = {}
            for name, det in self.detectors.items():
                try:
                    out = det.run([face])
                    for k, v in out.items():
                        frame_scores[f"{name}.{k}"] = v
                except Exception as e:
                    print(f"[WARN] Detector {name} failed: {e}")
            per_frame_scores.append(frame_scores)

        # Aggregate and fuse detector outputs
        agg = self.aggregate_scores(per_frame_scores)
        return agg

    def aggregate_scores(self, per_frame_scores: List[dict]) -> dict:
        """Aggregate frame-level detector outputs into video-level fusion."""
        sums, counts = {}, {}

        for s in per_frame_scores:
            for k, v in s.items():
                if v is not None:
                    sums[k] = sums.get(k, 0.0) + v
                    counts[k] = counts.get(k, 0) + 1

        avg = {
            k: (sums[k] / counts[k]) for k in sums.keys() if counts[k] > 0
        }

        # Weighted fusion strategy
        weights = {
            "baseline_cnn.baseline_fake_prob": 0.6,
            "residuals.residual_fake_prob": 0.25,
            "rppg.rppg_fake_prob": 0.15,
        }

        weighted_sum, total_w = 0.0, 0.0
        for k, v in avg.items():
            if k in weights and v is not None:
                weighted_sum += v * weights[k]
                total_w += weights[k]

        # Fallback mean fusion if weights unavailable
        if total_w == 0:
            detector_probs = [
                v for k, v in avg.items() if k.endswith("_fake_prob") and v is not None
            ]
            final_prob = np.mean(detector_probs) if detector_probs else 0.0
        else:
            final_prob = weighted_sum / total_w

        # === Debug summary ===
        print("\n=== DEBUG: Aggregated Detector Outputs ===")
        for k, v in avg.items():
            print(f"{k:40s} -> {v:.4f}")
        print(f"Final Fused video_fake_prob -> {final_prob:.4f}\n")

        return {"video_fake_prob": float(final_prob), "component_scores": avg}
