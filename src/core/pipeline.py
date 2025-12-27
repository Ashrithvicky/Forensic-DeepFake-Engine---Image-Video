import os
import cv2
import numpy as np

from src.utils.video_utils import extract_frames
from src.utils.face_utils import FaceDetector
from src.core.detectors_registry import DETECTORS
from src.detectors.base import DetectorOutput
from src.core.fusion import fuse
from src.explain.summary import explain
from src.core.confidence import apply_abstention
from src.audio.extractor import extract_audio


FRAME_DETECTORS = {"baseline_cnn", "residuals"}
SEQUENCE_DETECTORS = {"temporal", "sync", "rppg"}
IMAGE_DETECTORS = {"baseline_cnn", "residuals", "fft", "cfa", "jpeg"}


class DeepFakePipeline:
    def __init__(self, device="cpu"):
        self.device = device
        self.face_detector = FaceDetector(device=device)
        self.detectors = {
            name: cls(device=device)
            for name, cls in DETECTORS.items()
        }

    # =========================================================
    # VIDEO MODE
    # =========================================================
    def run_on_video(self, video_path: str, fps: int = 10) -> dict:
        os.makedirs("tmp_frames", exist_ok=True)
        frame_paths = extract_frames(video_path, "tmp_frames", fps=fps)

        faces = []
        for p in frame_paths:
            frame = cv2.imread(p)
            if frame is None:
                continue
            face = self.face_detector.detect_and_align(frame)
            if face is not None:
                faces.append(face)

        if not faces:
            return self._empty("no_faces_detected")

        detector_outputs = {}

        # ---------- Frame-level detectors ----------
        for name in FRAME_DETECTORS:
            det = self.detectors.get(name)
            if not det:
                continue

            probs = []
            for face in faces:
                raw = det.run([face])
                if isinstance(raw, dict):
                    prob = raw.get("baseline_fake_prob") or raw.get("residual_fake_prob")
                else:
                    prob = raw.prob

                if prob is not None:
                    probs.append(prob)

            detector_outputs[name] = (
                DetectorOutput(
                    prob=float(np.mean(probs)),
                    confidence=0.9,
                    reason="frame_level_aggregation"
                ) if probs else DetectorOutput(None, 0.0, "no_valid_frames")
            )

        # ---------- Sequence detectors ----------
        for name in SEQUENCE_DETECTORS:
            det = self.detectors.get(name)
            if det:
                detector_outputs[name] = det.run(faces)

        # ---------- Audio detector ----------
        audio_path = "tmp_audio.wav"
        if extract_audio(video_path, audio_path) and "audio" in self.detectors:
            detector_outputs["audio"] = self.detectors["audio"].run(audio_path)
        else:
            detector_outputs["audio"] = DetectorOutput(None, 0.0, "audio_unavailable")

        return self._finalize(detector_outputs)

    # =========================================================
    # IMAGE MODE
    # =========================================================
    def run_on_image(self, image_path: str) -> dict:
        img = cv2.imread(image_path)
        if img is None:
            return self._empty("invalid_image")

        face = self.face_detector.detect_and_align(img)
        if face is None:
            return self._empty("no_face_detected")

        detector_outputs = {}

        for name in IMAGE_DETECTORS:
            det = self.detectors.get(name)
            if not det:
                continue

            raw = det.run([face])
            detector_outputs[name] = raw

        return self._finalize(detector_outputs)

    # =========================================================
    # HELPERS
    # =========================================================
    def _finalize(self, detector_outputs):
        final = fuse(detector_outputs)
        explanation = explain(detector_outputs) or {}

        return {
            "verdict": apply_abstention(final),
            "score": final.get("score"),
            "confidence": final.get("confidence"),
            "details": explanation,
            "detectors_used": final.get("used_detectors"),
        }

    def _empty(self, reason):
        return {
            "verdict": "INCONCLUSIVE",
            "score": None,
            "confidence": 0.0,
            "details": {"reason": reason},
            "detectors_used": [],
        }
