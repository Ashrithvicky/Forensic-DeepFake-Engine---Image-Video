from src.detectors.base import BaseDetector, DetectorOutput
from src.audio.features import extract_audio_features

class AudioDetector(BaseDetector):
    def __init__(self, device="cpu"):
        super().__init__(device)
    def run(self, wav_path):
        feats = extract_audio_features(wav_path)

        if feats is None:
            return DetectorOutput(None, 0.0, "audio_too_short")

        mfcc_var = feats["mfcc_var"]

        prob = 1.0 if mfcc_var < 30 else 0.0
        confidence = min(1.0, abs(mfcc_var - 30) / 30)

        return DetectorOutput(
            prob=prob,
            confidence=round(confidence, 3),
            reason="audio_mfcc_variance"
        )
