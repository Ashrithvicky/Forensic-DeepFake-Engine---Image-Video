from collections import OrderedDict

from src.detectors.baseline_cnn import BaselineCNN
from src.detectors.residuals import ResidualsDetector
from src.detectors.temporal import TemporalDetector
from src.detectors.rppg import RPPGDetector
from src.detectors.audio import AudioDetector
from src.detectors.sync import LipSyncDetector
from src.detectors.fft import FFTDetector
from src.detectors.cfa import CFADetector
from src.detectors.jpeg import JPEGDetector



# =========================================================
# DETECTOR REGISTRY (ORDER MATTERS)
# =========================================================
# This order defines:
#  - execution order
#  - explanation order
#  - fusion priority stability
# =========================================================

DETECTORS = OrderedDict([
    # Image + Video
    ("baseline_cnn", BaselineCNN),
    ("residuals", ResidualsDetector),

    # Image-only forensic detectors
    ("fft", FFTDetector),
    ("cfa", CFADetector),
    ("jpeg", JPEGDetector),

    # Video-only detectors
    ("temporal", TemporalDetector),
    ("rppg", RPPGDetector),
    ("sync", LipSyncDetector),
    ("audio", AudioDetector),
])
