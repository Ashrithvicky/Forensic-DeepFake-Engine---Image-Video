# src/core/detectors_registry.py
from src.detectors.baseline_cnn import BaselineCNN
from src.detectors.residuals import ResidualsDetector
from src.detectors.rppg import RPPGDetector

# Register all detectors here
DETECTORS = {
    "baseline_cnn": BaselineCNN,
    "residuals": ResidualsDetector,
    "rppg": RPPGDetector
}
