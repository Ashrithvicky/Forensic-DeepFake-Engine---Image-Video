from abc import ABC, abstractmethod

class DetectorOutput:
    def __init__(self, prob, confidence, reason):
        self.prob = prob              # float | None
        self.confidence = confidence  # float [0,1]
        self.reason = reason          # str

class BaseDetector(ABC):
    def __init__(self, device="cpu"):
        self.device = device
    @abstractmethod
    def run(self, data) -> DetectorOutput:
        pass
