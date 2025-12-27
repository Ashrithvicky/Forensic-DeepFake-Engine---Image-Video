import os
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from typing import List
from src.detectors.base import BaseDetector, DetectorOutput


class BaselineCNN(BaseDetector):
    def __init__(self, device="cpu", num_classes=2):
        super().__init__(device)
        self.device = device
        self.num_classes = num_classes
        self.model = None
        self.weights_path = "models/baseline_cnn.pth"

        self.transform = transforms.Compose([
            
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def warmup(self):
        backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, self.num_classes)
        )

        self.model = backbone.to(self.device)

        if os.path.exists(self.weights_path):
            state = torch.load(self.weights_path, map_location=self.device)
            self.model.load_state_dict(state, strict=False)
        else:
            print("[WARN] Using ImageNet weights — not fine-tuned")

        self.model.eval()

    def run(self, frames: List[np.ndarray]) -> DetectorOutput:
        if not frames:
            return DetectorOutput(
                prob=None,
                confidence=0.0,
                reason="no_faces_detected"
            )

        if self.model is None:
            self.warmup()

        X = torch.stack([self.transform(f) for f in frames]).to(self.device)

        with torch.no_grad():
            logits = self.model(X)
            probs = torch.softmax(logits, dim=1)[:, 1]

        mean_prob = probs.mean().item()
        std_prob = probs.std().item()

        # Confidence heuristic: low variance → higher trust
        confidence = max(0.0, min(1.0, 1.0 - std_prob))

        return DetectorOutput(
            prob=round(mean_prob, 3),
            confidence=round(confidence, 3),
            reason="cnn_face_classification"
        )
