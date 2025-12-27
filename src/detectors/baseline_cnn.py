import os
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from typing import List, Dict

# Simple registry pattern (a real project uses detectors_registry module)
DETECTORS = {}

def register_detector(name):
    def _wrap(cls):
        DETECTORS[name] = cls
        return cls
    return _wrap


@register_detector('baseline_cnn')
class BaselineCNN:
    def __init__(self, device='cpu', num_classes=2):
        self.device = device
        self.num_classes = num_classes
        self.model = None
        self.weights_path = "models/baseline_cnn.pth"  # 🔹 Path to your trained model
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def warmup(self):
        # Build model (EfficientNet-B0 backbone)
        backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, self.num_classes)
        )
        self.model = backbone.to(self.device)

        # 🔹 Load trained weights if available
        if os.path.exists(self.weights_path):
            print(f"[INFO] Loading fine-tuned weights from {self.weights_path}")
            state_dict = torch.load(self.weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
        else:
            print("[WARNING] No trained weights found! Using pretrained ImageNet weights.")

        self.model.eval()

    def run(self, frames: List[np.ndarray]) -> Dict[str, float]:
        # frames: list of face-crops (H,W,3) uint8
        if self.model is None:
            self.warmup()
        X = torch.stack([self.transform(f) for f in frames]).to(self.device)
        with torch.no_grad():
            logits = self.model(X)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # prob of class 1 = fake
        return {'baseline_fake_prob': float(np.mean(probs))}
