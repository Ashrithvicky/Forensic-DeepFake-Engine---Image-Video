from typing import List, Tuple
import numpy as np
import cv2
from PIL import Image

try:
    from facenet_pytorch import MTCNN
except Exception:
    MTCNN = None


class FaceDetector:
    def __init__(self, device='cpu'):
        if MTCNN is None:
            raise RuntimeError('facenet-pytorch is required: pip install facenet-pytorch')
        self.device = device
        self.mtcnn = MTCNN(keep_all=False, device=device)

    def detect_and_align(self, frame: np.ndarray, size: int = 224) -> np.ndarray:
        """Return aligned face crop as numpy array (H,W,3) or None if no face.
        """
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face = self.mtcnn(img)
        if face is None:
            return None
        # face is a tensor HxWx3 in range [0,1]
        face = (face.permute(1, 2, 0).numpy() * 255).astype('uint8')
        # resize to desired
        pil = Image.fromarray(face)
        pil = pil.resize((size, size))
        return np.array(pil)
