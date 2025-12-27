import numpy as np
import cv2
from typing import List, Dict

class FlowDetector:
    def __init__(self, device='cpu'):
        self.device = device

    def run(self, frames: List[np.ndarray]) -> Dict[str, float]:
        if len(frames) < 2:
            return {'flow_mean': 0.0}
        mags = []
        for i in range(len(frames)-1):
            f1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            f2 = cv2.cvtColor(frames[i+1], cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
            mags.append(float(np.mean(mag)))
        return {'flow_mean': float(np.mean(mags))}