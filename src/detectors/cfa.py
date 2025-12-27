# cfa.py
import cv2
import numpy as np
from src.detectors.base import DetectorOutput

class CFADetector:
    def __init__(self, device="cpu"):
        self.device = device
        
    def normalize_image(self, img):
        """Normalize image for consistent analysis"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        
        # Convert to uint8 for OpenCV operations
        if gray.dtype != np.uint8:
            if gray.max() <= 1.0:  # Float image [0, 1]
                gray = (gray * 255).astype(np.uint8)
            else:
                gray = gray.astype(np.uint8)
        
        # Apply CLAHE for better contrast normalization
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        return gray
    
    def calculate_cfa_consistency(self, img):
        """Calculate CFA pattern consistency score"""
        if len(img.shape) == 3:
            # Analyze each channel separately for Bayer pattern
            b, g, r = cv2.split(img)
            channels = [b, g, r]
        else:
            channels = [img]
        
        pattern_scores = []
        for channel in channels:
            # Ensure channel is uint8
            if channel.dtype != np.uint8:
                channel = channel.astype(np.uint8)
            
            # Calculate variance of Laplacian (focus measure)
            lap = cv2.Laplacian(channel, cv2.CV_64F)
            variance = np.var(lap)
            
            # Real cameras have consistent variance across similar regions
            h, w = channel.shape
            quarter_h, quarter_w = h // 4, w // 4
            
            region_variances = []
            for i in range(4):
                for j in range(4):
                    y1, y2 = i*quarter_h, (i+1)*quarter_h
                    x1, x2 = j*quarter_w, (j+1)*quarter_w
                    if y2 <= h and x2 <= w and (y2 - y1) > 0 and (x2 - x1) > 0:
                        region = channel[y1:y2, x1:x2]
                        if region.size > 100:  # Minimum region size
                            region_lap = cv2.Laplacian(region, cv2.CV_64F)
                            region_var = np.var(region_lap)
                            region_variances.append(region_var)
            
            if len(region_variances) > 1:
                # Consistency score: low std dev = more consistent (real camera)
                consistency = 1.0 / (1.0 + np.std(region_variances))
                pattern_scores.append(consistency)
        
        return np.mean(pattern_scores) if pattern_scores else 0.5
    
    def run(self, frames):
        img = frames[0]
        
        # Ensure image is in correct format (BGR if color)
        if len(img.shape) == 3:
            # Convert to BGR if it's RGB
            if img.shape[2] == 3:
                # Check if it's RGB (common from PIL) or BGR (OpenCV)
                # Assuming it might come as RGB from web
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Normalize the image
        normalized = self.normalize_image(img)
        
        # Calculate CFA consistency
        consistency = self.calculate_cfa_consistency(normalized)
        
        # Calculate overall variance
        # Ensure it's uint8 before Laplacian
        if normalized.dtype != np.uint8:
            normalized = normalized.astype(np.uint8)
        lap = cv2.Laplacian(normalized, cv2.CV_64F)
        variance = np.var(lap)
        
        # Combined analysis:
        # Real images: medium variance + high consistency
        # Fake images: either very low variance (blurry) or very high variance (oversharpened) + low consistency
        
        # Probability calculation based on multiple factors
        variance_factor = np.clip((variance - 8) / 16, 0, 1)  # Normalize variance to [0,1]
        consistency_factor = consistency
        
        # Combined probability
        # Lower consistency = more likely fake
        # Extreme variance values (very low or very high) = more likely fake
        if variance < 4:  # Very blurry
            prob_fake = 0.8 * (1.0 - consistency_factor) + 0.2
        elif variance > 20:  # Oversharpened
            prob_fake = 0.7 * (1.0 - consistency_factor) + 0.3
        else:  # Natural range
            prob_fake = 0.3 * (1.0 - consistency_factor)
        
        # Adjust probability based on variance pattern
        prob_fake = np.clip(prob_fake, 0.05, 0.95)
        
        # Calculate confidence based on how clear the signals are
        confidence = 0.6
        if variance < 3 or variance > 25:
            confidence += 0.2  # Very clear case
        if consistency < 0.3 or consistency > 0.8:
            confidence += 0.1  # Clear consistency pattern
        
        confidence = np.clip(confidence, 0.3, 0.95)
        
        return DetectorOutput(
            prob=float(prob_fake),
            confidence=float(confidence),
            reason=f"cfa_demosaic_pattern (variance={variance:.2f}, consistency={consistency:.2f})"
        )
    
