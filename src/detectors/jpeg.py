#jpeg.py
import cv2
import numpy as np
from src.detectors.base import DetectorOutput

class JPEGDetector:
    def __init__(self, device="cpu"):
        self.device = device
        
    def detect_block_artifacts(self, image, block_size=8):
        """Detect JPEG block artifacts at multiple scales"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        gray = gray.astype(np.float32)
        h, w = gray.shape
        
        # Function to check artifacts at a given block size
        def check_artifacts_at_scale(block_size):
            artifacts_h = []
            artifacts_v = []
            
            # Horizontal artifacts
            for block_y in range(block_size, h, block_size):
                for offset in [-1, 0, 1]:  # Check pixels near boundary
                    y = block_y + offset
                    if 0 < y < h:
                        # Calculate gradient across boundary
                        left_block = gray[y, :block_size]
                        right_block = gray[y, block_size:2*block_size]
                        if left_block.size > 0 and right_block.size > 0:
                            artifact = np.abs(np.mean(right_block) - np.mean(left_block))
                            artifacts_h.append(artifact)
            
            # Vertical artifacts
            for block_x in range(block_size, w, block_size):
                for offset in [-1, 0, 1]:
                    x = block_x + offset
                    if 0 < x < w:
                        # Calculate gradient across boundary
                        top_block = gray[:block_size, x]
                        bottom_block = gray[block_size:2*block_size, x]
                        if top_block.size > 0 and bottom_block.size > 0:
                            artifact = np.abs(np.mean(bottom_block) - np.mean(top_block))
                            artifacts_v.append(artifact)
            
            if artifacts_h and artifacts_v:
                return np.mean(artifacts_h), np.mean(artifacts_v), len(artifacts_h) + len(artifacts_v)
            return 0, 0, 0
        
        # Check multiple block sizes (JPEG uses 8x8, but also check 4, 16)
        block_sizes = [4, 8, 16, 32]
        results = []
        
        for bs in block_sizes:
            if bs < min(h, w) // 4:  # Ensure block size is reasonable
                h_artifact, v_artifact, count = check_artifacts_at_scale(bs)
                if count > 10:  # Minimum samples
                    results.append({
                        'block_size': bs,
                        'horizontal': h_artifact,
                        'vertical': v_artifact,
                        'total': (h_artifact + v_artifact) / 2,
                        'count': count
                    })
        
        return results
    
    def analyze_quantization_artifacts(self, image):
        """Analyze DCT coefficient quantization patterns"""
        if len(image.shape) == 3:
            # Convert to YCbCr for JPEG-like analysis
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            y_channel = ycrcb[:, :, 0]
        else:
            y_channel = image.copy()
        
        y_channel = y_channel.astype(np.float32)
        
        # Analyze 8x8 blocks
        h, w = y_channel.shape
        block_variance = []
        block_mean_diff = []
        
        for y in range(0, h - 8, 8):
            for x in range(0, w - 8, 8):
                block = y_channel[y:y+8, x:x+8]
                
                # Variance within block (JPEG quantization reduces variance)
                var = np.var(block)
                block_variance.append(var)
                
                # Mean difference with neighboring blocks
                if x > 0:
                    left_block = y_channel[y:y+8, x-8:x]
                    mean_diff = np.abs(np.mean(block) - np.mean(left_block))
                    block_mean_diff.append(mean_diff)
        
        if block_variance:
            avg_variance = np.mean(block_variance)
            variance_std = np.std(block_variance)
        else:
            avg_variance = 0
            variance_std = 0
        
        if block_mean_diff:
            avg_mean_diff = np.mean(block_mean_diff)
        else:
            avg_mean_diff = 0
        
        return {
            'avg_block_variance': avg_variance,
            'block_variance_std': variance_std,
            'avg_block_mean_diff': avg_mean_diff
        }
    
    def run(self, frames):
        img = frames[0]
        
        # Detect block artifacts at multiple scales
        artifact_results = self.detect_block_artifacts(img)
        
        # Analyze quantization patterns
        quantization_features = self.analyze_quantization_artifacts(img)
        
        # Calculate probability of being a (heavily) JPEG compressed fake
        prob_fake = 0.5
        
        # Analyze block artifacts
        if artifact_results:
            # Find strongest artifacts
            strongest_artifact = max(artifact_results, key=lambda x: x['total'])
            
            # Very strong 8x8 artifacts indicate heavy JPEG compression (common in fakes)
            if strongest_artifact['block_size'] == 8 and strongest_artifact['total'] > 8:
                prob_fake += 0.3
            
            # Multiple strong artifact patterns suggest recompression
            strong_artifacts = [r for r in artifact_results if r['total'] > 5]
            if len(strong_artifacts) > 1:
                prob_fake += 0.2
        
        # Analyze quantization features
        # Low variance within blocks but high variance between blocks suggests quantization
        if (quantization_features['avg_block_variance'] < 50 and 
            quantization_features['block_variance_std'] > 20):
            prob_fake += 0.2
        
        # Very uniform block boundaries (unnatural)
        if quantization_features['avg_block_mean_diff'] > 15:
            prob_fake += 0.15
        
        # Normalize probability
        prob_fake = np.clip(prob_fake, 0.05, 0.95)
        
        # Calculate confidence
        confidence = 0.5
        
        # High confidence if we see clear 8x8 artifacts
        if artifact_results:
            strongest = max(artifact_results, key=lambda x: x['total'])
            if strongest['total'] > 10 and strongest['block_size'] == 8:
                confidence += 0.3
            elif strongest['total'] > 5:
                confidence += 0.1
        
        # High confidence if quantization patterns are very clear
        if (quantization_features['avg_block_variance'] < 30 and 
            quantization_features['block_variance_std'] > 30):
            confidence += 0.2
        
        confidence = np.clip(confidence, 0.3, 0.9)
        
        # Build reason string
        reason_parts = []
        if artifact_results:
            strongest = max(artifact_results, key=lambda x: x['total'])
            reason_parts.append(f"block_{strongest['block_size']}_artifacts={strongest['total']:.2f}")
        
        reason_parts.append(f"quant_var={quantization_features['avg_block_variance']:.1f}")
        reason_parts.append(f"var_std={quantization_features['block_variance_std']:.1f}")
        
        return DetectorOutput(
            prob=float(prob_fake),
            confidence=float(confidence),
            reason="jpeg_analysis (" + ", ".join(reason_parts) + ")"
        )