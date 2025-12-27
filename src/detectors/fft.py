# fft.py (updated to handle image format issues)
import numpy as np
import cv2
from src.detectors.base import DetectorOutput

class FFTDetector:
    def __init__(self, device="cpu"):
        self.device = device
        
    def prepare_image(self, image):
        """Prepare image for FFT analysis"""
        if len(image.shape) == 3:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Ensure it's uint8
        if gray.dtype != np.uint8:
            if gray.max() <= 1.0:  # Float [0, 1]
                gray = (gray * 255).astype(np.uint8)
            else:
                gray = gray.astype(np.uint8)
        
        return gray
    
    def calculate_spectral_features(self, image):
        """Calculate multiple spectral features for better fake detection"""
        gray = self.prepare_image(image)
        
        # Normalize to [0, 1] float for FFT
        gray_float = gray.astype(np.float32) / 255.0
        
        # Remove DC component for better analysis
        gray_float = gray_float - np.mean(gray_float)
        
        # Apply window function to reduce edge effects
        h, w = gray_float.shape
        if h > 0 and w > 0:
            window_y = np.hanning(h)[:, np.newaxis]
            window_x = np.hanning(w)[np.newaxis, :]
            window = window_y * window_x
            gray_windowed = gray_float * window
        else:
            # Return default features for empty/small image
            return {
                'low_ratio': 0.5,
                'mid_ratio': 0.5,
                'high_ratio': 0.5,
                'symmetry': 0.5,
                'peak_density': 0.0
            }
        
        # FFT
        try:
            f = np.fft.fft2(gray_windowed)
            fshift = np.fft.fftshift(f)
            magnitude = np.abs(fshift)
        except:
            # Fallback for FFT issues
            return {
                'low_ratio': 0.5,
                'mid_ratio': 0.5,
                'high_ratio': 0.5,
                'symmetry': 0.5,
                'peak_density': 0.0
            }
        
        # Avoid log(0)
        magnitude = np.maximum(magnitude, 1e-10)
        
        # Analyze different frequency bands
        center_y, center_x = h // 2, w // 2
        max_radius = min(center_y, center_x)
        
        if max_radius == 0:
            return {
                'low_ratio': 0.5,
                'mid_ratio': 0.5,
                'high_ratio': 0.5,
                'symmetry': 0.5,
                'peak_density': 0.0
            }
        
        # Create frequency masks
        y_coords, x_coords = np.ogrid[:h, :w]
        distances = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
        
        # Frequency bands (normalized to image size)
        low_freq_mask = distances < max_radius * 0.2
        mid_freq_mask = (distances >= max_radius * 0.2) & (distances < max_radius * 0.5)
        high_freq_mask = distances >= max_radius * 0.5
        
        # Calculate energy in each band
        low_energy = np.sum(magnitude[low_freq_mask])
        mid_energy = np.sum(magnitude[mid_freq_mask])
        high_energy = np.sum(magnitude[high_freq_mask])
        total_energy = low_energy + mid_energy + high_energy + 1e-10
        
        # Normalized energies
        low_ratio = low_energy / total_energy
        mid_ratio = mid_energy / total_energy
        high_ratio = high_energy / total_energy
        
        # Calculate radial symmetry (real images are more symmetric)
        quadrants = []
        for i in range(2):
            for j in range(2):
                y_slice = slice(i*h//2, (i+1)*h//2)
                x_slice = slice(j*w//2, (j+1)*w//2)
                quadrants.append(np.sum(magnitude[y_slice, x_slice]))
        
        if np.mean(quadrants) > 0:
            symmetry_score = 1.0 - (np.std(quadrants) / (np.mean(quadrants) + 1e-10))
        else:
            symmetry_score = 0.5
        
        # Check for unnatural peaks (common in GAN-generated images)
        # Simple peak detection without scipy
        magnitude_normalized = magnitude / magnitude.max()
        peak_threshold = np.percentile(magnitude_normalized, 95)
        peaks = magnitude_normalized > peak_threshold
        peak_density = np.sum(peaks) / (h * w)
        
        return {
            'low_ratio': low_ratio,
            'mid_ratio': mid_ratio,
            'high_ratio': high_ratio,
            'symmetry': symmetry_score,
            'peak_density': peak_density
        }
    
    def run(self, frames):
        if not frames:
            return DetectorOutput(
                prob=0.5,
                confidence=0.1,
                reason="no_frames_provided"
            )
        
        img = frames[0]
        
        features = self.calculate_spectral_features(img)
        
        # Analyze features for fake probability
        prob_fake = 0.5  # Start with neutral
        
        # Feature 1: Missing high frequencies (common in GANs)
        if features['high_ratio'] < 0.05:
            prob_fake += 0.2
        
        # Feature 2: Too much energy in low frequencies (over-smoothed)
        if features['low_ratio'] > 0.7:
            prob_fake += 0.15
        
        # Feature 3: Low symmetry (unnatural patterns)
        if features['symmetry'] < 0.6:
            prob_fake += 0.1
        
        # Feature 4: High peak density (unnatural periodic patterns)
        if features['peak_density'] > 0.01:
            prob_fake += 0.15
        
        # Feature 5: Unusual mid-frequency distribution
        if features['mid_ratio'] < 0.1 or features['mid_ratio'] > 0.6:
            prob_fake += 0.1
        
        # Normalize probability
        prob_fake = np.clip(prob_fake, 0.05, 0.95)
        
        # Calculate confidence based on feature strength
        confidence_factors = []
        
        # Strong indicator: missing high frequencies
        if features['high_ratio'] < 0.03:
            confidence_factors.append(0.8)
        elif features['high_ratio'] < 0.05:
            confidence_factors.append(0.6)
        
        # Strong indicator: very asymmetrical
        if features['symmetry'] < 0.4:
            confidence_factors.append(0.7)
        elif features['symmetry'] < 0.6:
            confidence_factors.append(0.5)
        
        # Strong indicator: many spectral peaks
        if features['peak_density'] > 0.02:
            confidence_factors.append(0.9)
        elif features['peak_density'] > 0.01:
            confidence_factors.append(0.6)
        
        if confidence_factors:
            confidence = np.mean(confidence_factors)
        else:
            # Default moderate confidence for unclear cases
            confidence = 0.5
        
        confidence = np.clip(confidence, 0.3, 0.95)
        
        return DetectorOutput(
            prob=float(prob_fake),
            confidence=float(confidence),
            reason=f"fft_analysis (high_freq={features['high_ratio']:.3f}, symmetry={features['symmetry']:.2f}, peaks={features['peak_density']:.4f})"
        )


