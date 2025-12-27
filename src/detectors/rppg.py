'''import numpy as np
from typing import List, Dict
import cv2
from scipy.signal import butter, filtfilt, periodogram


def bandpass_filter(signal, fs, low=0.7, high=4.0, order=3):
    nyq = 0.5 * fs
    lowcut, highcut = low / nyq, high / nyq
    b, a = butter(order, [lowcut, highcut], btype="band")
    return filtfilt(b, a, signal)


def chrom_ppg_from_rois(rgb_signals, fs):
    r = rgb_signals[:, 0].astype(np.float32)
    g = rgb_signals[:, 1].astype(np.float32)
    b = rgb_signals[:, 2].astype(np.float32)
    X = np.vstack([r, g, b]).T
    mean_ch, std_ch = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xn = (X - mean_ch) / std_ch
    S = np.empty((len(Xn), 2))
    S[:, 0] = 3 * Xn[:, 0] - 2 * Xn[:, 1]
    S[:, 1] = 1.5 * Xn[:, 0] + Xn[:, 1] - 1.5 * Xn[:, 2]
    h = S[:, 0] - S[:, 1]
    try:
        h_bp = bandpass_filter(h, fs)
    except Exception:
        h_bp = np.zeros_like(h)
    h_bp = (h_bp - np.mean(h_bp)) / (np.std(h_bp) + 1e-8)
    return h_bp
'''

'''
class RPPGDetector:
    """Estimate pulse consistency and derive fake probability via rPPG stability."""

    def __init__(self, device="cpu", sample_rate=30.0):
        self.device = device
        self.fs = sample_rate

    def run(self, frames: List[np.ndarray]) -> Dict[str, float]:
        if len(frames) < 10:
        # not enough frames for rPPG
            return {'rppg_peak_hz': None, 'rppg_snr': None, 'rppg_fake_prob': None}

        # compute mean RGB per frame (face crop expected)
        rgb = []
        for f in frames:
            m = cv2.mean(f)[:3]
            rgb.append([m[2], m[1], m[0]])
        rgb = np.array(rgb)

        if np.all(rgb == 0):
            return {'rppg_peak_hz': None, 'rppg_snr': None, 'rppg_fake_prob': None}

        rppg = chrom_ppg_from_rois(rgb, self.fs)
        f, pxx = periodogram(rppg, fs=self.fs)
        mask = (f >= 0.7) & (f <= 4.0)
        if mask.sum() == 0:
            return {'rppg_peak_hz': None, 'rppg_snr': None, 'rppg_fake_prob': None}

        peak_idx = np.argmax(pxx[mask])
        peak_freq = f[mask][peak_idx]
        peak_power = np.max(pxx[mask])
        median_power = np.median(pxx[mask]) + 1e-12
        snr_metric = peak_power / median_power

        # simple fake probability heuristic (tunable)
        fake_prob = float(1.0 / (1.0 + snr_metric))
        return {
            'rppg_peak_hz': float(peak_freq),
            'rppg_snr': float(snr_metric),
            'rppg_fake_prob': fake_prob
        }
'''


import numpy as np
from scipy.signal import butter, filtfilt, periodogram
from src.detectors.base import BaseDetector, DetectorOutput


def bandpass(signal, fs, low=0.7, high=4.0, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def chrom_rppg(rgb, fs):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    X = np.vstack([r, g, b]).T
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    S1 = 3 * X[:, 0] - 2 * X[:, 1]
    S2 = 1.5 * X[:, 0] + X[:, 1] - 1.5 * X[:, 2]
    signal = S1 - S2

    try:
        signal = bandpass(signal, fs)
    except Exception:
        return None

    return (signal - signal.mean()) / (signal.std() + 1e-8)


class RPPGDetector(BaseDetector):
    """
    rPPG detector using CHROM method.
    Requires temporal buffering (>= 90 frames).
    """

    def __init__(self, device="cpu", fps=30):
        super().__init__(device)
        self.device = device
        self.fps = fps

    def run(self, frames):
        if len(frames) < 90:
            return DetectorOutput(
                prob=None,
                confidence=0.0,
                reason="insufficient_frames_for_rppg"
            )

        rgb = np.array([
            np.mean(frame, axis=(0, 1)) for frame in frames
        ])

        if np.all(rgb == 0):
            return DetectorOutput(
                prob=None,
                confidence=0.0,
                reason="invalid_rgb_signal"
            )

        rppg = chrom_rppg(rgb, self.fps)
        if rppg is None:
            return DetectorOutput(
                prob=None,
                confidence=0.0,
                reason="rppg_filter_failure"
            )

        freqs, power = periodogram(rppg, fs=self.fps)
        mask = (freqs >= 0.7) & (freqs <= 4.0)

        if not mask.any():
            return DetectorOutput(
                prob=None,
                confidence=0.0,
                reason="no_valid_heartband"
            )

        peak = power[mask].max()
        noise = np.median(power[mask]) + 1e-8
        snr = peak / noise

        # Interpretation:
        #   High SNR -> real
        #   Low SNR  -> fake
        prob = 1.0 if snr < 4.0 else 0.0
        confidence = min(1.0, snr / 8.0)

        return DetectorOutput(
            prob=round(prob, 3),
            confidence=round(confidence, 3),
            reason="rppg_chrom_snr"
        )
