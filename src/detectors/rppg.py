import numpy as np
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
