import os
import cv2
import numpy as np
import argparse
from glob import glob
from scipy.signal import butter, filtfilt, periodogram
import matplotlib.pyplot as plt

# CHROM implementation reference: de Haan & Jeanne, 2013 (simplified version)

def bandpass_filter(signal, fs, low=0.7, high=4.0, order=3):
    nyq = 0.5 * fs
    lowcut = low / nyq
    highcut = high / nyq
    b, a = butter(order, [lowcut, highcut], btype='band')
    return filtfilt(b, a, signal)


def chrom_ppg_from_rois(rgb_signals, fs):
    # rgb_signals: Nx3 array (mean RGB per frame)
    # compute normalized signals
    r = rgb_signals[:,0].astype(np.float32)
    g = rgb_signals[:,1].astype(np.float32)
    b = rgb_signals[:,2].astype(np.float32)
    X = np.vstack([r, g, b]).T
    # normalize per channel
    mean_ch = X.mean(axis=0)
    std_ch = X.std(axis=0) + 1e-8
    Xn = (X - mean_ch) / std_ch
    # projection matrix (CHROM)
    S = np.empty((len(Xn), 2))
    S[:,0] = 3*Xn[:,0] - 2*Xn[:,1]
    S[:,1] = 1.5*Xn[:,0] + Xn[:,1] - 1.5*Xn[:,2]
    # combine and bandpass
    h = S[:,0] - S[:,1]
    h_bp = bandpass_filter(h, fs)
    # normalize
    h_bp = (h_bp - np.mean(h_bp)) / (np.std(h_bp) + 1e-8)
    return h_bp


def extract_mean_rgb_per_frame(frames_dir, face_box=None):
    paths = sorted(glob(os.path.join(frames_dir, '*.jpg')))
    rgb = []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        if face_box is not None:
            x,y,w,h = face_box
            im = im[y:y+h, x:x+w]
        # convert to RGB mean
        m = cv2.mean(im)[:3]
        rgb.append([m[2], m[1], m[0]])  # convert BGR->RGB
    return np.array(rgb), paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frames_dir', type=str, required=True)
    parser.add_argument('--fs', type=float, default=30.0)
    parser.add_argument('--out', type=str, default='rppg_output.png')
    args = parser.parse_args()

    rgb_signals, frame_paths = extract_mean_rgb_per_frame(args.frames_dir)
    print('Got', len(rgb_signals), 'frames')
    if len(rgb_signals) < 30:
        print('Warning: fewer than 30 frames — rPPG might be noisy')

    # compute CHROM rPPG
    fs = args.fs
    try:
        rppg = chrom_ppg_from_rois(rgb_signals, fs)
    except Exception as e:
        print('CHROM failed:', e)
        rppg = np.zeros(len(rgb_signals))

    # compute PSD and detect peak
    f, pxx = periodogram(rppg, fs=fs)
    # restrict usual heart rate band
    mask = (f >= 0.7) & (f <= 4.0)
    if mask.sum() == 0:
        peak_freq = 0.0
    else:
        peak_idx = np.argmax(pxx[mask])
        peak_freq = f[mask][peak_idx]

    # SNR-ish metric: peak power / median power
    median_power = np.median(pxx[mask]) if mask.sum()>0 else 1e-9
    peak_power = np.max(pxx[mask]) if mask.sum()>0 else 0.0
    snr_metric = peak_power / (median_power + 1e-9)

    print('Detected peak frequency (Hz):', peak_freq)
    print('SNR metric:', snr_metric)

    # simple rule: if snr_metric > 5 => likely real; else weak or fake
    verdict = 'real-like' if snr_metric > 5 else 'weak_or_fake'
    print('Simple rPPG verdict:', verdict)

    # plot RGB traces, rPPG, and PSD
    import matplotlib.pyplot as plt
    t = np.arange(len(rppg)) / fs
    plt.figure(figsize=(12,8))
    plt.subplot(3,1,1)
    plt.plot(t, rgb_signals[:,0], label='R')
    plt.plot(t, rgb_signals[:,1], label='G')
    plt.plot(t, rgb_signals[:,2], label='B')
    plt.legend(); plt.title('Mean RGB per frame')
    plt.subplot(3,1,2)
    plt.plot(t, rppg); plt.title('CHROM rPPG'); plt.xlabel('time (s)')
    plt.subplot(3,1,3)
    plt.semilogy(f, pxx); plt.title('PSD of rPPG'); plt.xlim(0,4)
    plt.tight_layout()
    plt.savefig(args.out)
    print('Saved rPPG visualization to', args.out)

    # Optionally save numeric outputs
    np.save('rppg_signal.npy', rppg)
    np.save('rppg_freqs.npy', f)
    np.save('rppg_pxx.npy', pxx)

print('Done Phase 4 notebook')