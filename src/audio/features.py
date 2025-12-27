import librosa
import numpy as np

def extract_audio_features(wav_path):
    y, sr = librosa.load(wav_path, sr=16000)

    if len(y) < sr * 2:
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    spec_flatness = np.mean(librosa.feature.spectral_flatness(y=y))

    return {
        "mfcc_var": float(np.var(mfcc)),
        "spectral_flatness": float(spec_flatness)
    }
