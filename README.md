# DeepFake Forensics Engine

**Multi-Modal Image & Video Authenticity Verification System**

---

## Overview

This repository implements a **hybrid forensic deepfake detection system** for both images and videos.
Unlike conventional deepfake classifiers, this engine does not rely on a single CNN. Instead, it integrates **independent forensic, biometric, spectral, and temporal detectors** and fuses them using a **confidence-weighted evidence model**.

The goal is not simply classification, but **authenticity verification** — providing measurable forensic evidence for every verdict.

---

## Core Capabilities

| Modality | Detector                | Signal Type              | Forensic Principle             |
| -------- | ----------------------- | ------------------------ | ------------------------------ |
| Image    | Baseline CNN            | Spatial texture          | GAN fingerprint detection      |
| Image    | Residual Sensor Noise   | High-pass noise          | Camera sensor inconsistency    |
| Image    | FFT Spectral Forensics  | Frequency domain         | GAN frequency collapse         |
| Image    | CFA Pattern Analysis    | Color demosaicing        | Bayer pattern fingerprint      |
| Image    | JPEG Artifact Detection | DCT statistics           | Recompression forensics        |
| Video    | Temporal Motion         | Optical variance         | Physics consistency            |
| Video    | Lip Sync                | Audio-visual correlation | Speech articulation mismatch   |
| Video    | rPPG (CHROM)            | Biometric blood flow     | Human physiology validation    |
| Video    | Audio MFCC              | Spectral fingerprint     | GAN speech synthesis anomalies |

---

## Architecture

```
Input (Image / Video)
        ↓
Face Detection & Alignment
        ↓
Multi-Detector Analysis
        ↓
Independent Forensic Scores
        ↓
Evidence-Weighted Fusion Engine
        ↓
Final Verdict + Confidence + Explanations
```

---

## Fusion Logic

Each detector produces:

* `prob`: Probability that the content is fake
* `confidence`: Reliability of that detector’s output

The fusion engine:

* Discards weak evidence (`confidence < threshold`)
* Computes certainty using deviation from randomness
* Requires **multiple forensic failures** to declare manipulation
* Separates image and video fusion strategies

This architecture avoids overfitting, single-point failure, and adversarial collapse.

---

## Image Analysis Flow

1. Face localization
2. CNN texture scoring
3. Sensor noise residual analysis
4. FFT frequency band statistics
5. CFA demosaic fingerprint validation
6. JPEG block and quantization artifact detection
7. Forensic consensus fusion

---

## Video Analysis Flow

1. Frame sampling & tracking
2. CNN per-frame aggregation
3. Motion continuity modeling
4. Audio-lip synchronization
5. rPPG heartbeat extraction
6. MFCC speech analysis
7. Temporal fusion logic

---

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the API

```bash
uvicorn src.api.app:app --reload
```

Open browser at:

```
http://127.0.0.1:8000
```

---

## Output Schema

```json
{
  "verdict": "REAL | DEEPFAKE | INCONCLUSIVE",
  "score": 0.0 - 1.0,
  "confidence": 0.0 - 1.0,
  "details": {
      "fft": {...},
      "cfa": {...},
      "jpeg": {...},
      "baseline_cnn": {...}
  }
}
```

---

## Research Motivation

Deepfake detection is not a classification problem.
It is a **forensic integrity verification problem**.

This system applies real digital forensic principles — not just pattern recognition — to establish measurable evidence of authenticity.

---

## Disclaimer

This engine detects **manipulation artifacts**, not intent.
It may flag heavily processed real images as suspicious if forensic fingerprints are altered.
That is a feature — not a bug.


