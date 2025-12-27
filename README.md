# Forensic DeepFake Engine – Image & Video

A full-stack forensic DeepFake detection system that analyzes videos using multiple biological and visual anomaly detectors including CNN residual artifacts, optical flow inconsistencies, and physiological rPPG signals.
The system fuses all detector outputs to generate a final confidence score and forensic-grade report.

This is not a simple CNN classifier — this is a layered forensic pipeline.

---

## Features

Baseline CNN visual artifact detection
Residual spatial noise analysis
Optical Flow motion inconsistency detection
rPPG (remote photoplethysmography) biological pulse analysis
Multi-detector weighted fusion engine
CPU & GPU compatible
Frame-level + video-level aggregation
CLI-based forensic pipeline
Human-readable forensic report generation

---

## Project Structure

```
.
├── main.py                     # Entry point for inference
├── train_detector.py           # Detector training script
├── requirements.txt
├── src/
│   ├── core/
│   │   ├── pipeline.py         # Full detection pipeline controller
│   │   ├── fusion.py           # Multi-detector score fusion
│   │   └── detectors_registry.py
│   └── detectors/
│       ├── baseline_cnn.py
│       ├── residuals.py
│       ├── flow.py
│       └── rppg.py
├── data/
│   ├── input/
│   │   └── test_video.mp4
│   ├── output/
│   │   └── reports/
│   │       └── report.txt      # Generated forensic report
│   ├── raw/
│   │   └── faceforensics_small.zip
│   ├── downloader.py
│   └── preprocess.py
└── tmp_frames/                 # Temporary extracted frames
```

---

## Installation

Create virtual environment:

```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the DeepFake Detection

```bash
python main.py --input input/test_video.mp4 --device cpu
```

Use GPU if available:

```bash
python main.py --input input/test_video.mp4 --device cuda
```

---

## Output Location

All forensic results are saved to:

```
data/output/reports/report.txt
```

At the same time the full report is printed directly in the terminal.

---

## Sample Terminal Output

```
=== DEBUG: Aggregated Detector Outputs ===
baseline_cnn.baseline_fake_prob          -> 0.6984
residuals.residual_fake_prob             -> 0.5689
residuals.residual_energy                -> 2.8444
Final Fused video_fake_prob -> 0.6603


===== DeepFake Detection Report =====
video_fake_prob          : 0.6603291069855448
component_scores         :
  baseline_cnn.baseline_fake_prob         : 0.6984288841485977
  residuals.residual_fake_prob            : 0.5688896417942175
  residuals.residual_energy               : 2.8444482089710883
```

---

## Forensic Report File

Example content of `report.txt`:

```
Forensic DeepFake Analysis Report
----------------------------------
=== DEBUG: Aggregated Detector Outputs ===
baseline_cnn.baseline_fake_prob          -> 0.6984
residuals.residual_fake_prob             -> 0.5689
residuals.residual_energy                -> 2.8444
Final Fused video_fake_prob -> 0.6603


===== DeepFake Detection Report =====
video_fake_prob          : 0.6603291069855448
component_scores         :
  baseline_cnn.baseline_fake_prob         : 0.6984288841485977
  residuals.residual_fake_prob            : 0.5688896417942175
  residuals.residual_energy               : 2.8444482089710883
```

---

## How the Engine Works

1. Video is decomposed into frames → stored in `tmp_frames/`
2. Each frame is passed through:

   * CNN artifact detector
   * Residual noise detector
   * Optical flow motion analyzer
   * rPPG biological pulse estimator
3. All detector scores are passed to the fusion engine.
4. Weighted fusion produces final forensic probability.
5. Results are printed in terminal and written to `report.txt`.

---

## Training the Models

```bash
python train_detector.py
```

Uses FaceForensics dataset from:

```
data/raw/faceforensics_small.zip
```
