import numpy as np

FORENSIC = {"jpeg", "cfa", "fft", "residuals"}
VIDEO_DETECTORS = {"temporal", "sync", "rppg", "audio"}

def fuse(detector_outputs):
    fake_score = 0.0
    used = []

    # 1️⃣ Camera gate
    cam = detector_outputs.get("camera_fp")
    if cam and cam.confidence > 0.8 and cam.prob < 0.2:
        return {
            "verdict": "REAL",
            "score": 0.1,
            "confidence": 0.9,
            "used_detectors": ["camera_fp"]
        }

    # Check if this is a video analysis (has video detectors)
    is_video = any(name in VIDEO_DETECTORS for name in detector_outputs.keys())
    
    # For VIDEO analysis: different logic
    if is_video:
        return fuse_video(detector_outputs)
    
    # For IMAGE analysis: your original logic
    return fuse_image(detector_outputs)

def fuse_image(detector_outputs):
    """Fusion logic for image analysis"""
    fake_score = 0.0
    used = []
    forensic_hits = 0

    for name, out in detector_outputs.items():
        if out.prob is None or out.confidence < 0.5:
            continue

        used.append(name)

        if name in FORENSIC and out.prob > 0.8:
            fake_score += out.confidence
            forensic_hits += 1
        elif name == "baseline_cnn" and out.prob > 0.7:
            fake_score += out.confidence * 0.4

    # Decision for images
    if forensic_hits >= 2 and fake_score >= 0.8:
        return {
            "verdict": "DEEPFAKE",
            "score": round(fake_score / len(used), 3),
            "confidence": round(min(fake_score, 1.0), 3),
            "used_detectors": used
        }

    return {
        "verdict": "REAL",
        "score": round(fake_score / max(len(used), 1), 3),
        "confidence": round(min(fake_score, 1.0), 3),
        "used_detectors": used
    }

def fuse_video(detector_outputs):
    """Fusion logic for video analysis"""
    video_scores = []
    audio_scores = []
    biological_scores = []
    used = []
    
    # Process video-specific detectors
    for name, out in detector_outputs.items():
        if out.prob is None or out.confidence < 0.3:
            continue
            
        used.append(name)
        
        # Categorize detectors
        if name == "temporal":
            video_scores.append(out)
        elif name == "sync":
            audio_scores.append(out)
        elif name == "rppg":
            biological_scores.append(out)
        elif name == "audio":
            audio_scores.append(out)
        elif name == "baseline_cnn":
            # CNN for video gets less weight
            pass
    
    # Calculate video confidence
    video_fake_evidence = 0.0
    video_total_confidence = 0.0
    
    # Strong evidence if video detectors show fake
    for score in video_scores + audio_scores + biological_scores:
        if score.prob > 0.7:  # Strong fake signal
            video_fake_evidence += score.prob * score.confidence
        video_total_confidence += score.confidence
    
    # Calculate overall video probability
    if video_total_confidence > 0:
        video_fake_prob = video_fake_evidence / video_total_confidence
    else:
        video_fake_prob = 0.0
    
    # Decision logic for videos
    # If ANY strong biological signal shows fake, likely fake
    strong_biological_fake = any(
        s.prob > 0.8 and s.confidence > 0.8 
        for s in biological_scores
    )
    
    # If multiple video detectors show fake
    strong_video_fake = len([s for s in video_scores + audio_scores if s.prob > 0.7]) >= 2
    
    # If clear real signals from biological/video detectors
    strong_real_signals = all(
        s.prob < 0.3 and s.confidence > 0.8 
        for s in video_scores + audio_scores + biological_scores
    )
    
    # Make decision
    if strong_biological_fake or strong_video_fake:
        confidence = min(video_total_confidence / len(used) if used else 0, 1.0)
        return {
            "verdict": "DEEPFAKE",
            "score": round(video_fake_prob, 3),
            "confidence": round(confidence, 3),
            "used_detectors": used
        }
    elif strong_real_signals:
        # All video detectors show strong real signals
        confidence = np.mean([s.confidence for s in video_scores + audio_scores + biological_scores])
        return {
            "verdict": "REAL",
            "score": round(video_fake_prob, 3),
            "confidence": round(confidence, 3),
            "used_detectors": used
        }
    else:
        # Inconclusive or mixed signals
        return {
            "verdict": "INCONCLUSIVE",
            "score": round(video_fake_prob, 3),
            "confidence": round(video_total_confidence / max(len(used), 1), 3),
            "used_detectors": used
        }