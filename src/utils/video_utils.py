import os
import cv2
from typing import List


def extract_frames(video_path: str, out_dir: str, fps: int = 1) -> List[str]:
    """Extract frames from `video_path` at `fps` frames per second.
    Returns list of saved frame filepaths.
    """
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_interval = max(1, int(round(vid_fps / fps)))
    saved = []
    idx = 0
    saved_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_interval == 0:
            fname = os.path.join(out_dir, f"frame_{saved_idx:06d}.jpg")
            cv2.imwrite(fname, frame)
            saved.append(fname)
            saved_idx += 1
        idx += 1
    cap.release()
    return saved