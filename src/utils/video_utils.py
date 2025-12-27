import cv2
import os

def extract_frames(video_path, out_dir, fps=5):
    # 🔒 HARD GUARD
    if not isinstance(video_path, (str, os.PathLike)):
        raise RuntimeError(
            f"extract_frames expects a file path, got {type(video_path)}"
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    os.makedirs(out_dir, exist_ok=True)
    frame_paths = []

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(video_fps // fps))

    idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % step == 0:
            path = os.path.join(out_dir, f"frame_{saved}.jpg")
            cv2.imwrite(path, frame)
            frame_paths.append(path)
            saved += 1

        idx += 1

    cap.release()
    return frame_paths
