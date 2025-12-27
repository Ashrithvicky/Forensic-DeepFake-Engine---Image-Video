import cv2
import os

def extract_frames(video_path, output_dir, fps=1):
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if video_fps <= 0:
        cap.release()
        return 0

    interval = max(int(video_fps // fps), 1)
    count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0:
            path = os.path.join(output_dir, f"frame_{saved:04d}.jpg")
            cv2.imwrite(path, frame)
            saved += 1

        count += 1

    cap.release()
    return saved
