# src/data/preprocess.py
import os
import cv2
from tqdm import tqdm
from src.utils.face_utils import FaceDetector
from src.utils.video_utils import extract_frames

def preprocess_dataset(raw_dir="data/raw/faceforensics_small", out_dir="data/train", fps=1, device='cpu'):
    os.makedirs(out_dir, exist_ok=True)
    face_detector = FaceDetector(device=device)

    for category in ["real", "fake"]:
        video_dir = os.path.join(raw_dir, category)
        out_cat = os.path.join(out_dir, category)
        os.makedirs(out_cat, exist_ok=True)
        print(f"[INFO] Processing {category} videos...")

        for vid_name in tqdm(os.listdir(video_dir)):
            vid_path = os.path.join(video_dir, vid_name)
            tmp_frames = extract_frames(vid_path, "tmp_frames", fps=fps)
            for fpath in tmp_frames:
                frame = cv2.imread(fpath)
                face = face_detector.detect_and_align(frame)
                if face is not None:
                    save_path = os.path.join(out_cat, f"{os.path.splitext(vid_name)[0]}_{os.path.basename(fpath)}")
                    cv2.imwrite(save_path, face)
    print("[INFO] Dataset preprocessing completed.")
