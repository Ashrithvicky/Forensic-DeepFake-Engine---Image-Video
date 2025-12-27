import os
import uuid

def create_video_workspace(video_path):
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    video_id = f"{video_id}_{uuid.uuid4().hex[:8]}"

    base_dir = os.path.join("data", "processed")

    paths = {
        "video_id": video_id,
        "images_dir": os.path.join(base_dir, "images", video_id),
        "audio_path": os.path.join(base_dir, "audios", f"{video_id}.wav"),
    }

    os.makedirs(paths["images_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(paths["audio_path"]), exist_ok=True)

    return paths
