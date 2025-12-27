def validate_video(path):
    if not path.endswith((".mp4", ".mov")):
        raise ValueError("unsupported_format")
